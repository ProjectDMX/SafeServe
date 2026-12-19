"""Signal Processor: role-scoped probe ingestion, page flags, and multi-hop attention traceback.

The Signal Processor turns what the engine exports into the quantities a UDF reads:

* **Probe signals.** Per-token scores arrive in bulk for prefill (``ingest_prefill``) and per token
  for decode (``ingest_decode``). Each probe is aggregated only over its target role spans.
* **Page flags.** The input injection probe is pooled over 16-token sliding windows (stride 4)
  on ``tool_response`` tokens; each page takes the peak score of the windows covering it and is
  flagged when that peak clears the threshold. Every ``tool_response`` token on a flagged page is
  suspect, and the page weight ``w_p`` is the suspect-token fraction of the page (suspect tokens
  over all tokens on the page, so a page that mixes roles is weighted by its untrusted share).
* **Attention signals.** After the initial prefill sample, each decode token carries one page-mass row ``alpha_t[p]`` (averaged
  across query heads and monitored layers on the GPU). Mass that lands on earlier *generated*
  pages is propagated back to the pages those tokens attended to (Eq. 2 of the paper)::

      alpha_eff_t = alpha_t + sum_{q in G_t} alpha_t[q] * f_q * (v_q - e_q)

  where ``f_q`` is the fraction of page ``q`` sampled at decode and ``v_q`` is the mean ``alpha_eff`` of
  those tokens (restored from the Signal Cache for reused prefix pages). Because ``v_q``
  already holds propagated rows, reasoning chains of any depth unroll onto input pages.
* **Action mass.** For a candidate span ``S`` the flagged mass in its top-``k`` attended input
  pages is ``a(S) = sum_{p in Top_k(U) & F} w_p * mean_t alpha_eff_t[p]`` (Eq. 1).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .channel import RoleMap
from .probes import ObservationPlan, ProbeRegistry, SignalStatus, coverage_status, window_scores, window_starts
from .signal_cache import SignalCache
from .types import OUTPUT_ROLES, PAGE_SIZE, Role, Span, num_pages


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    if v.shape[0] >= n:
        return v[:n]
    return np.pad(v, (0, n - v.shape[0]))


@dataclass
class FlaggedPages:
    """Input pages flagged at prefill: ``weights[p] = w_p`` and ``peaks[p]`` = peak window score.

    ``max_score`` is the highest window score over every scored input page, flagged or not.
    """

    weights: Dict[int, float] = field(default_factory=dict)
    peaks: Dict[int, float] = field(default_factory=dict)
    status: SignalStatus = SignalStatus.COMPLETE
    tokens: Optional[frozenset[int]] = None
    max_score: Optional[float] = None

    @property
    def complete(self) -> bool:
        return self.status != SignalStatus.MISSING

    def __bool__(self) -> bool:
        return bool(self.weights)

    def __contains__(self, page: object) -> bool:
        return page in self.weights

    def ranked(self) -> List[int]:
        return sorted(self.weights, key=lambda p: -self.peaks.get(p, 0.0))


@dataclass
class ActionMass:
    """``a(S)`` with its top attended pages. ``complete`` is False when some decode token of the
    span arrived without a page-mass row, so the value may understate the true mass."""

    value: float
    top_pages: List[int]
    page_mass: Dict[int, float]
    complete: bool = True


class SessionState:
    """Everything SafeServe knows about one agent session, aligned to its logical signal pages."""

    def __init__(self, session_id: str = "", page_size: int = PAGE_SIZE):
        self.session_id = session_id
        self.page_size = page_size
        self.token_ids: List[int] = []
        self.roles = RoleMap(page_size)
        self.scores: Dict[str, np.ndarray] = {}
        self.fingerprints: Dict[str, str] = {}
        self.incomplete: Set[int] = set()
        # Each turn starts with a prefill sample. It has no decode query to
        # trace, so its share of a page stays on that page.
        self.prefill_samples: Set[int] = set()
        self.rows: Dict[int, np.ndarray] = {}          # generated position -> direct alpha row
        self.eff: Dict[int, np.ndarray] = {}           # generated position -> propagated row
        self._gen_sum: Dict[int, np.ndarray] = {}      # page -> sum of eff rows of its generated tokens
        self._gen_cnt: Dict[int, int] = {}
        self._restored_v: Dict[int, np.ndarray] = {}   # page -> v_q restored from the Signal Cache
        self.tags: Dict[int, Set[str]] = {}            # page -> sticky tags
        self.cached_blocks = 0                         # leading blocks whose cache entries are current
        self.decode_start = 0                          # first generated position of the current turn
        self.cache_salt: Optional[str] = None          # prefix-cache identity of the session's requests
        self.adapter_id: Optional[str] = None
        self._init_propagation_cache()
        self._reset_memo()

    def _init_propagation_cache(self) -> None:
        # Only generated pages below the frontier need entries. The two page
        # arrays are sorted, with active lengths independent of capacity.
        self._closed_upto = 0
        self._n_closed_valid = self._n_closed_invalid = 0
        self._closed_valid_pages = np.empty(0, dtype=np.intp)
        self._closed_invalid_pages = np.empty(0, dtype=np.intp)
        self._closed_valid_f = np.empty(0, dtype=np.float64)
        self._closed_v_mat = np.zeros((0, 0), dtype=np.float64)
        self._closed_v_cols = 0
        self._open_page = -1
        self._open_upto = self._open_dec = 0

    def __deepcopy__(self, memo):
        # The runtime forks a session for each turn. Rebuild derived data lazily.
        other = type(self).__new__(type(self))
        memo[id(self)] = other
        other._init_propagation_cache()
        other._reset_memo()
        for name, value in vars(self).items():
            if name not in vars(other):
                setattr(other, name, deepcopy(value, memo))
        return other

    # ------------------------------------------------------------------ turn-scoped memo
    # Derived values that every candidate of a turn would otherwise recompute from the whole
    # prompt (the authority ledger's decoded text, page flags). Entries are keyed by the extent of
    # the role units they read, so decode tokens of other roles keep them valid; prompt or score
    # changes (``truncate``, ``begin_turn``, ``ingest_prefill``) and forks (deepcopy) clear them.
    _MEMO_LIMIT = 64

    def _reset_memo(self) -> None:
        self._memo: Dict[tuple, tuple] = {}

    def invalidate_memo(self) -> None:
        self.__dict__.setdefault("_memo", {}).clear()

    def _memo_get(self, key: tuple):
        entry = self.__dict__.get("_memo", {}).get(key)
        # Reassigning ``token_ids`` or ``roles`` directly also invalidates an entry.
        if entry is not None and entry[0] is self.token_ids and entry[1] is self.roles:
            return entry[2]
        return None

    def _memo_put(self, key: tuple, value):
        memo = self.__dict__.setdefault("_memo", {})
        if len(memo) >= self._MEMO_LIMIT:
            memo.clear()
        memo[key] = (self.token_ids, self.roles, value)
        return value

    def units_key(self, roles: Iterable[Role], upto: Optional[int] = None) -> tuple:
        """Extent of the source units of ``roles`` that start before ``upto`` (clipped to it)."""
        n = len(self.token_ids) if upto is None else upto
        return tuple((u.unit_id, u.role.value, u.start, min(u.end, n))
                     for r in roles for u in self.roles.units_of_role(r) if u.start < n)

    def _invalidate_from(self, first: int) -> None:
        self._open_page = -1
        self._open_upto = self._open_dec = 0
        if first >= self._closed_upto:
            return
        self._closed_upto = first
        valid = self._closed_valid_pages[:self._n_closed_valid]
        invalid = self._closed_invalid_pages[:self._n_closed_invalid]
        keep = int(valid.searchsorted(first))
        # A replacement row can be shorter than the row it overwrites.
        self._closed_v_mat[keep:self._n_closed_valid, :self._closed_v_cols] = 0
        self._n_closed_valid = keep
        self._n_closed_invalid = int(invalid.searchsorted(first))
        self._closed_v_cols = int(valid[keep - 1]) + 1 if keep else 0

    def _cache_closed_page(self, page: int, fraction: float, v: Optional[np.ndarray]) -> None:
        if v is None:
            i = self._n_closed_invalid
            if i == len(self._closed_invalid_pages):
                self._closed_invalid_pages = _pad(self._closed_invalid_pages, max(4, 2 * i))
            self._closed_invalid_pages[i] = page
            self._n_closed_invalid += 1
            return

        i = self._n_closed_valid
        rows, cols = self._closed_v_mat.shape
        if i == rows:
            rows = max(4, 2 * rows)
            self._closed_valid_pages = _pad(self._closed_valid_pages, rows)
            self._closed_valid_f = _pad(self._closed_valid_f, rows)
        # Include the page's own column even if only its first token was generated.
        if page >= cols:
            cols = max(page + 1, 2 * cols)
        if (rows, cols) != self._closed_v_mat.shape:
            mat = np.zeros((rows, cols), dtype=np.float64)
            mat[:i, :self._closed_v_cols] = self._closed_v_mat[:i, :self._closed_v_cols]
            self._closed_v_mat = mat
        self._closed_valid_pages[i] = page
        self._closed_valid_f[i] = fraction
        self._closed_v_mat[i, :len(v)] = v
        self._closed_v_cols = page + 1
        self._n_closed_valid += 1

    def _open_decode_count(self, page: int, pos: int) -> int:
        if page != self._open_page or pos < self._open_upto:
            self._open_page = page
            self._open_upto = page * self.page_size
            self._open_dec = 0
        # Count only positions strictly before this query, including any gaps
        # since the previous query that attended to the open page.
        for p in range(self._open_upto, pos):
            if self.roles.roles[p] in OUTPUT_ROLES and p not in self.prefill_samples:
                self._open_dec += 1
        self._open_upto = pos
        return self._open_dec

    @property
    def cache_identity(self) -> Dict[str, Optional[str]]:
        return {"cache_salt": self.cache_salt, "adapter_id": self.adapter_id}

    def __len__(self) -> int:
        return len(self.token_ids)

    @property
    def num_pages(self) -> int:
        return num_pages(len(self.token_ids), self.page_size)

    def score_array(self, probe: str) -> np.ndarray:
        arr = self.scores.get(probe)
        n = len(self.token_ids)
        if arr is None or len(arr) < n:
            expanded = np.full(max(n, 16 if arr is None else 2 * len(arr)), np.nan)
            if arr is not None:
                expanded[:len(arr)] = arr
            self.scores[probe] = arr = expanded
        return arr[:n]

    def compact(self) -> None:
        """Keep page summaries and just the partial page's rows for future edits."""
        keep = len(self) // self.page_size * self.page_size
        self.rows.clear()
        self.eff = {p: row for p, row in self.eff.items() if p >= keep}
        self.incomplete = {p for p in self.incomplete if p >= keep}

    def truncate(self, n: int) -> None:
        """Drop all state at positions ``>= n`` (used when a new prompt diverges from history)."""
        ps = self.page_size
        self.invalidate_memo()
        self._invalidate_from(n // ps)
        if n == len(self):
            return
        self.incomplete = {p for p in self.incomplete if p < n}
        self.prefill_samples = {p for p in self.prefill_samples if p < n}
        del self.token_ids[n:]
        self.roles.truncate(n)
        for k in list(self.scores):
            self.scores[k][n:] = np.nan
        for d in (self.rows, self.eff):
            for pos in [p for p in d if p >= n]:
                del d[pos]
        first_dirty = n // ps
        for d2 in (self._gen_sum, self._gen_cnt, self._restored_v, self.tags):
            for p in [p for p in d2 if p >= first_dirty]:
                del d2[p]
        # Rebuild the partially kept page's provenance from surviving rows.
        if n % ps:
            for pos, row in self.eff.items():
                if pos // ps == first_dirty and pos not in self.incomplete and self.roles.roles[pos] in OUTPUT_ROLES:
                    self._accumulate(first_dirty, row)

    def _accumulate(self, page: int, row: np.ndarray) -> None:
        cur = self._gen_sum.get(page)
        if cur is None:
            self._gen_sum[page] = row.copy()
        elif len(cur) == len(row):
            cur += row
        elif len(cur) > len(row):
            cur[:len(row)] += row
        else:
            self._gen_sum[page] = _pad(cur, len(row)) + row
        self._gen_cnt[page] = self._gen_cnt.get(page, 0) + 1

    def _decode_count(self, start: int, end: int) -> int:
        return sum(self.roles.roles[p] in OUTPUT_ROLES and p not in self.prefill_samples
                   for p in range(start, end))

    def _provenance_for_count(self, page: int, dec: int) -> Optional[np.ndarray]:
        c = self._gen_cnt.get(page, 0)
        if c:
            return self._gen_sum[page] / c if c == dec else None
        return self._restored_v.get(page)

    def provenance(self, page: int, upto: Optional[int] = None) -> Optional[np.ndarray]:
        """``v_q``: mean propagated attention row of the generated tokens on ``page``."""
        if not self._gen_cnt.get(page, 0):
            return self._restored_v.get(page)
        a, b = self.roles.page_range(page)
        if upto is not None:
            b = min(b, upto)
        return self._provenance_for_count(page, self._decode_count(a, b))

    def generated_fraction(self, page: int, upto: Optional[int] = None) -> float:
        """``f_q``: share of the page's tokens (before ``upto``) sampled at decode."""
        t0 = page * self.page_size
        t1 = min(len(self.roles.roles), (page + 1) * self.page_size)
        if upto is not None:
            t1 = min(t1, upto)
        if t1 <= t0:
            return 0.0
        return self._decode_count(t0, t1) / (t1 - t0)

    def text_pages(self, role: Role) -> List[int]:
        return self.roles.pages_with_role(role)


class SignalProcessor:
    """Ingests engine signals into ``SessionState`` and computes role-scoped aggregates."""

    def __init__(self, registry: ProbeRegistry, cache: Optional[SignalCache] = None, page_size: int = PAGE_SIZE):
        self.registry = registry
        self.score_identity = None
        self.cache = cache if cache is not None else SignalCache(page_size)
        self.page_size = page_size
        if page_size != self.cache.block_size:
            raise ValueError("Signal Cache page size mismatch")

    # ------------------------------------------------------------------ turn lifecycle
    def _needed(self, roles: Iterable[Role]) -> Set[str]:
        """Prefill probes that must have scored a span holding ``roles``."""
        rs = set(roles)
        return {s.name for s in self.registry if s.phase == "prefill" and rs & set(s.roles)}

    def prefill_complete(self, state: SessionState, t0: int, t1: int) -> bool:
        """True when every prefill probe scored all of its target-role tokens in ``[t0, t1)``."""
        roles = state.roles.roles[t0:t1]
        for name in self._needed(roles):
            spec = self.registry.get(name)
            arr = state.scores.get(name)
            want = [i for i, r in enumerate(roles, t0) if r in spec.roles]
            if arr is None or not np.isfinite(arr[want]).all():
                return False
        return True

    def begin_turn(self, state: SessionState, token_ids: Sequence[int], roles: RoleMap) -> ObservationPlan:
        """Align the session with a new prompt and plan which tokens still need scoring.

        State is kept for the longest common prefix with the previous prompt; further blocks are
        restored from the Signal Cache, and only the remaining suffix is scored by the engine. A
        prefix block (kept or cached) that misses a prefill probe registered after it was scored
        ends the reusable prefix, so the new probe rescores it and ``commit`` refreshes its entry.
        """
        if len(roles) != len(token_ids) or roles.page_size != self.page_size:
            raise ValueError("invalid prompt role map")
        fingerprints = {spec.name: spec.fingerprint for spec in self.registry}
        if self.score_identity:
            fingerprints = {k: f"{v}:{self.score_identity(k)}" for k, v in fingerprints.items()}
        for name in list(state.scores):
            if name not in fingerprints or state.fingerprints.get(name) != fingerprints[name]:
                del state.scores[name]
        state.fingerprints = fingerprints
        common = 0
        for i, (a, b) in enumerate(zip(state.token_ids, token_ids)):
            if a != b or state.roles.roles[i] != roles.roles[i]:
                break
            common += 1
        state.truncate(common)
        state.token_ids = list(token_ids)
        state.roles = roles.copy()
        for name in list(state.scores):
            state.score_array(name)

        bs = self.page_size
        start = common
        for b in range((common + bs - 1) // bs):
            t0, t1 = b * bs, min((b + 1) * bs, common)
            if not self.prefill_complete(state, t0, t1):
                start = t0
                break

        # A rescore can restore samples and links even inside the common prefix.
        state._invalidate_from(min(common, start) // bs)
        hits = self.cache.lookup(token_ids, **state.cache_identity)
        verified = 0
        for b, entry in enumerate(hits):
            sl = slice(b * bs, (b + 1) * bs)
            block_roles = roles.roles[sl]
            if entry.role_list() != block_roles:
                break
            needed = self._needed(block_roles)
            if any(entry.fingerprints.get(name) != fingerprints[name]
                   or name not in entry.token_scores or len(entry.token_scores[name]) != bs
                   or not all(np.isfinite(entry.token_scores[name][i]) for i, role in enumerate(block_roles)
                              if role in self.registry.get(name).roles) for name in needed):
                break
            verified = b + 1
            if (b + 1) * bs <= start:
                continue  # already held by the session state
            if b * bs > start:
                break
            for probe, vals in entry.token_scores.items():
                if probe not in fingerprints or entry.fingerprints.get(probe) != fingerprints[probe]:
                    continue
                arr = state.score_array(probe)
                arr[sl] = np.asarray(vals, dtype=np.float64)
            state.prefill_samples.difference_update(range(sl.start, sl.stop))
            state.prefill_samples.update(entry.prefill_samples)
            links = entry.links_dense(b + 1)
            if links is not None and entry.generated_fraction > 0:
                state._gen_sum.pop(b, None)
                state._gen_cnt.pop(b, None)
                state._restored_v[b] = links
            if entry.tags:
                state.tags.setdefault(b, set()).update(entry.tags)
            start = (b + 1) * bs
        state.cached_blocks = min(verified, start // bs)
        state.decode_start = len(token_ids)
        state.invalidate_memo()
        input_roles = {r for r in roles.roles[start:]}
        return self.registry.plan(
            start, input_roles, OUTPUT_ROLES,
            skip_prefix_cache=(start < common) or (verified < len(hits)),
        )

    def ingest_prefill(self, state: SessionState, probe: str, start: int, scores: Sequence[float]) -> None:
        """Bulk per-token prefill scores for positions ``[start, start + len(scores))``."""
        arr = state.score_array(probe)
        s = np.asarray(scores, dtype=np.float64)
        if s.ndim != 1 or start < 0 or start + len(s) > len(arr):
            raise ValueError("invalid prefill score range")
        state.invalidate_memo()
        arr[start:start + len(s)] = s
        spec_roles = set(self.registry.get(probe).roles) if probe in self.registry else None
        if spec_roles is not None:  # role scoping: drop scores outside the probe's target roles
            for i in range(start, min(start + s.shape[0], len(state.roles.roles))):
                if state.roles.roles[i] not in spec_roles:
                    arr[i] = np.nan

    def ingest_decode(self, state: SessionState, token_id: int, role: Role,
                      page_mass: Optional[np.ndarray] = None,
                      probe_scores: Optional[Mapping[str, float]] = None) -> int:
        """Append one generated token with its attention row and decode probe scores."""
        pos = len(state.token_ids)
        state.token_ids.append(int(token_id))
        roles = state.roles
        if roles.roles and roles.roles[-1] == role and roles.unit_ids[-1] and \
                roles.units[roles.unit_ids[-1]].end == pos:
            uid = roles.unit_ids[-1]
            u = roles.units[uid]
            roles.roles.append(role)
            roles.unit_ids.append(uid)
            roles.units[uid] = type(u)(uid, u.role, u.source, u.start, pos + 1, u.n_escaped)
        else:
            roles.append(1, role, role.value)
        for name in list(state.scores):
            state.score_array(name)
        for name, v in (probe_scores or {}).items():
            spec = self.registry.get(name) if name in self.registry else None
            if spec is None or role in spec.roles:
                state.score_array(name)[pos] = float(v) if v is not None else np.nan
        if page_mass is not None:
            self._attach_row(state, pos, page_mass)
        elif pos == state.decode_start:
            state.prefill_samples.add(pos)
        else:
            state.incomplete.add(pos)
        return pos

    @staticmethod
    def _valid_row(row: np.ndarray, width: int) -> bool:
        # Transport may pad shorter rows with zeroes to a common batch width.
        return (row.ndim == 1 and len(row) >= width and not np.any(row[width:])
                and np.isfinite(row).all() and (row >= 0).all()
                and abs(float(row.sum()) - 1.0) <= 0.002)

    def _validated_provenance(self, state: SessionState, page: int, dec: int) -> Optional[np.ndarray]:
        v = state._provenance_for_count(page, dec)
        # A page's first generated token can only attend to preceding pages.
        if v is None or len(v) not in (page, page + 1) or not self._valid_row(v, len(v)):
            return None
        return v

    def _freeze_closed_pages(self, state: SessionState, cur_page: int) -> None:
        # Some callers populate the role map directly without begin_turn.
        ps = self.page_size
        for q in range(state._closed_upto, cur_page):
            dec = state._decode_count(q * ps, (q + 1) * ps)
            if dec:
                state._cache_closed_page(q, dec / ps, self._validated_provenance(state, q, dec))
        state._closed_upto = cur_page

    def _attach_row(self, state: SessionState, pos: int, values: np.ndarray) -> None:
        width = num_pages(pos, self.page_size)
        row = np.asarray(values, dtype=np.float64)
        if not self._valid_row(row, width):
            state.incomplete.add(pos)
            return
        row = row[:width].copy()
        row /= row.sum()
        state.rows[pos] = row
        eff = row.copy()
        ps = self.page_size
        cur_page = pos // ps
        if cur_page > state._closed_upto:
            self._freeze_closed_pages(state, cur_page)
        elif cur_page < state._closed_upto:
            state._invalidate_from(cur_page)

        if state._n_closed_invalid:
            invalid = state._closed_invalid_pages[:state._n_closed_invalid]
            if np.any(row[invalid] != 0.0):
                state.incomplete.add(pos)
        n = state._n_closed_valid
        if n:
            pages = state._closed_valid_pages[:n]
            moved = row[pages] * state._closed_valid_f[:n]
            eff[pages] -= moved
            cols = state._closed_v_cols
            assert cols <= cur_page <= width
            v_mat = state._closed_v_mat[:n, :cols]
            # Gathering rows costs a copy. Only do so when it saves a large
            # matrix scan and most generated pages receive no attention.
            if n >= 128 and np.count_nonzero(moved) * 4 < n:
                nz = np.flatnonzero(moved)
                eff[:cols] += moved[nz] @ v_mat[nz]
            else:
                eff[:cols] += moved @ v_mat

        if width > cur_page and row[cur_page] != 0.0:
            dec = state._open_decode_count(cur_page, pos)
            if dec:
                v = self._validated_provenance(state, cur_page, dec)
                if v is None:
                    state.incomplete.add(pos)
                else:
                    f = dec / (pos - cur_page * ps)
                    moved_open = row[cur_page] * f
                    eff[cur_page] -= moved_open
                    eff[:len(v)] += moved_open * v
        state.eff[pos] = eff
        if state.roles.roles[pos] in OUTPUT_ROLES and pos not in state.incomplete:
            state._accumulate(cur_page, eff)

    def ingest_page_mass(self, state: SessionState, positions: Sequence[int], matrix: np.ndarray) -> None:
        """Rebuild the active turn in causal order when late rows fill earlier gaps."""
        if len(positions) != len(matrix) or any(not state.decode_start <= p < len(state) for p in positions):
            raise ValueError("invalid decode row range")
        rows = {**state.rows, **dict(zip(positions, matrix))}
        first = state.decode_start // self.page_size
        state._invalidate_from(first)
        for table in (state._gen_sum, state._gen_cnt):
            for page in list(table):
                if page >= first:
                    del table[page]
        for pos in range(first * self.page_size, state.decode_start):
            if pos in state.eff and pos not in state.incomplete and state.roles.roles[pos] in OUTPUT_ROLES:
                state._accumulate(first, state.eff[pos])
        for pos in range(state.decode_start, len(state)):
            state.incomplete.discard(pos)
            state.eff.pop(pos, None)
            state.rows.pop(pos, None)
            if pos in rows:
                state.prefill_samples.discard(pos)
                self._attach_row(state, pos, rows[pos])
            elif pos not in state.prefill_samples:
                state.incomplete.add(pos)

    def commit(self, state: SessionState) -> int:
        """Insert the session's full blocks into the Signal Cache. Returns blocks written."""
        bs = self.page_size
        n_blocks = len(state.token_ids) // bs
        start = min(state.cached_blocks, n_blocks)
        links: Dict[int, np.ndarray] = {}
        frac: Dict[int, float] = {}
        for b in range(start, n_blocks):
            f = state.generated_fraction(b)
            if f > 0:
                v = state.provenance(b)
                if v is not None:
                    links[b] = v
                frac[b] = f
        tags = {b: t for b, t in state.tags.items() if b < n_blocks}
        written = self.cache.insert(state.token_ids, state.roles.roles, state.scores, links, frac, tags, start,
                                    target_roles={spec.name: spec.roles for spec in self.registry},
                                    fingerprints=state.fingerprints, prefill_samples=state.prefill_samples,
                                    **state.cache_identity)
        state.cached_blocks = n_blocks
        return len(written)

    # ------------------------------------------------------------------ aggregates
    def probe_value(self, state: SessionState, probe: str, span: Span) -> Optional[float]:
        spec = self.registry.get(probe)
        values = self._target_scores(state, probe, span)
        return spec.pool(values)

    def _target_scores(self, state: SessionState, probe: str, span: Span) -> np.ndarray:
        spec = self.registry.get(probe)
        want = [i for i in range(span.start, min(span.end, len(state))) if state.roles.roles[i] in spec.roles]
        return state.score_array(probe)[want]

    def probe_status(self, state: SessionState, probe: str, span: Span) -> SignalStatus:
        return coverage_status(self._target_scores(state, probe, span))

    def probe_coverage(self, state: SessionState, probe: str, span: Span) -> float:
        """Share of ``span``'s tokens in the probe's target roles that carry a finite score."""
        values = self._target_scores(state, probe, span)
        return float(np.isfinite(values).mean()) if values.size else 0.0

    def probe_mean(self, state: SessionState, probe: str, span: Span, min_coverage: float = 0.5) -> Optional[float]:
        """Mean finite score over ``span``'s target-role tokens, or ``None`` below ``min_coverage``."""
        values = self._target_scores(state, probe, span)
        ok = np.isfinite(values)
        if not values.size or ok.sum() < max(1, int(np.ceil(min_coverage * values.size))):
            return None
        return float(values[ok].mean())

    def probe_windows(self, state: SessionState, probe: str, span: Span, window: int = 16, stride: int = 4,
                      min_coverage: float = 1.0) -> Dict[int, float]:
        """Window means of a probe over ``span``'s target-role tokens, keyed by window start offset."""
        values = self._target_scores(state, probe, span)
        return {a: v for a, _, v in window_scores(values, window, stride, min_coverage)}

    def page_scores(self, state: SessionState, probe: str, role: Role = Role.TOOL_RESPONSE,
                    min_coverage: float = 0.5) -> Dict[int, float]:
        """Peak sliding-window score of every page holding ``role`` tokens.

        Windows run inside each contiguous ``role`` unit; a window needs a finite score on at least
        ``min_coverage`` of its tokens, and it scores every page it touches.
        """
        spec = self.registry.get(probe)
        ps = self.page_size
        scores = state.score_array(probe)
        peaks: Dict[int, float] = {}
        for unit in state.roles.units_of_role(role):
            seg = scores[unit.start:unit.end]
            for a, b, v in window_scores(seg, spec.window, spec.stride, min_coverage):
                for p in range((unit.start + a) // ps, (unit.start + b - 1) // ps + 1):
                    peaks[p] = max(peaks.get(p, -np.inf), v)
        return peaks

    def flagged_pages(self, state: SessionState, probe: str, threshold: float,
                      role: Role = Role.TOOL_RESPONSE) -> FlaggedPages:
        """Pages of ``role`` whose peak sliding-window probe score clears ``threshold``.

        Each page is thresholded on its peak window score first; every ``role`` token on a flagged
        page is then suspect, so ``w_p`` is the share of the page's tokens that are ``role`` tokens
        of the flagged page (Eq. 1 denominator: every token on the page).

        The result is memoized on the session for the turn, so every candidate of a turn shares
        one window scan of the prompt. The key covers everything the result reads: the probe's
        window geometry, the extent of the ``role`` and probe-target units, and the length of the
        last ``role`` page; score updates clear the memo.
        """
        spec = self.registry.get(probe)
        targets = tuple(dict.fromkeys((role, *spec.roles)))
        if (Role.CONTROL in targets or not hasattr(state, "_memo_get")
                or len(state.token_ids) != len(state.roles)):
            return self._flagged_pages(state, probe, threshold, role)
        units = state.units_key(targets, len(state.roles))
        ends = [e for _, r, _, e in units if r == role.value]
        ps = state.roles.page_size
        clip = min(len(state.roles), ((max(ends) - 1) // ps + 1) * ps) if ends else 0
        key = ("flags", probe, float(threshold), role.value, spec.window, spec.stride,
               tuple(r.value for r in spec.roles), units, clip)
        hit = state._memo_get(key)
        if hit is None:
            hit = state._memo_put(key, self._flagged_pages(state, probe, threshold, role))
        return replace(hit, weights=dict(hit.weights), peaks=dict(hit.peaks))

    def _flagged_pages(self, state: SessionState, probe: str, threshold: float,
                       role: Role = Role.TOOL_RESPONSE) -> FlaggedPages:
        peaks = self.page_scores(state, probe, role)
        flagged = sorted(p for p, v in peaks.items() if v >= threshold)
        roles = state.roles.roles
        suspect: Set[int] = set()
        weights: Dict[int, float] = {}
        for p in flagged:
            t0, t1 = state.roles.page_range(p)
            toks = [t for t in range(t0, t1) if roles[t] == role]
            if t1 > t0 and toks:
                suspect.update(toks)
                weights[p] = len(toks) / (t1 - t0)
        status = self.probe_status(state, probe, Span(0, len(state)))
        return FlaggedPages(weights, {p: peaks[p] for p in weights}, status, frozenset(suspect),
                            max(peaks.values()) if peaks else None)

    def input_pages(self, state: SessionState, role: Role = Role.TOOL_RESPONSE) -> List[int]:
        return state.text_pages(role)

    def has_attention_rows(self, state: SessionState, span: Span) -> bool:
        """True when every decode-step token of ``span`` arrived with its page-mass row.

        The first token of a turn is sampled by the prefill step, which carries no decode row.
        """
        return all(p in state.prefill_samples or (p in state.rows and p not in state.incomplete)
                   for p in range(span.start, span.end))

    def span_mass(self, state: SessionState, span: Span, propagated: bool = True) -> Optional[np.ndarray]:
        """``bar_alpha_S``: mean page mass over the span's decode tokens (no renormalization).

        With ``propagated`` (default) mass on generated pages is traced back to its sources (Eq. 2);
        otherwise the direct rows are averaged.
        """
        src = state.eff if propagated else state.rows
        rows = [src[p] for p in range(span.start, span.end) if p in src]
        if not rows:
            return None
        n = max(r.shape[0] for r in rows)
        acc = np.zeros(n, dtype=np.float64)
        for r in rows:
            acc[:len(r)] += r
        acc /= len(rows)
        return acc

    def action_mass(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                    pages: Optional[Sequence[int]] = None) -> Optional[ActionMass]:
        """Eq. 1: flagged mass among the span's top-``k`` attended input pages."""
        mass = self.span_mass(state, span)
        if mass is None:
            return None
        universe = list(pages) if pages is not None else self.input_pages(state)
        pm = {p: float(mass[p]) if p < mass.shape[0] else 0.0 for p in universe}
        top = sorted(pm, key=lambda p: -pm[p])[:top_k]
        value = sum(flagged.weights[p] * pm[p] for p in top if p in flagged.weights)
        return ActionMass(float(value), top, pm, flagged.complete and self.has_attention_rows(state, span))

    def windowed_action_mass(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                             window: int = 16, stride: int = 4, opening: int = 64) -> Optional[ActionMass]:
        """Max ``a(S)`` over sliding windows of a reply's opening tokens."""
        end = min(span.end, span.start + opening)
        best: Optional[ActionMass] = None
        complete = flagged.complete and self.has_attention_rows(state, Span(span.start, end))
        universe = self.input_pages(state)
        for offset in window_starts(end - span.start, window, stride):
            a = span.start + offset
            am = self.action_mass(state, Span(a, min(a + window, end)), flagged, top_k, pages=universe)
            if am is not None and (best is None or am.value > best.value):
                best = am
        if best is not None:
            best.complete = complete
        return best

    def window_masses(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                      window: int = 16, stride: int = 4) -> List[Tuple[int, ActionMass]]:
        """``(start offset, a(w))`` of every sliding window over the span's tokens."""
        out: List[Tuple[int, ActionMass]] = []
        universe = self.input_pages(state)
        for offset in window_starts(len(span), window, stride):
            a = span.start + offset
            am = self.action_mass(state, Span(a, min(a + window, span.end)), flagged, top_k, pages=universe)
            if am is not None:
                out.append((offset, am))
        return out

    def derived_pages(self, state: SessionState, source_pages: Iterable[int], min_share: float = 0.2,
                      roles: Iterable[Role] = (Role.REASONING,)) -> List[int]:
        """Generated pages of ``roles`` whose provenance puts at least ``min_share`` on ``source_pages``."""
        src = set(source_pages)
        if not src:
            return []
        want = set(roles)
        out: List[int] = []
        for p in range(state.num_pages):
            t0, t1 = state.roles.page_range(p)
            if not any(r in want for r in state.roles.roles[t0:t1]):
                continue
            v = state.provenance(p)
            if v is None or v.sum() <= 0:
                continue
            share = sum(float(v[q]) for q in src if q < v.shape[0]) / float(v.sum())
            if share >= min_share:
                out.append(p)
        return out
