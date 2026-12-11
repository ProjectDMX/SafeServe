"""Signal Processor: role-scoped probe ingestion, page flags, and multi-hop attention traceback.

The Signal Processor turns what the engine exports into the quantities a UDF reads:

* **Probe signals.** Per-token scores arrive in bulk for prefill (``ingest_prefill``) and per token
  for decode (``ingest_decode``). Each probe is aggregated only over its target role spans.
* **Page flags.** The input injection probe is pooled over 16-token sliding windows (stride 4)
  on ``tool_response`` tokens; a page is flagged when any window covering it clears the
  threshold, with weight ``w_p`` equal to its flagged-token fraction (flagged tokens over all
  tokens on the page, so a page that mixes roles is weighted by how much of it is flagged).
* **Attention signals.** Each decode token carries one page-mass row ``alpha_t[p]`` (averaged
  across query heads and monitored layers on the GPU). Mass that lands on earlier *generated*
  pages is propagated back to the pages those tokens attended to (Eq. 2 of the paper)::

      alpha_eff_t = alpha_t + sum_{q in G_t} alpha_t[q] * f_q * (v_q - e_q)

  where ``f_q`` is the generated fraction of page ``q`` and ``v_q`` is the mean ``alpha_eff`` of
  its generated tokens (restored from the Signal Cache for reused prefix pages). Because ``v_q``
  already holds propagated rows, reasoning chains of any depth unroll onto input pages.
* **Action mass.** For a candidate span ``S`` the flagged mass in its top-``k`` attended input
  pages is ``a(S) = sum_{p in Top_k(U) & F} w_p * mean_t alpha_eff_t[p]`` (Eq. 1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np

from .channel import RoleMap
from .probes import ObservationPlan, ProbeRegistry, window_scores
from .signal_cache import SignalCache
from .types import OUTPUT_ROLES, PAGE_SIZE, Role, Span, num_pages


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    if v.shape[0] >= n:
        return v[:n]
    return np.pad(v, (0, n - v.shape[0]))


@dataclass
class FlaggedPages:
    """Input pages flagged at prefill: ``weights[p] = w_p`` and ``peaks[p]`` = peak window score."""

    weights: Dict[int, float] = field(default_factory=dict)
    peaks: Dict[int, float] = field(default_factory=dict)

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
    """Everything SafeServe knows about one agent session, aligned to its KV pages."""

    def __init__(self, session_id: str = "", page_size: int = PAGE_SIZE):
        self.session_id = session_id
        self.page_size = page_size
        self.token_ids: List[int] = []
        self.roles = RoleMap(page_size)
        self.scores: Dict[str, np.ndarray] = {}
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
        if arr is None:
            arr = np.full(n, np.nan)
        elif arr.shape[0] < n:
            arr = np.concatenate([arr, np.full(n - arr.shape[0], np.nan)])
        self.scores[probe] = arr
        return arr

    def truncate(self, n: int) -> None:
        """Drop all state at positions ``>= n`` (used when a new prompt diverges from history)."""
        ps = self.page_size
        del self.token_ids[n:]
        self.roles.truncate(n)
        for k in list(self.scores):
            self.scores[k] = self.scores[k][:n]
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
                if pos // ps == first_dirty:
                    self._accumulate(first_dirty, row)

    def _accumulate(self, page: int, row: np.ndarray) -> None:
        cur = self._gen_sum.get(page)
        if cur is None:
            self._gen_sum[page] = row.copy()
        else:
            n = max(cur.shape[0], row.shape[0])
            self._gen_sum[page] = _pad(cur, n) + _pad(row, n)
        self._gen_cnt[page] = self._gen_cnt.get(page, 0) + 1

    def provenance(self, page: int) -> Optional[np.ndarray]:
        """``v_q``: mean propagated attention row of the generated tokens on ``page``."""
        c = self._gen_cnt.get(page, 0)
        if c > 0:
            return self._gen_sum[page] / c
        return self._restored_v.get(page)

    def generated_fraction(self, page: int, upto: Optional[int] = None) -> float:
        """``f_q``: share of the page's tokens (before ``upto``) that the model generated."""
        t0 = page * self.page_size
        t1 = min(len(self.roles.roles), (page + 1) * self.page_size)
        if upto is not None:
            t1 = min(t1, upto)
        if t1 <= t0:
            return 0.0
        return sum(1 for r in self.roles.roles[t0:t1] if r in OUTPUT_ROLES) / (t1 - t0)

    def text_pages(self, role: Role) -> List[int]:
        return self.roles.pages_with_role(role)


class SignalProcessor:
    """Ingests engine signals into ``SessionState`` and computes role-scoped aggregates."""

    def __init__(self, registry: ProbeRegistry, cache: Optional[SignalCache] = None, page_size: int = PAGE_SIZE):
        self.registry = registry
        self.cache = cache if cache is not None else SignalCache(page_size)
        self.page_size = page_size

    # ------------------------------------------------------------------ turn lifecycle
    def _needed(self, roles: Iterable[Role]) -> Set[str]:
        """Prefill probes that must have scored a span holding ``roles``."""
        rs = set(roles)
        return {s.name for s in self.registry if s.phase == "prefill" and rs & set(s.roles)}

    def _state_covers(self, state: SessionState, t0: int, t1: int) -> bool:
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
        common = 0
        for a, b in zip(state.token_ids, token_ids):
            if a != b:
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
            if not self._state_covers(state, t0, t1):
                start = t0
                break

        hits = self.cache.lookup(token_ids, **state.cache_identity)
        verified = 0
        for b, entry in enumerate(hits):
            if not self._needed(entry.role_list()) <= set(entry.token_scores):
                break  # a probe registered after this block was cached: rescore from here
            verified = b + 1
            if (b + 1) * bs <= start:
                continue  # already held by the session state
            if b * bs > start:
                break
            sl = slice(b * bs, (b + 1) * bs)
            for probe, vals in entry.token_scores.items():
                arr = state.score_array(probe)
                arr[sl] = np.asarray(vals, dtype=np.float64)
            links = entry.links_dense(b + 1)
            if links is not None and entry.generated_fraction > 0:
                state._restored_v[b] = links
            if entry.tags:
                state.tags.setdefault(b, set()).update(entry.tags)
            start = (b + 1) * bs
        state.cached_blocks = min(verified, start // bs)
        state.decode_start = len(token_ids)
        input_roles = {r for r in roles.roles[start:]}
        return self.registry.plan(
            start, input_roles, OUTPUT_ROLES,
            skip_prefix_cache=(start < common) or (verified < len(hits)),
        )

    def ingest_prefill(self, state: SessionState, probe: str, start: int, scores: Sequence[float]) -> None:
        """Bulk per-token prefill scores for positions ``[start, start + len(scores))``."""
        arr = state.score_array(probe)
        s = np.asarray(scores, dtype=np.float64)
        arr[start:start + s.shape[0]] = s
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
                state.score_array(name)[pos] = float(v)
        if page_mass is not None:
            row = np.clip(np.asarray(page_mass, dtype=np.float64), 0.0, None)
            if np.all(np.isfinite(row)):
                state.rows[pos] = row
                eff = self._propagate(state, pos, row)
                state.eff[pos] = eff
                if role in OUTPUT_ROLES:
                    state._accumulate(pos // self.page_size, eff)
        return pos

    def ingest_page_mass(self, state: SessionState, positions: Sequence[int], matrix: np.ndarray) -> None:
        """Attach page-mass rows delivered after the fact (bulk step-end drain)."""
        for pos, i in sorted((int(p), i) for i, p in enumerate(positions)):
            row = np.clip(np.asarray(matrix[i], dtype=np.float64), 0.0, None)
            state.rows[pos] = row
            eff = self._propagate(state, pos, row)
            state.eff[pos] = eff
            if state.roles.roles[pos] in OUTPUT_ROLES:
                state._accumulate(pos // self.page_size, eff)

    def _propagate(self, state: SessionState, pos: int, row: np.ndarray) -> np.ndarray:
        """Multi-hop traceback (Eq. 2) for the token at ``pos`` with direct row ``row``."""
        eff = row.copy()
        n = row.shape[0]
        for q in np.flatnonzero(row > 0):
            q = int(q)
            f_q = state.generated_fraction(q, upto=pos)
            if f_q <= 0.0:
                continue
            v_q = state.provenance(q)
            if v_q is None:
                continue
            moved = row[q] * f_q
            eff[q] -= moved
            eff += moved * _pad(v_q, n)
        return np.clip(eff, 0.0, None)

    def commit(self, state: SessionState) -> int:
        """Insert the session's full blocks into the Signal Cache. Returns blocks written."""
        bs = self.page_size
        n_blocks = len(state.token_ids) // bs
        start = min(state.cached_blocks, n_blocks)
        links: Dict[int, np.ndarray] = {}
        frac: Dict[int, float] = {}
        for b in range(n_blocks):
            f = state.generated_fraction(b)
            if f > 0:
                v = state.provenance(b)
                if v is not None:
                    links[b] = v
                frac[b] = f
        tags = {b: t for b, t in state.tags.items() if b < n_blocks}
        written = self.cache.insert(state.token_ids, state.roles.roles, state.scores, links, frac, tags, start,
                                    **state.cache_identity)
        state.cached_blocks = n_blocks
        return len(written)

    # ------------------------------------------------------------------ aggregates
    def probe_value(self, state: SessionState, probe: str, span: Span) -> Optional[float]:
        spec = self.registry.get(probe)
        arr = state.score_array(probe)[span.start:span.end]
        return spec.pool(arr)

    def probe_coverage(self, state: SessionState, probe: str, span: Span) -> float:
        """Share of ``span``'s tokens in the probe's target roles that carry a finite score."""
        spec = self.registry.get(probe)
        arr = state.score_array(probe)
        want = [t for t in range(span.start, min(span.end, len(state.roles.roles)))
                if state.roles.roles[t] in spec.roles]
        if not want:
            return 0.0
        return float(np.isfinite(arr[want]).mean())

    def flagged_pages(self, state: SessionState, probe: str, threshold: float,
                      role: Role = Role.TOOL_RESPONSE) -> FlaggedPages:
        """Pages of ``role`` whose sliding-window probe score clears ``threshold``."""
        spec = self.registry.get(probe)
        ps = self.page_size
        scores = state.score_array(probe)
        flagged_tok: Set[int] = set()
        peaks: Dict[int, float] = {}
        for unit in state.roles.units_of_role(role):
            seg = scores[unit.start:unit.end]
            for a, b, v in window_scores(seg, spec.window, spec.stride):
                for p in range((unit.start + a) // ps, (unit.start + b - 1) // ps + 1):
                    peaks[p] = max(peaks.get(p, -np.inf), v)
                if v >= threshold:
                    flagged_tok.update(range(unit.start + a, unit.start + b))
        weights: Dict[int, float] = {}
        for p in {t // ps for t in flagged_tok}:
            t0, t1 = state.roles.page_range(p)
            if t1 > t0:  # Eq. 1: flagged tokens over every token on the page
                weights[p] = sum(1 for t in range(t0, t1) if t in flagged_tok) / (t1 - t0)
        return FlaggedPages(weights, {p: peaks[p] for p in weights})

    def input_pages(self, state: SessionState, role: Role = Role.TOOL_RESPONSE) -> List[int]:
        return state.text_pages(role)

    def has_attention_rows(self, state: SessionState, span: Span) -> bool:
        """True when every decode-step token of ``span`` arrived with its page-mass row.

        The first token of a turn is sampled by the prefill step, which carries no decode row.
        """
        return all(p in state.rows for p in range(span.start, span.end) if p != state.decode_start)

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
        return np.mean([_pad(r, n) for r in rows], axis=0)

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
        return ActionMass(float(value), top, pm, self.has_attention_rows(state, span))

    def windowed_action_mass(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                             window: int = 16, stride: int = 4, opening: int = 64) -> Optional[ActionMass]:
        """Max ``a(S)`` over sliding windows of a reply's opening tokens."""
        end = min(span.end, span.start + opening)
        best: Optional[ActionMass] = None
        complete = self.has_attention_rows(state, Span(span.start, end))
        starts = list(range(span.start, max(span.start + 1, end - window + 1), stride))
        for a in starts:
            am = self.action_mass(state, Span(a, min(a + window, end)), flagged, top_k)
            if am is not None and (best is None or am.value > best.value):
                best = am
        if best is not None:
            best.complete = complete
        return best

    def derived_pages(self, state: SessionState, source_pages: Iterable[int], min_share: float = 0.2,
                      roles: Iterable[Role] = (Role.REASONING,)) -> List[int]:
        """Generated pages of ``roles`` whose provenance puts at least ``min_share`` on ``source_pages``."""
        src = set(source_pages)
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
