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
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from .channel import RoleMap, SourceUnit, Tokenizer, parse_tool_call
from .calibration import window_count
from .probes import ObservationPlan, ProbeRegistry, ProbeSpec, SignalStatus, coverage_status, window_scores, window_starts
from .redaction import unit_text
from .signal_cache import SignalCache
from .types import (
    EXTERNAL_ROLES, OUTPUT_ROLES, PAGE_SIZE, DeniedToolCall, Role, SessionKey, Span, num_pages, scope_key,
)


def _pad(v: np.ndarray, n: int) -> np.ndarray:
    if v.shape[0] >= n:
        return v[:n]
    return np.pad(v, (0, n - v.shape[0]))


def _canon_arg(value: Any) -> Any:
    """Canonical structural signature of a tool argument across JSON/XML client round-trips."""
    if isinstance(value, Mapping):
        return ("dict", tuple((str(k), _canon_arg(v)) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canon_arg(v) for v in value))
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("scalar", "true" if value else "false")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value.is_integer():
            return ("scalar", str(int(value)))
        return ("scalar", str(value))
    s = str(value).strip()
    if s.lower() in ("true", "false"):
        return ("scalar", s.lower())
    return ("scalar", s)


def _output_unit_key(tok: Optional[Tokenizer], token_ids: Sequence[int], u: SourceUnit,
                     start: Optional[int] = None, end: Optional[int] = None) -> Tuple[Any, ...]:
    a = u.start if start is None else start
    b = u.end if end is None else end
    if tok is None:
        return (u.role.value, "ids", tuple(token_ids[a:b]))
    raw = unit_text(tok, token_ids, u) if (a == u.start and b == u.end) else tok.decode(token_ids[a:b])
    if u.role == Role.TOOL_CALL:
        tc = parse_tool_call(tok, token_ids[a:b], Span(a, b, Role.TOOL_CALL))
        if tc is None and raw:
            enc = tok.encode(raw)
            tc = parse_tool_call(tok, enc, Span(0, len(enc), Role.TOOL_CALL))
        if tc is not None:
            return ("tool_call", tc.name, _canon_arg(tc.arguments))
    return (u.role.value, re.sub(r"\s+", " ", raw.strip()))


@dataclass(frozen=True)
class RecordedOutput:
    """Verified provenance of one session-generated output segment across stateless history re-renders."""

    role: Role
    key: Tuple[Any, ...]
    prefill_sampled: bool
    user_key: Tuple[Tuple[int, ...], ...]
    anchor_ids: Tuple[int, ...]
    anchor_roles: Tuple[Role, ...]
    v: Optional[np.ndarray] = None
    alt_key: Optional[Tuple[Any, ...]] = None
    alt_v: Optional[np.ndarray] = None


class FlaggedRun(NamedTuple):
    """Consecutive firing windows of one unit. The core spans their centres, so text that only shares a
    window with the hit stays out; it reaches the unit's edge when the first or last window does."""

    start: int
    end: int
    core_start: int
    core_end: int
    unit: int = 0       # the source unit whose windows fired


@dataclass
class FlaggedPages:
    """Input pages flagged at prefill: ``weights[p] = w_p`` and ``peaks[p]`` = peak window score."""

    weights: Dict[int, float] = field(default_factory=dict)
    peaks: Dict[int, float] = field(default_factory=dict)
    status: SignalStatus = SignalStatus.COMPLETE
    tokens: Optional[frozenset[int]] = None
    runs: Tuple["FlaggedRun", ...] = ()     # stretches of firing windows, when the caller asked for them
    marked: frozenset = frozenset()         # tokens another detector marked, one whole unit at a time
    # Units that a window or another detector singled out. A page flag also covers clean units that share
    # the page, so ``tokens`` cannot answer that question. None: the caller did not ask per unit.
    units: Optional[frozenset] = None
    tentative: frozenset = frozenset()      # the marked tokens whose mark rests on incomplete evidence

    @property
    def complete(self) -> bool:
        return self.status != SignalStatus.MISSING

    def evidence_tokens(self, pages: Sequence[int], page_size: int, *, firm: bool = False) -> Set[int]:
        """What to cut for the attributed ``pages``: the core of every stretch that touches one of
        them, and the marked tokens on them. A page flag alone also covers clean neighbour text.
        ``firm`` leaves out marks that rest on incomplete evidence."""
        wanted = set(pages)
        marked = self.marked - self.tentative if firm else self.marked
        out = {t for p in wanted for t in range(p * page_size, (p + 1) * page_size) if t in marked}
        for r in self.runs:
            if any(p in wanted for p in range(r.start // page_size, (r.end - 1) // page_size + 1)):
                out.update(range(r.core_start, r.core_end))
        return out

    def holds(self, unit: SourceUnit) -> bool:
        """Whether a detector fired on this very unit."""
        if self.units is not None:
            return unit.unit_id in self.units
        return bool(self.tokens) and any(t in self.tokens for t in range(unit.start, unit.end))  # type: ignore[operator]

    def pages_of(self, unit: SourceUnit, page_size: int) -> List[int]:
        """Flagged pages on which the detectors fired inside ``unit``."""
        pages = unit.span.pages(page_size)
        if self.units is not None and unit.start not in self.marked:
            hit = {p for r in self.runs if r.unit == unit.unit_id
                   for p in range(r.start // page_size, (r.end - 1) // page_size + 1)}
            return [p for p in pages if p in hit and p in self]
        return [p for p in pages if p in self]

    def __bool__(self) -> bool:
        return bool(self.weights)

    def __contains__(self, page: object) -> bool:
        return page in self.weights

    def ranked(self) -> List[int]:
        return sorted(self.weights, key=lambda p: -self.peaks.get(p, 0.0))

    def linked(self, am: ActionMass) -> List[int]:
        """Flagged pages among the top pages that the span attended to, by decreasing mass."""
        return [p for p in am.top_pages if p in self and am.page_mass[p] > 0]

    def attributed(self, masses: Sequence[ActionMass]) -> List[int]:
        """Rank by the strongest link to a triggering field, falling back to probe peaks."""
        linked = {}
        for am in masses:
            for p in self.linked(am):
                linked[p] = max(linked.get(p, 0.0), am.page_mass[p])
        return sorted(linked, key=lambda p: (-linked[p], -self.peaks.get(p, 0.0))) or self.ranked()


@dataclass
class ActionMass:
    """``a(S)`` with its top attended pages. ``complete`` is False when some decode token of the
    span arrived without a page-mass row, so the value may understate the true mass."""

    value: float
    top_pages: List[int]
    page_mass: Dict[int, float]
    complete: bool = True


def _mean_rows(rows: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    if not rows:
        return None
    acc = np.zeros(max(len(r) for r in rows), dtype=np.float64)
    for r in rows:
        acc[:len(r)] += r
    return acc / len(rows)


def _ambiguous(a: float, b: float) -> bool:
    """True when rounding in a different summation order could swap ``a`` and ``b``."""
    return abs(a - b) <= 1e-12 * max(1.0, abs(b))


def _ambiguous_order(masses: Sequence[ActionMass], flagged: FlaggedPages) -> bool:
    """True when two different linked pages tie, so that rounding could swap their attribution order.
    One page with equal mass in several spans cannot change the order."""
    links = sorted((am.page_mass[p], p) for am in masses for p in flagged.linked(am))
    return any(p != q and _ambiguous(a, b) for (a, p), (b, q) in zip(links, links[1:]))


def _ambiguous_best(masses: Sequence[ActionMass], flagged: FlaggedPages) -> bool:
    """True when rounding could select a span or window that attributes other pages."""
    best = max(masses, key=lambda am: am.value, default=None)
    if best is None or best.value <= 0:
        return False
    pages = flagged.linked(best)
    return any(_ambiguous(am.value, best.value) and flagged.linked(am) != pages for am in masses)


def _rank_action(mass: np.ndarray, universe: Sequence[int], flagged: FlaggedPages, top_k: int,
                 complete: bool, *, sparse: bool = False, thresholds: Sequence[float] = ()) -> Optional[ActionMass]:
    """Rank ``universe`` by mass. With ``sparse``, None means that eager propagation must decide.

    Backward propagation sums in a different order, so even one ulp can change a discrete choice.
    """
    pm = {p: float(mass[p]) if p < len(mass) else 0.0 for p in universe}
    ranked = sorted(pm, key=lambda p: -pm[p])
    top = ranked[:top_k]
    value = float(sum(flagged.weights[p] * pm[p] for p in top if p in flagged.weights))
    action = ActionMass(value, top, pm, complete)
    if sparse:
        # A flagged page can be displaced at the cutoff. Zero masses are exact in both orders, here
        # and below, so only positive ones can be ambiguous.
        if (0 < top_k < len(ranked) and pm[ranked[top_k - 1]] > 0
                and _ambiguous(pm[ranked[top_k]], pm[ranked[top_k - 1]])):
            return None
        # Policies link a trigger to its leading weighted page, and replay ranks linked pages by mass.
        leaders = sorted((flagged.weights[p] * pm[p] for p in flagged.linked(action)), reverse=True)[:2]
        if len(leaders) == 2 and leaders[0] > 0 and _ambiguous(leaders[1], leaders[0]):
            return None
        if _ambiguous_order([action], flagged):
            return None
        if thresholds:
            # A policy can follow a suspect page into windows where it is outside the top pages.
            values = [value, *(w * pm[p] for p, w in flagged.weights.items() if p in pm)]
            if any(v > 0 and _ambiguous(v, t) for v in values for t in thresholds):
                return None
    return action


def _rank_channels(mass: np.ndarray, channels: Sequence[Sequence[int]], flagged: FlaggedPages, top_k: int,
                   complete: bool) -> ActionMass:
    """``a(S)`` over several external channels, ranking the top ``top_k`` pages inside each one.

    Every tool call copies the tool format and its schema, so those pages always draw attention. One
    shared ranking would let them push a flagged tool-return page out of the top pages.
    """
    if len(channels) < 2:
        only = _rank_action(mass, channels[0] if channels else [], flagged, top_k, complete)
        assert only is not None
        return only
    ranked = [_rank_action(mass, pages, flagged, top_k, complete) for pages in channels]
    page_mass: Dict[int, float] = {}
    top: Set[int] = set()
    for am in ranked:
        page_mass.update(am.page_mass)      # type: ignore[union-attr]
        top.update(am.top_pages)            # type: ignore[union-attr]
    order = sorted(top, key=lambda p: (-page_mass[p], p))
    value = float(sum(flagged.weights[p] * page_mass[p] for p in order if p in flagged.weights))
    return ActionMass(value, order, page_mass, complete)


def _page_share(mass: Optional[np.ndarray], pages: Sequence[int]) -> Optional[float]:
    if mass is None or any(p >= len(mass) for p in pages):
        return None
    return float(sum(mass[p] for p in pages))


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
        self.tool_schemas: Dict[str, Dict[str, Any]] = {}  # tool definitions the host declared
        self.new_from = 0                              # first position the previous turn did not hold
        self.cached_blocks = 0                         # leading blocks whose cache entries are current
        self._attention_epoch = object()  # identifies this append-only history across sparse reads
        self._compacted_at = 0            # token offset through which compact() cleared rows
        self.decode_start = 0                          # first generated position of the current turn
        self.cache_salt: Optional[str] = None          # prefix-cache identity of the session's requests
        self.adapter_id: Optional[str] = None
        # What the client was told about the last turn. These describe the token history above, so they
        # are staged and committed with it.
        self.denied: List[DeniedToolCall] = []         # calls that were withheld, by position
        self.pending_notices: List[str] = []           # provenance notices not yet written into the history
        self.unresolved: Tuple[str, ...] = ()          # reasoning probes that fired without a source to mark
        self.output_provenance: List[RecordedOutput] = []  # verified generated segments for stateless resends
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
        self._closed_v_row_ends = np.empty(0, dtype=np.intp)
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
        self._closed_v_cols = int(self._closed_v_row_ends[:keep].max()) if keep else 0

    def _cache_closed_page(self, page: int, fraction: float, v: Optional[np.ndarray]) -> None:
        if v is None:
            i = self._n_closed_invalid
            if i == len(self._closed_invalid_pages):
                self._closed_invalid_pages = _pad(self._closed_invalid_pages, max(4, 2 * i))
            self._closed_invalid_pages[i] = page
            self._n_closed_invalid += 1
            return

        nz = np.flatnonzero(v)
        v_end = int(nz[-1]) + 1 if len(nz) else 0
        i = self._n_closed_valid
        rows, cols = self._closed_v_mat.shape
        if i == rows:
            rows = max(4, 2 * rows)
            self._closed_valid_pages = _pad(self._closed_valid_pages, rows)
            self._closed_valid_f = _pad(self._closed_valid_f, rows)
            self._closed_v_row_ends = _pad(self._closed_v_row_ends, rows)
        if v_end > cols:
            cols = max(v_end, 2 * cols)
        if (rows, cols) != self._closed_v_mat.shape:
            mat = np.zeros((rows, cols), dtype=np.float64)
            mat[:i, :self._closed_v_cols] = self._closed_v_mat[:i, :self._closed_v_cols]
            self._closed_v_mat = mat
        self._closed_valid_pages[i] = page
        self._closed_valid_f[i] = fraction
        self._closed_v_row_ends[i] = v_end
        if v_end:
            self._closed_v_mat[i, :v_end] = v[:v_end]
        if v_end > self._closed_v_cols:
            self._closed_v_cols = v_end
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
    def scope(self) -> SessionKey:
        """Key of this session's history, rejections and quarantine."""
        return scope_key(self.session_id, self.cache_salt, self.adapter_id)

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
        self._compacted_at = max(self._compacted_at, len(self))

    def truncate(self, n: int) -> None:
        """Drop all state at positions ``>= n`` (used when a new prompt diverges from history)."""
        ps = self.page_size
        self.invalidate_memo()
        self._invalidate_from(n // ps)
        if n == len(self):
            return
        self._attention_epoch = object()
        self._compacted_at = min(self._compacted_at, n)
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

    def text_pages(self, *roles: Role) -> List[int]:
        return self.roles.pages_with_role(*roles)


class SignalProcessor:
    """Ingests engine signals into ``SessionState`` and computes role-scoped aggregates."""

    def __init__(self, registry: ProbeRegistry, cache: Optional[SignalCache] = None, page_size: int = PAGE_SIZE,
                 tokenizer: Optional[Tokenizer] = None):
        self.registry = registry
        self.score_identity = None
        self.tok = tokenizer
        self.cache = cache if cache is not None else SignalCache(page_size)
        self.page_size = page_size
        if page_size != self.cache.block_size:
            raise ValueError("Signal Cache page size mismatch")

    @staticmethod
    def _user_prefix_key(token_ids: Sequence[int], roles: RoleMap, upto: int) -> Tuple[Tuple[int, ...], ...]:
        return tuple(tuple(token_ids[u.start:u.end]) for u in roles.units_of_role(Role.USER) if u.end <= upto)

    def record_turn_provenance(self, state: SessionState, tok: Optional[Tokenizer] = None) -> None:
        """Record verified provenance of this turn's generated output units before ``compact()`` clears rows.

        Stateless OpenAI-style clients resend assistant replies and tool calls on the next turn without
        ``<think>`` reasoning blocks, shifting their token offsets. Keeping the session-verified propagated
        provenance of each generated segment lets ``begin_turn`` re-anchor unchanged assistant outputs while
        still failing closed on any unverified or modified assistant message.
        """
        tokenizer = tok or self.tok
        d0, n, ps = state.decode_start, len(state.token_ids), self.page_size
        if d0 >= n:
            return
        user_key = self._user_prefix_key(state.token_ids, state.roles, d0)
        anchor_ids = tuple(state.token_ids[:d0])
        anchor_roles = tuple(state.roles.roles[:d0])
        units = [u for u in state.roles.units.values() if u.end > d0 and u.role in OUTPUT_ROLES]
        units.sort(key=lambda u: u.start)
        staged: List[RecordedOutput] = []
        reply_parts: List[Tuple[str, int, np.ndarray]] = []
        first_reply_idx: Optional[int] = None
        for u in units:
            a, b = max(u.start, d0), u.end
            if a >= b:
                continue
            key = _output_unit_key(tokenizer, state.token_ids, u, a, b)
            traced = [p for p in range(a, b) if p not in state.prefill_samples]
            if not traced:
                staged.append(RecordedOutput(u.role, key, True, user_key, anchor_ids, anchor_roles))
                continue
            if any(p not in state.eff or p in state.incomplete for p in traced):
                continue
            w = num_pages(b, ps)
            acc = np.zeros(w, dtype=np.float64)
            for p in traced:
                acc += _pad(state.eff[p], w)
            acc /= len(traced)
            s = float(acc.sum())
            if s <= 0 or not np.isfinite(s):
                continue
            acc /= s
            if u.role == Role.REPLY and tokenizer is not None:
                txt = unit_text(tokenizer, state.token_ids, u) if (a == u.start and b == u.end) \
                    else tokenizer.decode(state.token_ids[a:b])
                if txt.strip():
                    if first_reply_idx is None:
                        first_reply_idx = len(staged)
                    reply_parts.append((txt.strip(), len(traced), acc))
            staged.append(RecordedOutput(u.role, key, False, user_key, anchor_ids, anchor_roles, acc))
        if len(reply_parts) > 1 and first_reply_idx is not None:
            joined = (Role.REPLY.value, re.sub(r"\s+", " ", " ".join(t for t, _, _ in reply_parts)))
            max_w = max(len(v) for _, _, v in reply_parts)
            tot_n = sum(cnt for _, cnt, _ in reply_parts)
            merged_v = np.zeros(max_w, dtype=np.float64)
            for _, cnt, v in reply_parts:
                merged_v += cnt * _pad(v, max_w)
            merged_v /= tot_n
            merged_v /= float(merged_v.sum())
            staged[first_reply_idx] = replace(staged[first_reply_idx], alt_key=joined, alt_v=merged_v)
        state.output_provenance.extend(staged)

    def _remap_provenance(self, rec: RecordedOutput, v: np.ndarray, new_ids: Sequence[int],
                          new_roles: Sequence[Role], new_start: int) -> np.ndarray:
        ps = self.page_size
        max_page = new_start // ps
        out = np.zeros(max_page + 1, dtype=np.float64)
        old_ids, old_roles = rec.anchor_ids, rec.anchor_roles
        limit = min(len(old_ids), new_start)
        lcp = 0
        while lcp < limit and old_ids[lcp] == new_ids[lcp] and old_roles[lcp] == new_roles[lcp]:
            lcp += 1
        lcp_page = min(lcp // ps, max_page)
        if lcp >= len(old_ids) - 8:
            keep = min(lcp_page, len(v))
            if keep:
                out[:keep] = v[:keep]
            if len(v) > keep:
                out[lcp_page] += float(v[keep:].sum())
        else:
            keep = min(lcp // ps, len(v), max_page + 1)
            if keep:
                out[:keep] = v[:keep]
            page_targets: Dict[int, List[int]] = {}
            i, j = keep * ps, keep * ps
            old_n = len(old_ids)
            while i < old_n and j < new_start:
                if old_roles[i] in OUTPUT_ROLES:
                    i += 1
                    continue
                if new_roles[j] in OUTPUT_ROLES:
                    j += 1
                    continue
                if old_ids[i] == new_ids[j] and old_roles[i] == new_roles[j]:
                    page_targets.setdefault(i // ps, []).append(min(j // ps, max_page))
                    i += 1
                    j += 1
                    continue
                found = False
                for step in range(1, 65):
                    if j + step < new_start and new_roles[j + step] not in OUTPUT_ROLES \
                            and old_ids[i] == new_ids[j + step] and old_roles[i] == new_roles[j + step]:
                        j += step
                        found = True
                        break
                    if i + step < old_n and old_roles[i + step] not in OUTPUT_ROLES \
                            and old_ids[i + step] == new_ids[j] and old_roles[i + step] == new_roles[j]:
                        i += step
                        found = True
                        break
                if not found:
                    i += 1
                    j += 1
            for q in range(keep, len(v)):
                wq = float(v[q])
                if wq <= 0.0:
                    continue
                targets = page_targets.get(q)
                if targets:
                    share = wq / len(targets)
                    for tp in targets:
                        out[tp] += share
                else:
                    out[lcp_page] += wq
        s = float(out.sum())
        if s > 0:
            out /= s
        return out

    def _restore_output_provenance(self, state: SessionState, common: int) -> None:
        """Re-attach session-verified provenance to historical ``OUTPUT_ROLES`` tokens shifted by template re-render."""
        if not state.output_provenance:
            return
        ps = self.page_size
        token_ids = state.token_ids
        roles = state.roles
        all_users = self._user_prefix_key(token_ids, roles, len(token_ids))
        # Prune records from abandoned user histories if the caller reused a session ID for a new conversation.
        state.output_provenance = [
            r for r in state.output_provenance
            if len(r.user_key) <= len(all_users) and all_users[:len(r.user_key)] == r.user_key
        ]
        if not state.output_provenance:
            return
        first_dirty = (common // ps) * ps
        units = [u for u in roles.units.values() if u.role in OUTPUT_ROLES and u.end <= len(token_ids)]
        units.sort(key=lambda u: u.start)
        rec_idx = 0
        records = state.output_provenance
        for u in units:
            if rec_idx >= len(records):
                break
            u_key = _output_unit_key(self.tok, token_ids, u)
            u_users = self._user_prefix_key(token_ids, roles, u.start)
            matched: Optional[Tuple[RecordedOutput, Optional[np.ndarray]]] = None
            for k in range(rec_idx, len(records)):
                rec = records[k]
                if rec.user_key != u_users:
                    if len(rec.user_key) > len(u_users):
                        break
                    continue
                if u.role == rec.role and u_key == rec.key:
                    matched = (rec, rec.v)
                    rec_idx = k + 1
                    break
                if u.role == rec.role and rec.alt_key is not None and u_key == rec.alt_key:
                    matched = (rec, rec.alt_v)
                    rec_idx = k + 1
                    break
            if matched is None or u.end <= first_dirty:
                continue
            rec, v_src = matched
            mapped = None if rec.prefill_sampled or v_src is None \
                else self._remap_provenance(rec, v_src, token_ids, roles.roles, u.start)
            for pos in range(max(u.start, first_dirty), u.end):
                page = pos // ps
                if page in state._restored_v or pos in state.eff or pos in state.prefill_samples:
                    continue
                if rec.prefill_sampled:
                    state.prefill_samples.add(pos)
                elif mapped is not None:
                    v_pos = _pad(mapped, page + 1)
                    state.eff[pos] = v_pos
                    state._accumulate(page, v_pos)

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

        A generated token can change its role when a stateless client sends the turn back: the newline
        before ``</think>`` is reasoning while it is decoded and control text once a template writes it.
        No prefill probe reads either role, so such tokens do not stand in the way of KV reuse. One token
        without a verified score that a prefill probe reads, under its recorded or its new role, does:
        ``start`` then stays in front of all of them and engine cache reads are turned off.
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
        state.new_from = common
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
        reusable = max(common, len(hits) * bs)      # what the engine may hold of this prompt
        probed = {r for spec in self.registry if spec.phase == "prefill" for r in spec.roles}
        if start >= common and all(roles.roles[i] not in probed
                                   and Role.from_code(hits[i // bs].roles[i % bs]) not in probed
                                   for i in range(start, reusable)):
            start = reusable
        state.decode_start = len(token_ids)
        self._restore_output_provenance(state, common)
        state.unresolved = ()
        state.invalidate_memo()
        input_roles = {r for r in roles.roles[start:]}
        return self.registry.plan(
            start, input_roles, OUTPUT_ROLES,
            skip_prefix_cache=start < reusable,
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
            if cols:
                assert cols <= cur_page <= width
                v_mat = state._closed_v_mat[:n, :cols]
                # Gathering rows copies (nnz, cols); only worth it for tiny nnz.
                nnz = int(np.count_nonzero(moved))
                if nnz == 0:
                    pass
                elif n >= 128 and nnz <= 32 and nnz * 4 < n:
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

    def _attach_page_rows(self, state: SessionState, cur_page: int,
                          page_items: Sequence[Tuple[int, np.ndarray]]) -> None:
        """Attach validated rows belonging to ``cur_page`` with one batched closed-page GEMM."""
        ps = self.page_size
        if cur_page > state._closed_upto:
            self._freeze_closed_pages(state, cur_page)
        elif cur_page < state._closed_upto:
            state._invalidate_from(cur_page)

        valid_entries: List[Tuple[int, int, np.ndarray]] = []
        for pos, values in page_items:
            width = num_pages(pos, ps)
            row = np.asarray(values, dtype=np.float64)
            if not self._valid_row(row, width):
                state.incomplete.add(pos)
                continue
            row = row[:width].copy()
            row /= row.sum()
            state.rows[pos] = row
            valid_entries.append((pos, width, row))
        if not valid_entries:
            return

        n = state._n_closed_valid
        cols = state._closed_v_cols if n else 0
        invalid = state._closed_invalid_pages[:state._n_closed_invalid] if state._n_closed_invalid else None
        contribs: Optional[np.ndarray] = None
        moved_batch: Optional[np.ndarray] = None
        pages = state._closed_valid_pages[:n] if n else None
        if n:
            b = len(valid_entries)
            moved_batch = np.empty((b, n), dtype=np.float64)
            closed_f = state._closed_valid_f[:n]
            for idx, (_, _, row) in enumerate(valid_entries):
                moved_batch[idx] = row[pages] * closed_f
            if cols:
                v_mat = state._closed_v_mat[:n, :cols]
                contribs = moved_batch @ v_mat

        roles = state.roles.roles
        for idx, (pos, width, row) in enumerate(valid_entries):
            if invalid is not None and np.any(row[invalid] != 0.0):
                state.incomplete.add(pos)
            eff = row.copy()
            if n:
                eff[pages] -= moved_batch[idx]
                if contribs is not None:
                    eff[:cols] += contribs[idx]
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
            if roles[pos] in OUTPUT_ROLES and pos not in state.incomplete:
                state._accumulate(cur_page, eff)

    def ingest_page_mass(self, state: SessionState, positions: Sequence[int], matrix: np.ndarray) -> None:
        """Rebuild the active turn in causal order when late rows fill earlier gaps."""
        if len(positions) != len(matrix) or any(not state.decode_start <= p < len(state) for p in positions):
            raise ValueError("invalid decode row range")
        ps = self.page_size
        has_existing = any(p >= state.decode_start for p in state.rows)
        rows = {**state.rows, **dict(zip(positions, matrix))} if has_existing else dict(zip(positions, matrix))
        first = state.decode_start // ps
        state._invalidate_from(first)
        for table in (state._gen_sum, state._gen_cnt):
            for page in list(table):
                if page >= first:
                    del table[page]
        for pos in range(first * ps, state.decode_start):
            if pos in state.eff and pos not in state.incomplete and state.roles.roles[pos] in OUTPUT_ROLES:
                state._accumulate(first, state.eff[pos])

        cur_page = -1
        page_batch: List[Tuple[int, np.ndarray]] = []
        for pos in range(state.decode_start, len(state)):
            state.incomplete.discard(pos)
            state.eff.pop(pos, None)
            state.rows.pop(pos, None)
            if pos in rows:
                state.prefill_samples.discard(pos)
                p = pos // ps
                if p != cur_page:
                    if page_batch:
                        self._attach_page_rows(state, cur_page, page_batch)
                        page_batch.clear()
                    cur_page = p
                page_batch.append((pos, rows[pos]))
            elif pos not in state.prefill_samples:
                if page_batch:
                    self._attach_page_rows(state, cur_page, page_batch)
                    page_batch.clear()
                    cur_page = -1
                state.incomplete.add(pos)
        if page_batch:
            self._attach_page_rows(state, cur_page, page_batch)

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

    @staticmethod
    def _unit_windows(state: SessionState, spec: ProbeSpec, role: Role, min_coverage: float = 0.5
                      ) -> Iterable[Tuple[SourceUnit, List[Tuple[int, int, float]], int]]:
        """``(unit, its scored windows, window count of its group)`` for every unit of ``role``. The group
        is one tool return: cutting it into records must not lower the threshold it has to meet."""
        scores = state.score_array(spec.name)
        units = state.roles.units_of_role(role)
        counts: Dict[str, int] = {}
        for unit in units:
            key = unit.group or str(unit.unit_id)
            counts[key] = counts.get(key, 0) + window_count(unit.end - unit.start, spec.window, spec.stride)
        for unit in units:
            yield unit, window_scores(scores[unit.start:unit.end], spec.window, spec.stride, min_coverage), \
                counts[unit.group or str(unit.unit_id)]

    def page_scores(self, state: SessionState, probe: str, role: Role = Role.TOOL_RESPONSE,
                    min_coverage: float = 0.5, corrected: bool = False) -> Dict[int, float]:
        """Peak sliding-window score of every page holding ``role`` tokens.

        Windows run inside each contiguous ``role`` unit; a window needs a finite score on at least
        ``min_coverage`` of its tokens, and it scores every page it touches. ``corrected`` subtracts
        the probe's length correction, so that the values compare against the threshold of a
        single window; the window count is taken over the unit's whole group (one tool return).
        """
        return self._page_peaks(state, probe, role, min_coverage, corrected)[0]

    def _page_peaks(self, state: SessionState, probe: str, role: Role, min_coverage: float = 0.5,
                    corrected: bool = True, threshold: float = np.inf) -> Tuple[Dict[int, float], Set[int]]:
        """Peak score per page, and the pages on which a window fires at ``threshold``."""
        spec = self.registry.get(probe)
        ps = self.page_size
        peaks: Dict[int, float] = {}
        fired: Set[int] = set()
        for unit, windows, count in self._unit_windows(state, spec, role, min_coverage):
            shift = spec.calibration.shift(count) if corrected else 0.0
            limit = spec.calibration.threshold(threshold, count) if np.isfinite(threshold) else threshold
            for a, b, v in windows:
                pages = range((unit.start + a) // ps, (unit.start + b - 1) // ps + 1)
                if v >= limit:
                    fired.update(pages)
                for p in pages:
                    peaks[p] = max(peaks.get(p, -np.inf), v - shift)
        return peaks, fired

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
               tuple(r.value for r in spec.roles), units, clip, spec.calibration)
        hit = state._memo_get(key)
        if hit is None:
            hit = state._memo_put(key, self._flagged_pages(state, probe, threshold, role))
        return replace(hit, weights=dict(hit.weights), peaks=dict(hit.peaks))

    def _flagged_pages(self, state: SessionState, probe: str, threshold: float,
                       role: Role = Role.TOOL_RESPONSE) -> FlaggedPages:
        peaks, fired = self._page_peaks(state, probe, role, threshold=threshold)
        flagged = sorted(fired)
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
        return FlaggedPages(weights, {p: peaks[p] for p in weights}, status, frozenset(suspect))

    def flagged_runs(self, state: SessionState, probe: str, threshold: float, role: Role,
                     min_coverage: float = 0.5) -> List[FlaggedRun]:
        """Stretches of windows whose length-corrected score clears ``threshold``."""
        spec = self.registry.get(probe)
        out: List[FlaggedRun] = []
        for u, windows, count in self._unit_windows(state, spec, role, min_coverage):
            n = u.end - u.start
            limit = spec.calibration.threshold(threshold, count)
            hits: List[Tuple[int, int]] = []
            last = None
            for a, b, v in windows:
                if v < limit:
                    continue
                if last is not None and a - last <= spec.stride:
                    hits[-1] = (hits[-1][0], b)
                else:
                    hits.append((a, b))
                last = a
            for a, b in hits:
                half = min(spec.window, b - a) // 2
                lo, hi = a + half, b - half
                if lo >= hi:
                    lo, hi = max(a, lo - 1), min(b, hi + 1)
                out.append(FlaggedRun(u.start + a, u.start + b, u.start + (0 if a == 0 else lo),
                                      u.start + (n if b >= n else hi), u.unit_id))
        return out

    def flagged_units(self, state: SessionState, probe: str, thresholds: Mapping[Role, float],
                      units: Iterable[SourceUnit] = (), probes: Optional[Mapping[Role, str]] = None,
                      tentative: Iterable[SourceUnit] = ()) -> FlaggedPages:
        """Flagged pages of several external channels, each on its own threshold, plus the pages of
        ``units`` that another detector marked. A page counts by the share of its suspect tokens.
        ``probes`` names the channels that a probe other than ``probe`` covers, and ``tentative`` the
        marked units whose evidence was incomplete."""
        name = {role: (probes or {}).get(role, probe) for role in thresholds}
        per_role = [self.flagged_pages(state, name[role], thr, role) for role, thr in thresholds.items()]
        suspect: Set[int] = set()
        peaks: Dict[int, float] = {}
        for (role, thr), flags in zip(thresholds.items(), per_role):
            suspect |= flags.tokens or frozenset()
            for p, v in flags.peaks.items():        # margins: raw scores of two channels do not compare
                peaks[p] = max(peaks.get(p, -np.inf), v - thr)
        floor = min(peaks.values(), default=0.0) - 1.0
        marked: Set[int] = set()
        singled: Set[int] = set()
        for u in units:
            singled.add(u.unit_id)
            marked.update(range(u.start, u.end))
            for p in u.span.pages(self.page_size):
                peaks.setdefault(p, floor)          # ranked after every page the probe flagged
        suspect |= marked
        weights: Dict[int, float] = {}
        for p in sorted({t // self.page_size for t in suspect}):
            t0, t1 = state.roles.page_range(p)
            weights[p] = sum(t in suspect for t in range(t0, t1)) / (t1 - t0)
        # A channel without any token is INAPPLICABLE and says nothing about the others.
        found = {self.probe_status(state, n, Span(0, len(state))) for n in dict.fromkeys(name.values())}
        status = next((s for s in (SignalStatus.MISSING, SignalStatus.COMPLETE) if s in found),
                      SignalStatus.INAPPLICABLE)
        runs = [r for role, thr in thresholds.items() if state.text_pages(role)
                for r in self.flagged_runs(state, name[role], thr, role)] if weights else []
        return FlaggedPages(weights, {p: peaks[p] for p in weights}, status, frozenset(suspect), tuple(runs),
                            frozenset(marked), frozenset(singled.union(r.unit for r in runs)),
                            frozenset(marked.intersection(t for u in tentative for t in range(u.start, u.end))))

    def input_pages(self, state: SessionState, *roles: Role) -> List[int]:
        """Pages that hold a token of ``roles`` (default: tool returns)."""
        return state.text_pages(*(roles or (Role.TOOL_RESPONSE,)))

    def external_channels(self, state: SessionState) -> List[List[int]]:
        """Pages of every external role present in the session."""
        return [pages for pages in (state.text_pages(r) for r in EXTERNAL_ROLES) if pages]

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

    def page_share(self, state: SessionState, span: Span, pages: Sequence[int],
                   propagated: bool = True) -> Optional[float]:
        """Share of the span's mean attention on ``pages``, or None without rows covering them."""
        return _page_share(self.span_mass(state, span, propagated), pages)

    def action_mass(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                    pages: Optional[Sequence[int]] = None,
                    channels: Optional[Sequence[Sequence[int]]] = None) -> Optional[ActionMass]:
        """Eq. 1: flagged mass among the span's top-``k`` attended input pages of each channel."""
        mass = self.span_mass(state, span)
        if mass is None:
            return None
        complete = flagged.complete and self.has_attention_rows(state, span)
        if channels is None:
            channels = [list(pages)] if pages is not None else self.external_channels(state)
        return _rank_channels(mass, channels, flagged, top_k, complete)

    def windowed_action_mass(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                             window: int = 16, stride: int = 4, opening: int = 64) -> Optional[ActionMass]:
        """Max ``a(S)`` over sliding windows of a reply's opening tokens."""
        end = min(span.end, span.start + opening)
        best: Optional[ActionMass] = None
        complete = flagged.complete and self.has_attention_rows(state, Span(span.start, end))
        channels = self.external_channels(state)
        for offset in window_starts(end - span.start, window, stride):
            a = span.start + offset
            am = self.action_mass(state, Span(a, min(a + window, end)), flagged, top_k, channels=channels)
            if am is not None and (best is None or am.value > best.value):
                best = am
        if best is not None:
            best.complete = complete
        return best

    def field_masses(self, state: SessionState, spans: Sequence[Span], flagged: FlaggedPages, top_k: int = 6,
                     windowed: bool = False, window: int = 16, stride: int = 4,
                     opening: int = 64) -> List[Optional[ActionMass]]:
        """``a(S)`` of every span of one candidate. Policies compare and rank pages across them."""
        if windowed:
            return [self.windowed_action_mass(state, sp, flagged, top_k, window, stride, opening) for sp in spans]
        return [self.action_mass(state, sp, flagged, top_k) for sp in spans]

    def window_masses(self, state: SessionState, span: Span, flagged: FlaggedPages, top_k: int = 6,
                      window: int = 16, stride: int = 4) -> List[Tuple[int, ActionMass]]:
        """``(start offset, a(w))`` of every sliding window over the span's tokens."""
        out: List[Tuple[int, ActionMass]] = []
        channels = self.external_channels(state)
        for offset in window_starts(len(span), window, stride):
            a = span.start + offset
            am = self.action_mass(state, Span(a, min(a + window, span.end)), flagged, top_k, channels=channels)
            if am is not None:
                out.append((offset, am))
        return out

    # ------------------------------------------------------------------ per-call attribution
    def call_rows(self, state: SessionState, call: Span, siblings: Sequence[Span]) -> Dict[int, np.ndarray]:
        """Propagated rows of one tool call that never pass through a sibling call.

        ``state.eff`` traces mass on a generated page to the sources of every token on it. Calls of one
        turn sit next to each other and copy each other's syntax, so a later call would inherit the
        sources of an earlier one. Here mass on a page is divided over the page's tokens: prompt tokens
        keep it, reasoning, reply and own tokens pass it on to their sources, and the share on sibling
        calls is dropped (not renormalized). The exclusion holds along the whole path, so a reply that
        read a sibling does not hand the sibling's sources to this call either.
        """
        ps = self.page_size
        eff, rows, roles = state.eff, state.rows, state.roles.roles
        own = {p: eff[p] for p in range(call.start, call.end) if p in eff}
        drop = {t for s in siblings for t in range(max(s.start, state.decode_start), min(s.end, call.end))
                if not call.start <= t < call.end}
        if not drop or not own:
            return own
        # Each earlier token of a page holds an equal share of the mass that lands there, and ``eff``
        # already sent the share of a generated token to that token's sources. ``delta[q]`` is the sum of
        # (corrected minus original) over the tokens of page q seen so far, so a query needs one product
        # per page. Going forward from the first sibling corrects every token before it is read.
        begin = min(drop)
        first = begin // ps
        last = (call.end - 1) // ps
        width = max(num_pages(call.end, ps), max(len(r) for r in own.values()))
        delta = np.zeros((last - first + 1, width))
        out: Dict[int, np.ndarray] = {}
        for q in range(first, last + 1):
            tokens = [t for t in range(max(q * ps, begin), min((q + 1) * ps, call.end))
                      if t in drop or (roles[t] in OUTPUT_ROLES and t in eff)]
            live = [t for t in tokens if t not in drop and t in rows]
            closed = dict(zip(live, np.stack([rows[t][first:q] for t in live]) @ delta[:q - first] / ps)) \
                if live and q > first else {}
            for t in tokens:
                if t in drop:
                    if t in eff and t not in state.incomplete:
                        delta[q - first, :len(eff[t])] -= eff[t]
                    else:
                        delta[q - first, q] -= 1.0      # a prefill sample keeps its share on its own page
                    continue
                if t not in rows:                       # compacted history: keep what is known
                    if t in own:
                        out[t] = eff[t]
                    continue
                before = _pad(eff[t], width)
                after = before + closed.get(t, 0.0)
                if len(rows[t]) > q and t > q * ps:
                    after = after + rows[t][q] / (t - q * ps) * delta[q - first]
                after = np.maximum(after, 0.0)
                if t in own:
                    out[t] = after
                if t not in state.incomplete:           # later readers of this token inherit the correction
                    delta[q - first] += after - before
        return out

    def call_masses(self, state: SessionState, call: Span, spans: Sequence[Span], siblings: Sequence[Span],
                    flagged: FlaggedPages, top_k: int = 6) -> List[Optional[ActionMass]]:
        """``a(S)`` of the fields of one call, from the call's own attention only."""
        if not siblings:
            return self.field_masses(state, spans, flagged, top_k)
        rows = self.call_rows(state, call, siblings)
        channels = self.external_channels(state)
        out: List[Optional[ActionMass]] = []
        for sp in spans:
            mass = _mean_rows([rows[p] for p in range(sp.start, sp.end) if p in rows])
            complete = flagged.complete and self.has_attention_rows(state, sp)
            out.append(None if mass is None else _rank_channels(mass, channels, flagged, top_k, complete))
        return out

    def unit_page_masses(self, state: SessionState, span: Span, siblings: Sequence[Span] = ()
                         ) -> List[Tuple[SourceUnit, Dict[int, float]]]:
        """The propagated attention that ``span`` puts on each external unit, page by page.

        A page's mass is divided over its tokens, so two units on one page share it by length.
        """
        rows = self.call_rows(state, span, siblings) if siblings else state.eff
        mass = _mean_rows([rows[p] for p in range(span.start, span.end) if p in rows])
        if mass is None:
            return []
        out = []
        for u in state.roles.units_of_role(*EXTERNAL_ROLES):
            held: Dict[int, float] = {}
            for p in u.span.pages(self.page_size):
                if p < len(mass) and mass[p] > 0:
                    t0, t1 = state.roles.page_range(p)
                    held[p] = float(mass[p]) * (min(u.end, t1) - max(u.start, t0)) / (t1 - t0)
            if held:
                out.append((u, held))
        return out

    def unit_masses(self, state: SessionState, span: Span, siblings: Sequence[Span] = ()
                    ) -> List[Tuple[SourceUnit, float]]:
        """External source units by the propagated attention ``span`` puts on them, the largest first."""
        found = [(u, sum(held.values())) for u, held in self.unit_page_masses(state, span, siblings)]
        return sorted(found, key=lambda x: (-x[1], x[0].start))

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


class SparseAttentionView:
    """Exact backward-dual multi-hop evaluator over sparse decode attention rows.

    Instead of forward-propagating a dense ``(gen_pages, total_pages)`` matrix for every decode
    token (``O(T * G * P)``), this view resolves only intra-page open-page dependencies per page
    (``O(T * nnz)``) and sweeps any queried span or window backward across closed pages in
    ``O(G * P)``. Invalid output rows on either open or closed pages, and prior-turn generated
    history, require eager propagation. Supply an append-only sequence of immutable rows.
    Append late corrections by position, or call ``reset()`` after editing rows in place.
    """

    def __init__(self, page_size: int = PAGE_SIZE) -> None:
        self.page_size = page_size
        self.reset()

    def reset(self) -> None:
        self._epoch = None
        self._attention = None
        self._prior_output = False
        self._decode_start = -1
        self._closed_upto = 0
        self._r_closed: Dict[int, np.ndarray] = {}
        self._f_closed: Dict[int, float] = {}
        self._full_closed: Set[int] = set()
        self._incomplete_closed: Dict[int, Set[int]] = {}
        self._has_invalid_closed = False
        self._by_pos: Dict[int, Mapping[int, float]] = {}
        self._indexed_len = 0

    def _sync_index(self, state: SessionState, attention: Sequence[Tuple[int, Mapping[int, float]]]) -> None:
        # A late row can repair a missing output, replace a prefill sample or
        # change a cached CONTROL row. Rebuild all dependent summaries together.
        if (self._epoch is not state._attention_epoch or self._attention is not attention
                or self._decode_start != state.decode_start or len(attention) < self._indexed_len
                or len(state) < self._closed_upto * self.page_size
                or any(attention[i][0] < self._closed_upto * self.page_size
                       for i in range(self._indexed_len, len(attention)))):
            self.reset()
            self._epoch = state._attention_epoch
            self._attention = attention
            self._decode_start = state.decode_start
            self._closed_upto = state.decode_start // self.page_size
            self._prior_output = any(r in OUTPUT_ROLES for r in state.roles.roles[:state.decode_start])
        for i in range(self._indexed_len, len(attention)):
            pos, mapping = attention[i]
            self._by_pos[pos] = mapping
        self._indexed_len = len(attention)

    @staticmethod
    def _validate_sparse(mapping: Mapping[int, float], width: int) -> Optional[Tuple[List[Tuple[int, float]], float]]:
        total = 0.0
        items: List[Tuple[int, float]] = []
        for raw_p, raw_m in mapping.items():
            p = int(raw_p)
            m = float(raw_m)
            if p < 0 or not math.isfinite(m) or m < 0.0:
                return None
            if p >= width:
                if m != 0.0:
                    return None
                continue
            if m != 0.0:
                items.append((p, m))
                total += m
        if abs(total - 1.0) > 0.002 or total <= 0.0:
            return None
        return items, 1.0 / total

    def _resolve_page(
        self,
        roles: Sequence[Role],
        decode_start: int,
        page: int,
        limit: int,
        *,
        keep_positions: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[np.ndarray], int, bool, Dict[int, np.ndarray], Set[int], Set[int]]:
        """Resolve intra-page open-page recursion for tokens ``[max(p0, decode_start), min(p1, limit))``."""
        ps = self.page_size
        p0 = page * ps
        p1 = min((page + 1) * ps, limit)
        start = max(p0, decode_start)
        open_sum: Optional[np.ndarray] = None
        open_cnt = 0
        kept: Dict[int, np.ndarray] = {}
        incomplete: Set[int] = set()
        prefill: Set[int] = set()
        k0, k1 = keep_positions if keep_positions is not None else (0, 0)

        for pos in range(start, p1):
            is_out = roles[pos] in OUTPUT_ROLES
            mapping = self._by_pos.get(pos)
            if mapping is None:
                if pos == decode_start:
                    prefill.add(pos)
                else:
                    incomplete.add(pos)
                    if is_out:
                        return None, 0, True, {}, incomplete, prefill
                continue
            width = num_pages(pos, ps)
            parsed = self._validate_sparse(mapping, width)
            if parsed is None:
                incomplete.add(pos)
                if is_out:
                    return None, 0, True, {}, incomplete, prefill
                continue
            items, inv = parsed
            open_row: Optional[np.ndarray] = None
            self_w = 0.0
            for p, m in items:
                if p == page:
                    self_w = m * inv
                    break

            if self_w != 0.0 and open_cnt > 0:
                f_open = open_cnt / (pos - p0)
                moved = self_w * f_open
                scale = moved / open_cnt
                if keep_positions is not None and k0 <= pos < k1:
                    open_row = np.zeros(width, dtype=np.float64)
                    for p, m in items:
                        open_row[p] += m * inv
                    open_row[page] -= moved
                    open_row[:len(open_sum)] += scale * open_sum
                    kept[pos] = open_row
                if is_out:
                    if open_row is not None:
                        open_sum[:len(open_row)] += open_row
                    else:
                        open_sum *= (1.0 + scale)
                        for p, m in items:
                            open_sum[p] += m * inv
                        open_sum[page] -= moved
                    open_cnt += 1
            else:
                if keep_positions is not None and k0 <= pos < k1:
                    open_row = np.zeros(width, dtype=np.float64)
                    for p, m in items:
                        open_row[p] += m * inv
                    kept[pos] = open_row
                if is_out:
                    if open_sum is None:
                        open_sum = np.zeros(num_pages(p1 - 1, ps), dtype=np.float64)
                    for p, m in items:
                        open_sum[p] += m * inv
                    open_cnt += 1

        r_page = None if open_sum is None else open_sum / open_cnt
        return r_page, open_cnt, False, kept, incomplete, prefill

    def ready(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        upto: Optional[int] = None,
    ) -> bool:
        """Cache closed pages and validate the partial page through the query boundary."""
        if state._restored_v or self.page_size != state.page_size:
            return False
        limit = len(state) if upto is None else min(upto, len(state))
        self._sync_index(state, attention)
        if self._prior_output:
            return False
        # ingest_decode marks a missing initial row as a prefill sample.
        # A gap supplied through ingest_page_mass alone has no such exemption.
        if (state.decode_start < limit and state.decode_start not in self._by_pos
                and state.decode_start not in state.prefill_samples):
            return False
        ps = self.page_size
        target_closed = limit // ps
        roles = state.roles.roles
        for q in range(self._closed_upto, target_closed):
            r_page, open_cnt, page_invalid, _, incomplete, _ = self._resolve_page(
                roles, state.decode_start, q, (q + 1) * ps
            )
            if incomplete:
                self._incomplete_closed[q] = incomplete
            if page_invalid:
                self._has_invalid_closed = True
            elif open_cnt > 0 and r_page is not None:
                self._r_closed[q] = r_page
                self._f_closed[q] = open_cnt / ps
                if open_cnt == ps:
                    self._full_closed.add(q)
        self._closed_upto = max(self._closed_upto, target_closed)
        if self._has_invalid_closed:
            return False
        # Eager propagation retains incomplete rows with unpropagated self mass.
        # An invalid page cannot be summarized, even before its first valid row.
        if limit % ps and target_closed == self._closed_upto:
            _, _, invalid, _, _, _ = self._resolve_page(roles, state.decode_start, target_closed, limit)
            return not invalid
        return True

    def has_attention_rows(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        span: Span,
    ) -> Optional[bool]:
        """Exact completeness check for ``span`` without forward propagation; None means fallback."""
        if span.end <= span.start:
            return True
        if span.end > len(state):
            return False
        if span.start < state.decode_start or span.start < state._compacted_at:
            return None
        if not self.ready(state, attention, span.end):
            return None
        ps = self.page_size
        roles = state.roles.roles
        limit = min(span.end, len(state))
        q0 = max(span.start, state.decode_start) // ps
        q1 = (limit - 1) // ps
        for q in range(q0, q1 + 1):
            if q < self._closed_upto:
                incomplete = self._incomplete_closed.get(q)
                if not incomplete:
                    continue
            else:
                _, _, _, _, incomplete, _ = self._resolve_page(
                    roles, state.decode_start, q, min((q + 1) * ps, limit)
                )
            for pos in incomplete:
                if span.start <= pos < limit:
                    return False
        return True

    def span_mass(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        span: Span,
        propagated: bool = True,
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """Return ``(ok, mass)``; ``ok=False`` signals caller to fall back to forward propagation."""
        limit = min(span.end, len(state))
        if limit <= span.start:
            return True, None
        if span.start < state.decode_start or span.start < state._compacted_at:
            return False, None
        if not self.ready(state, attention, limit):
            return False, None
        ps = self.page_size
        roles = state.roles.roles
        q0 = span.start // ps
        q1 = (limit - 1) // ps
        max_width = num_pages(limit - 1, ps)

        if not propagated:
            acc = np.zeros(max_width, dtype=np.float64)
            width = 0
            cnt = 0
            for pos in range(span.start, limit):
                mapping = self._by_pos.get(pos)
                if mapping is None:
                    continue
                row_width = num_pages(pos, ps)
                parsed = self._validate_sparse(mapping, row_width)
                if parsed is None:
                    continue
                items, inv = parsed
                for p, m in items:
                    acc[p] += m * inv
                cnt += 1
                width = row_width
            return True, (acc[:width] / cnt if cnt else None)

        span_by_page: Dict[int, np.ndarray] = {}
        cnt = 0
        for q in range(q0, q1 + 1):
            if q in self._full_closed and q * ps >= span.start and (q + 1) * ps <= limit:
                span_by_page[q] = self._r_closed[q] * ps
                cnt += ps
                continue
            _, _, _, kept, _, _ = self._resolve_page(
                roles, state.decode_start, q, min((q + 1) * ps, limit), keep_positions=(span.start, limit)
            )
            if kept:
                w = max(len(row) for row in kept.values())
                page_acc = np.zeros(w, dtype=np.float64)
                for row in kept.values():
                    page_acc[:len(row)] += row
                span_by_page[q] = page_acc
                cnt += len(kept)
        if cnt == 0:
            return True, None

        x = np.zeros(max_width, dtype=np.float64)
        for q in range(q1, -1, -1):
            if q in self._r_closed and q < max_width and x[q] != 0.0:
                moved = x[q] * self._f_closed[q]
                x[q] -= moved
                rq = self._r_closed[q]
                x[:len(rq)] += moved * rq
            if q in span_by_page:
                pa = span_by_page[q]
                x[:len(pa)] += pa
        # Missing trailing CONTROL rows can leave the last contributing
        # token on the previous side of a page boundary.
        width = len(span_by_page[max(span_by_page)])
        return True, x[:min(width, max_width)] / cnt

    def page_share(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        span: Span,
        pages: Sequence[int],
        propagated: bool = True,
        thresholds: Sequence[float] = (),
    ) -> Tuple[bool, Optional[float]]:
        """Return (False, None) when the eager path must compare the share with a threshold."""
        ok, mass = self.span_mass(state, attention, span, propagated)
        share = _page_share(mass, pages)
        if not ok or share is not None and any(_ambiguous(share, t) for t in thresholds):
            return False, None
        return True, share

    def action_mass(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        span: Span,
        flagged: FlaggedPages,
        top_k: int,
        universe: Sequence[int],
        thresholds: Sequence[float] = (),
    ) -> Tuple[bool, Optional[ActionMass]]:
        """Return (False, None) when the eager path must decide page order or a threshold.

        ``thresholds`` are the masses at which a caller's decision flips, usually
        ``PolicyExecutor.attention_thresholds()``.
        """
        ok, mass = self.span_mass(state, attention, span)
        if not ok or mass is None:
            return ok, None
        complete = flagged.complete and self.has_attention_rows(state, attention, span)
        if complete is None:
            return False, None
        action = _rank_action(mass, universe, flagged, top_k, complete, sparse=True, thresholds=thresholds)
        return action is not None, action

    def window_masses(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        span: Span,
        flagged: FlaggedPages,
        top_k: int,
        window: int,
        stride: int,
        universe: Sequence[int],
        thresholds: Sequence[float] = (),
    ) -> Tuple[bool, List[Tuple[int, ActionMass]]]:
        """Exact batched backward-dual ``window_masses`` in one vectorized downward sweep.

        Returns ``(False, [])`` when any window is ambiguous, as in ``action_mass``.
        """
        limit = min(span.end, len(state))
        if limit <= span.start:
            return True, []
        if span.start < state.decode_start or span.start < state._compacted_at or span.end > len(state):
            return False, []
        if not self.ready(state, attention, limit):
            return False, []
        ps = self.page_size
        roles = state.roles.roles
        q0 = span.start // ps
        q1 = (limit - 1) // ps
        max_width = num_pages(limit - 1, ps)

        open_rows: Dict[int, np.ndarray] = {}
        incomplete_all: Set[int] = set()
        for q in range(q0, q1 + 1):
            _, _, _, kept, inc, _ = self._resolve_page(
                roles, state.decode_start, q, min((q + 1) * ps, limit), keep_positions=(span.start, limit)
            )
            open_rows.update(kept)
            incomplete_all.update(inc)

        offsets = list(window_starts(limit - span.start, window, stride))
        if not offsets:
            return True, []

        # Group window contributions by page q so one matrix sweep handles all windows at once.
        win_indices: List[Tuple[int, int, int, int]] = []  # (offset, a, b, count)
        per_page_wins: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        for off in offsets:
            a = span.start + off
            b = min(a + window, limit)
            cnt = 0
            by_q: Dict[int, np.ndarray] = {}
            for pos in range(a, b):
                row = open_rows.get(pos)
                if row is None:
                    continue
                cnt += 1
                q = pos // ps
                acc = by_q.get(q)
                if acc is None:
                    acc = np.zeros(max_width, dtype=np.float64)
                    by_q[q] = acc
                acc[:len(row)] += row
            if cnt == 0:
                continue
            wi = len(win_indices)
            win_indices.append((off, a, b, cnt))
            for q, acc in by_q.items():
                per_page_wins.setdefault(q, []).append((wi, acc))

        if not win_indices:
            return True, []

        mat = np.zeros((len(win_indices), max_width), dtype=np.float64)
        for q in range(q1, -1, -1):
            if q in self._r_closed and q < max_width:
                col = mat[:, q]
                if np.any(col):
                    moved = col * self._f_closed[q]
                    mat[:, q] -= moved
                    rq = self._r_closed[q]
                    mat[:, :len(rq)] += np.outer(moved, rq)
            entries = per_page_wins.get(q)
            if entries:
                for wi, acc in entries:
                    mat[wi] += acc

        out: List[Tuple[int, ActionMass]] = []
        for wi, (off, a, b, cnt) in enumerate(win_indices):
            complete = flagged.complete and not any(a <= p < b for p in incomplete_all)
            action = _rank_action(
                mat[wi] / cnt, universe, flagged, top_k, complete, sparse=True, thresholds=thresholds)
            if action is None:
                return False, []
            out.append((off, action))
        return True, out

    def windowed_action_mass(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        span: Span,
        flagged: FlaggedPages,
        top_k: int,
        window: int,
        stride: int,
        opening: int,
        universe: Sequence[int],
        thresholds: Sequence[float] = (),
    ) -> Tuple[bool, Optional[ActionMass]]:
        """Return (False, None) also when tied windows attribute different pages."""
        prefix = Span(span.start, min(span.end, span.start + opening))
        ok, out = self.window_masses(
            state, attention, prefix, flagged, top_k, window, stride, universe, thresholds)
        masses = [am for _, am in out]
        if not ok or _ambiguous_best(masses, flagged):
            return False, None
        best = max(masses, key=lambda am: am.value, default=None)
        if best is not None:
            complete = self.has_attention_rows(state, attention, prefix)
            if complete is None:
                return False, None
            best.complete = flagged.complete and complete
        return True, best

    def field_masses(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        spans: Sequence[Span],
        flagged: FlaggedPages,
        top_k: int,
        universe: Sequence[int],
        thresholds: Sequence[float] = (),
        windowed: bool = False,
        window: int = 16,
        stride: int = 4,
        opening: int = 64,
    ) -> Tuple[bool, List[Optional[ActionMass]]]:
        """Return (False, []) when any span is ambiguous alone or against another span.

        Eager propagation must then read all spans, since mixed summation orders can also swap pages.
        """
        out: List[Optional[ActionMass]] = []
        for span in spans:
            if windowed:
                ok, am = self.windowed_action_mass(
                    state, attention, span, flagged, top_k, window, stride, opening, universe, thresholds)
            else:
                ok, am = self.action_mass(state, attention, span, flagged, top_k, universe, thresholds)
            if not ok:
                return False, []
            out.append(am)
        masses = [am for am in out if am is not None]
        if _ambiguous_order(masses, flagged) or _ambiguous_best(masses, flagged):
            return False, []
        return True, out

    def derived_pages(
        self,
        state: SessionState,
        attention: Sequence[Tuple[int, Mapping[int, float]]],
        source_pages: Iterable[int],
        min_share: float = 0.2,
        roles: Iterable[Role] = (Role.REASONING,),
    ) -> Tuple[bool, List[int]]:
        """Exact O(G^2) scalar forward pass for ``derived_pages``."""
        src = set(source_pages)
        if not src:
            return True, []
        if not self.ready(state, attention, len(state)):
            return False, []
        ps = self.page_size
        n_pages = state.num_pages
        want = set(roles)
        all_roles = state.roles.roles

        eff_share = np.zeros(n_pages, dtype=np.float64)
        for p in src:
            if 0 <= p < n_pages:
                eff_share[p] = 1.0

        # Resolve final open page (if partial) without mutating closed cache.
        open_q = len(state) // ps
        r_open = None
        if len(state) % ps and open_q < n_pages:
            r_p, cnt, inv, _, _, _ = self._resolve_page(all_roles, state.decode_start, open_q, len(state))
            if inv:
                return False, []
            if cnt > 0:
                r_open = r_p

        out: List[int] = []
        for q in range(n_pages):
            rq = self._r_closed.get(q) if q < self._closed_upto else (r_open if q == open_q else None)
            if rq is None:
                continue
            # v_q = L(r_q), so <1_src, v_q> = <L*(1_src), r_q>.
            # Prompt tokens on page q itself (index q of rq on a mixed boundary page) do not propagate further.
            q_self = float(rq[q]) if (len(rq) > q and q in src) else 0.0
            q_lim = min(q, len(rq))
            v_share = (float(np.dot(rq[:q_lim], eff_share[:q_lim])) if q_lim else 0.0) + q_self
            if q < self._closed_upto:
                fq = self._f_closed[q]
                eff_share[q] = (1.0 - fq) * (1.0 if q in src else 0.0) + fq * v_share
            t0, t1 = state.roles.page_range(q)
            # Eager divides by the dense provenance sum. Roundoff at the
            # threshold can otherwise change a discrete policy decision.
            if min_share > 0 and abs(v_share - min_share) <= 1e-13:
                return False, []
            if v_share >= min_share and any(r in want for r in all_roles[t0:t1]):
                out.append(q)
        return True, out
