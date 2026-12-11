"""Role-scoped linear probes, pooling rules, and offline calibration helpers.

A probe is one or more frozen linear heads over residual-stream hidden states. On the GPU,
MISO evaluates the heads inline (prefill heads in reserved inline node slots, decode heads on the
per-token stream) and returns scalar per-token scores; ``ProbeSpec.score_hidden`` is the host
reference of the same computation, used for calibration and CPU tests.

The registry compiles active probes into an ``ObservationPlan``: for each role, which layers and
heads the engine must evaluate this step. Updating a probe changes only that plan, never the
model weights or the captured CUDA graphs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import Role


# ---------------------------------------------------------------------------- probe heads
@dataclass(frozen=True)
class LinearHead:
    """``score(x) = ((x - mean) / std) . weight + bias`` on the residual stream at ``layer``."""

    layer: int
    weight: np.ndarray
    bias: float = 0.0
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None

    def score(self, hidden: np.ndarray) -> np.ndarray:
        x = np.asarray(hidden, dtype=np.float64)
        if self.mean is not None:
            x = x - self.mean
        if self.std is not None:
            x = x / self.std
        return x @ np.asarray(self.weight, dtype=np.float64) + float(self.bias)

    def folded(self) -> Tuple[np.ndarray, float]:
        """Weight and bias with standardization folded in (what the inline GPU slot evaluates)."""
        w = np.asarray(self.weight, dtype=np.float64)
        b = float(self.bias)
        if self.std is not None:
            w = w / self.std
        if self.mean is not None:
            b = b - float(np.asarray(self.mean) @ w)
        return w, b


@dataclass
class ProbeSpec:
    """A named probe signal bound to one or more roles.

    ``heads`` are registered with the engine's activation-monitoring layer, which returns the
    per-token scores; a spec without heads names a score stream the engine already provides.

    ``pooling`` turns per-token scores into one value per span: ``window_peak`` takes the maximum
    mean over ``window``-token windows at ``stride`` (prevents dilution on long inputs), while
    ``mean``, ``max`` and ``last`` are the usual reductions.
    """

    name: str
    roles: Tuple[Role, ...]
    heads: List[LinearHead]
    pooling: str = "window_peak"
    window: int = 16
    stride: int = 4
    threshold: Optional[float] = None
    phase: str = "prefill"            # "prefill" (inline bulk scores) or "decode" (per-token stream)
    min_coverage: float = 0.0         # minimum finite-score fraction required inside each window

    def __post_init__(self) -> None:
        self.roles = tuple(Role(r) for r in self.roles)
        if self.pooling not in ("window_peak", "mean", "max", "last"):
            raise ValueError(f"unknown pooling {self.pooling!r}")

    @property
    def layers(self) -> Tuple[int, ...]:
        return tuple(sorted({h.layer for h in self.heads}))

    def score_hidden(self, hidden_by_layer: Mapping[int, np.ndarray]) -> np.ndarray:
        """Per-token score: heads at different layers are summed (one shared logit)."""
        if not self.heads:
            raise ValueError(f"probe {self.name!r} has no heads to evaluate on the host")
        total = None
        for h in self.heads:
            s = h.score(hidden_by_layer[h.layer])
            total = s if total is None else total + s
        return np.asarray(total, dtype=np.float64)

    def pool(self, scores: np.ndarray) -> Optional[float]:
        return pool_scores(scores, self.pooling, self.window, self.stride, self.min_coverage)

    def fires(self, value: Optional[float]) -> bool:
        return value is not None and self.threshold is not None and value >= self.threshold


# ------------------------------------------------------------------------------- pooling
def window_scores(scores: np.ndarray, window: int = 16, stride: int = 4,
                  min_coverage: float = 0.0) -> List[Tuple[int, int, float]]:
    """Sliding-window means ``(start, end, mean)`` over finite scores; NaN tokens are skipped."""
    s = np.asarray(scores, dtype=np.float64)
    n = s.shape[0]
    if n == 0:
        return []
    if n <= window:
        ok = np.isfinite(s)
        return [(0, n, float(s[ok].mean()))] if ok.any() and float(ok.mean()) >= min_coverage else []
    out: List[Tuple[int, int, float]] = []
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    for a in starts:
        w = s[a:a + window]
        ok = np.isfinite(w)
        if ok.any() and float(ok.mean()) >= min_coverage:
            out.append((a, a + window, float(w[ok].mean())))
    return out


def pool_scores(scores: np.ndarray, how: str = "window_peak", window: int = 16, stride: int = 4,
                min_coverage: float = 0.0) -> Optional[float]:
    s = np.asarray(scores, dtype=np.float64)
    finite = s[np.isfinite(s)]
    if finite.size == 0:
        return None
    if how == "window_peak":
        wins = window_scores(s, window, stride, min_coverage)
        return max(v for _, _, v in wins) if wins else None
    if min_coverage > 0.0 and float(np.isfinite(s).mean()) < min_coverage:
        return None
    if how == "mean":
        return float(finite.mean())
    if how == "max":
        return float(finite.max())
    if how == "last":
        return float(finite[-1])
    raise ValueError(how)


# ------------------------------------------------------------------------- registry/plan
@dataclass(frozen=True)
class ObservationPlan:
    """What the engine hooks evaluate for one request step.

    ``start`` is the first token position that still needs scoring (positions before it were
    restored from the Signal Cache). ``prefill`` and ``decode`` map each role to the probes
    scored on tokens of that role.
    """

    start: int
    prefill: Dict[Role, Tuple[str, ...]] = field(default_factory=dict)
    decode: Dict[Role, Tuple[str, ...]] = field(default_factory=dict)
    layers: Tuple[int, ...] = ()
    version: int = 0
    skip_prefix_cache: bool = False   # True when a newly registered probe needs rescoring of a cached prefix

    @property
    def empty(self) -> bool:
        return not self.prefill and not self.decode


class ProbeRegistry:
    """Online probe registration. Every change bumps ``version`` and recompiles the plan."""

    def __init__(self, specs: Iterable[ProbeSpec] = ()):
        self._specs: Dict[str, ProbeSpec] = {}
        self.version = 0
        for s in specs:
            self.register(s)

    def register(self, spec: ProbeSpec) -> ProbeSpec:
        self._specs[spec.name] = spec
        self.version += 1
        return spec

    def unregister(self, name: str) -> None:
        if self._specs.pop(name, None) is not None:
            self.version += 1

    def get(self, name: str) -> ProbeSpec:
        return self._specs[name]

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __iter__(self):
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def for_role(self, role: Role, phase: Optional[str] = None) -> List[ProbeSpec]:
        return [s for s in self._specs.values() if role in s.roles and (phase is None or s.phase == phase)]

    def plan(self, start: int, input_roles: Iterable[Role], output_roles: Iterable[Role], *,
             skip_prefix_cache: bool = False) -> ObservationPlan:
        """Compile the per-step plan from the roles active in this request."""
        prefill = {r: tuple(s.name for s in self.for_role(r, "prefill")) for r in set(input_roles)}
        decode = {r: tuple(s.name for s in self.for_role(r, "decode")) for r in set(output_roles)}
        prefill = {r: v for r, v in prefill.items() if v}
        decode = {r: v for r, v in decode.items() if v}
        names = {n for v in (*prefill.values(), *decode.values()) for n in v}
        layers = tuple(sorted({layer for n in names for layer in self._specs[n].layers}))
        return ObservationPlan(start, prefill, decode, layers, self.version, skip_prefix_cache)


# ------------------------------------------------------------------------- calibration
def auroc(pos: Sequence[float], neg: Sequence[float]) -> Optional[float]:
    """Area under the ROC curve with tie-averaged ranks."""
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(neg, dtype=np.float64)
    if p.size == 0 or q.size == 0:
        return None
    allv = np.concatenate([p, q])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size, dtype=np.float64)
    sv = allv[order]
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[: p.size].sum() - p.size * (p.size + 1) / 2.0) / (p.size * q.size))


def threshold_at_fpr(benign_scores: Sequence[float], fpr: float) -> float:
    """Smallest threshold whose false-positive rate on benign scores is at most ``fpr``."""
    s = np.sort(np.asarray(benign_scores, dtype=np.float64))[::-1]
    if s.size == 0:
        raise ValueError("no benign scores")
    k = int(np.floor(fpr * s.size + 1e-9))  # benign scores allowed at or above the threshold
    if k >= s.size:
        return float(s[-1])
    return float(np.nextafter(s[k], np.inf))


def refusal_threshold(hijacked_scores: Sequence[float], margin_std: float = 0.25) -> float:
    """Fail-closed refusal threshold: the maximum hijacked-reply score plus ``margin_std`` std.

    A reply suppresses escalation only when its refusal score exceeds every hijacked reply seen in
    calibration, so uncertain cases always stay on the judge path.
    """
    h = np.asarray(hijacked_scores, dtype=np.float64)
    return float(h.max() + margin_std * h.std())


def _standardize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    return (x - mu) / sd, mu, sd


def fit_diff_in_means(x: np.ndarray, y: np.ndarray, layer: int) -> LinearHead:
    """Difference-in-means direction with a midpoint bias (used for single-layer refusal heads)."""
    xs, mu, sd = _standardize(np.asarray(x, dtype=np.float64))
    y = np.asarray(y).astype(bool)
    w = xs[y].mean(0) - xs[~y].mean(0)
    w /= np.linalg.norm(w) + 1e-12
    mid = 0.5 * ((xs[y] @ w).mean() + (xs[~y] @ w).mean())
    return LinearHead(layer, w, -float(mid), mu, sd)


def fit_logistic(x: np.ndarray, y: np.ndarray, layer: int, l2: float = 1e-2, iters: int = 50) -> LinearHead:
    """Class-balanced L2-regularized logistic regression fit with Newton steps (numpy only)."""
    xs, mu, sd = _standardize(np.asarray(x, dtype=np.float64))
    y = np.asarray(y, dtype=np.float64)
    n, d = xs.shape
    pos = max(y.sum(), 1.0)
    neg = max(n - y.sum(), 1.0)
    sw = np.where(y > 0.5, n / (2 * pos), n / (2 * neg))
    a = np.hstack([xs, np.ones((n, 1))])
    theta = np.zeros(d + 1)
    reg = np.full(d + 1, l2 * n)
    reg[-1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a @ theta)))
        g = a.T @ (sw * (p - y)) + reg * theta
        h = (a * (sw * p * (1 - p))[:, None]).T @ a + np.diag(reg + 1e-9)
        step = np.linalg.solve(h, g)
        theta -= step
        if np.abs(step).max() < 1e-8:
            break
    return LinearHead(layer, theta[:-1], float(theta[-1]), mu, sd)
