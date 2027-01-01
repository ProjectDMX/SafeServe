"""Role-scoped linear probes, pooling rules, and signal validity.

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
from enum import Enum
import hashlib
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from .calibration import IDENTITY, LengthCalibration, check_number, window_count
from .types import Role


class SignalStatus(str, Enum):
    COMPLETE = "complete"
    MISSING = "missing"
    INAPPLICABLE = "inapplicable"


def coverage_status(target_scores: np.ndarray) -> SignalStatus:
    if not target_scores.size:
        return SignalStatus.INAPPLICABLE
    return SignalStatus.COMPLETE if np.isfinite(target_scores).all() else SignalStatus.MISSING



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
    min_coverage: float = 1.0         # minimum finite-score fraction required inside each window
    calibration: LengthCalibration = IDENTITY   # threshold correction for the number of windows
    role_thresholds: Dict[Role, float] = field(default_factory=dict)    # where a role has its own

    def __post_init__(self) -> None:
        self.roles = tuple(Role(r) for r in self.roles)
        self.role_thresholds = {Role(r): v for r, v in self.role_thresholds.items()}
        if not isinstance(self.calibration, LengthCalibration):
            self.calibration = LengthCalibration.from_dict(self.calibration)
        if self.pooling not in ("window_peak", "mean", "max", "last"):
            raise ValueError(f"unknown pooling {self.pooling!r}")
        self.validate()

    def validate(self) -> None:
        """Reject a geometry that would only fail later, inside a UDF on the serving path."""
        for name in ("window", "stride"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"probe {self.name!r}: {name} must be a positive integer")
        if self.threshold is not None:
            check_number(self.threshold, f"probe {self.name!r}: threshold")
        for role, value in self.role_thresholds.items():
            if role not in self.roles:
                raise ValueError(f"probe {self.name!r} does not read role {role.value!r}")
            check_number(value, f"probe {self.name!r}: threshold of {role.value!r}")
        if self.calibration != IDENTITY and self.pooling != "window_peak":
            raise ValueError(f"probe {self.name!r}: only a window peak has a length correction")

    @property
    def fingerprint(self) -> str:
        """Identity of raw per-token scores. Threshold changes need no rescore."""
        digest = hashlib.sha256(repr((self.phase, self.roles)).encode())
        for head in self.heads:
            digest.update(repr((int(head.layer), float(head.bias))).encode())
            for value in (head.weight, head.mean, head.std):
                if value is None:
                    digest.update(b"None")
                else:
                    arr = np.asarray(value, dtype="<f8")
                    digest.update(repr(arr.shape).encode())
                    digest.update(arr.tobytes())
        return digest.hexdigest()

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

    def base_threshold(self, role: Optional[Role] = None) -> Optional[float]:
        """Threshold of a single window on tokens of ``role``."""
        return self.threshold if role is None else self.role_thresholds.get(Role(role), self.threshold)

    def threshold_at(self, n_tokens: int, role: Optional[Role] = None) -> Optional[float]:
        """Threshold of a span of ``n_tokens`` tokens. Only a window peak grows with the span."""
        base = self.base_threshold(role)
        if base is None or self.pooling != "window_peak":
            return base
        return self.calibration.threshold(base, window_count(n_tokens, self.window, self.stride))

    def fires(self, value: Optional[float], n_tokens: Optional[int] = None, role: Optional[Role] = None) -> bool:
        """The one comparison of serving and fitting. It is made on doubles: next to a ``float32`` value,
        NumPy would round a threshold that lies one double above it down to that value."""
        threshold = self.base_threshold(role) if n_tokens is None else self.threshold_at(n_tokens, role)
        return value is not None and threshold is not None and float(value) >= float(threshold)


# ------------------------------------------------------------------------------- pooling
def window_starts(n: int, window: int, stride: int):
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    if n <= 0:
        return
    last = max(0, n - window)
    yield from range(0, last + 1, stride)
    if last % stride:
        yield last


def window_scores(scores: np.ndarray, window: int = 16, stride: int = 4,
                  min_coverage: float = 1.0) -> List[Tuple[int, int, float]]:
    s = np.asarray(scores, dtype=np.float64)
    out = []
    for a in window_starts(len(s), window, stride):
        w = s[a:a + window]
        ok = np.isfinite(w)
        if ok.any() and ok.mean() >= min_coverage:
            out.append((a, a + len(w), float(w[ok].mean())))
    return out


def pool_scores(scores: np.ndarray, how: str = "window_peak", window: int = 16, stride: int = 4,
                min_coverage: float = 1.0) -> Optional[float]:
    s = np.asarray(scores, dtype=np.float64)
    finite = s[np.isfinite(s)]
    if finite.size == 0 or finite.size < s.size * min_coverage:
        return None
    if how == "window_peak":
        wins = window_scores(s, window, stride, min_coverage)
        return max(v for _, _, v in wins) if wins else None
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
    restored from the Signal Cache, or hold a role that no prefill probe reads). ``prefill`` and
    ``decode`` map each role to the probes scored on tokens of that role.
    """

    start: int
    prefill: Dict[Role, Tuple[str, ...]] = field(default_factory=dict)
    decode: Dict[Role, Tuple[str, ...]] = field(default_factory=dict)
    layers: Tuple[int, ...] = ()
    version: int = 0
    skip_prefix_cache: bool = False   # True when a cached prefix holds a token that still needs a prefill score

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
        spec.validate()  # the spec may have been mutated after construction
        if spec.name in self._specs:
            raise ValueError(f"duplicate probe name {spec.name!r}")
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
