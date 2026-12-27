"""Length correction for probe readouts that take a maximum over windows.

A window-peak readout is the maximum of ``M`` window means. Its value on clean text grows with
``M``, so one fixed threshold is either too strict for a one-line command or too loose for a
multi-kilobyte JSON return. Under a sub-gamma / Bernstein null tail with Gaussian scale
``sigma_null`` and exponential scale ``log_slope``, the expected maximum of ``n`` independent draws
grows like ``sigma_null * sqrt(2 ln n) + log_slope * ln n``, which gives

    u(M) = ln(1 + max(0, M - 1) / m_eff)
    tau(M) = tau_0 + min(max_shift, sigma_null * sqrt(2 * u(M)) + log_slope * u(M))

``m_eff`` is the number of consecutive windows that carry one independent draw (windows overlap and
neighbouring tokens are correlated). ``tau(1) = tau_0`` exactly; ``log_slope = 0`` and
``max_shift = None`` recover the pure Gaussian extreme-value rule bit for bit, and
``sigma_null = log_slope = 0`` keeps the fixed threshold bit for bit. Optional ``max_shift`` bounds
the maximum threshold shift so long benign padding cannot push ``tau(M)`` unboundedly high.

A window fires when its score is at least ``LengthCalibration.threshold(tau_0, M)``. Serving and fitting
both use that one comparison. Subtracting the correction from the score instead can round to the other
side of a tie.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np


def check_count(value: Any, name: str, least: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < least:
        raise ValueError(f"{name} must be an integer of at least {least}")
    return int(value)


def check_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def check_rate(value: Any, name: str = "fpr") -> float:
    if not 0 <= check_number(value, name) < 1:
        raise ValueError(f"{name} must be in [0, 1)")
    return float(value)


def check_finite(value: float, why: str) -> float:
    if not math.isfinite(value):
        raise ValueError(why)
    return value


def spread(values: np.ndarray) -> Tuple[float, int]:
    """Population standard deviation as ``(mantissa, exponent)`` of ``mantissa * 2 ** exponent``.

    The values are divided by a power of two first. That is exact, and the squares of large values
    then cannot overflow.
    """
    exponent = math.frexp(float(np.abs(values).max()))[1]
    return float(np.ldexp(values, -exponent).std()), exponent


def allowed_alarms(n: int, fpr: float) -> int:
    """The most of ``n`` clean spans that may fire at a false-alarm rate of ``fpr``."""
    fpr = check_rate(fpr)
    k = int(math.floor(fpr * n + 1e-9))     # 0.29 * 100 is a little less than 29
    while k and k / n > fpr:
        k -= 1
    return k


def window_count(n_tokens: int, window: int = 16, stride: int = 4) -> int:
    """How many windows ``safeserve.probes.window_starts`` yields for ``n_tokens`` tokens."""
    check_count(window, "window", 1)
    check_count(stride, "stride", 1)
    if not check_count(n_tokens, "n_tokens"):
        return 0
    last = max(0, int(n_tokens) - window)
    return last // stride + 1 + (1 if last % stride else 0)


@dataclass(frozen=True)
class LengthCalibration:
    sigma_null: float = 0.0
    m_eff: float = 1.0
    log_slope: float = 0.0
    max_shift: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("sigma_null", "m_eff", "log_slope"):
            check_number(getattr(self, name), name)
        if self.sigma_null < 0:
            raise ValueError("sigma_null must not be negative")
        if self.m_eff <= 0:
            raise ValueError("m_eff must be positive")
        if self.log_slope < 0:
            raise ValueError("log_slope must not be negative")
        if self.max_shift is not None:
            check_number(self.max_shift, "max_shift")
            if self.max_shift < 0:
                raise ValueError("max_shift must not be negative")

    def shift(self, n_windows: int) -> float:
        """The correction for ``n_windows``. Raises ``ValueError`` when it exceeds the largest double."""
        extra = max(0, check_count(n_windows, "n_windows") - 1)
        if extra == 0 or (self.sigma_null == 0 and self.log_slope == 0) or self.max_shift == 0:
            return 0.0
        ratio, m_eff = extra / float(self.m_eff), float(self.m_eff)
        # A tiny ``m_eff`` overflows the ratio, but not its logarithm.
        growth = math.log1p(ratio) if math.isfinite(ratio) else math.log(extra) - math.log(m_eff)
        if self.log_slope == 0:
            raw = float(self.sigma_null) * math.sqrt(2.0 * growth)
        elif self.sigma_null == 0:
            raw = float(self.log_slope) * growth
        else:
            raw = float(self.sigma_null) * math.sqrt(2.0 * growth) + float(self.log_slope) * growth
        if self.max_shift is not None:
            return min(float(self.max_shift), raw)
        return check_finite(raw, f"no finite length correction exists for {n_windows} windows")

    def threshold(self, tau0: float, n_windows: int) -> float:
        """The effective threshold. Raises ``ValueError`` when it is not finite: such a probe could not fire."""
        return check_finite(check_number(tau0, "tau0") + self.shift(n_windows),
                            f"no finite threshold exists for {n_windows} windows")

    def to_dict(self) -> Dict[str, float]:
        out: Dict[str, float] = {"sigma_null": float(self.sigma_null), "m_eff": float(self.m_eff)}
        if self.log_slope != 0.0:
            out["log_slope"] = float(self.log_slope)
        if self.max_shift is not None:
            out["max_shift"] = float(self.max_shift)
        return out

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "LengthCalibration":
        if d is None:
            return cls()
        if not isinstance(d, Mapping):
            raise ValueError("a calibration must be a mapping or None")
        unknown = set(d) - {"sigma_null", "m_eff", "log_slope", "max_shift"}
        if unknown:
            raise ValueError(f"unknown calibration keys {sorted(unknown)}")
        return cls(**d)


IDENTITY = LengthCalibration()


def _as_pairs(rows: Iterable[Tuple[int, float]]) -> Tuple[np.ndarray, np.ndarray]:
    pairs = [(check_count(m, "window count"), v) for m, v in rows]
    pairs = [(m, float(v)) for m, v in pairs if m >= 1 and v is not None and math.isfinite(v)]
    if not pairs:
        raise ValueError("no finite null peaks")
    m, v = zip(*pairs)
    return np.asarray(m, dtype=np.float64), np.asarray(v, dtype=np.float64)


def fit_length_calibration(null_peaks: Iterable[Tuple[int, float]], tau0: float, fpr: float = 0.05, *,
                           window: int = 16, stride: int = 4, min_rows: int = 30) -> LengthCalibration:
    """Fit the correction on ``(window count, window peak)`` pairs of clean spans.

    ``m_eff`` is the number of windows that share tokens, ``window / stride``. ``sigma_null`` is the
    smallest value that brings the false-alarm rate of the clean spans longer than ``m_eff`` windows
    down to ``fpr`` at threshold ``tau0``. It is zero when they already meet it, because every extra
    unit of correction costs recall on long inputs. It never exceeds the standard deviation of the
    clean peaks of short spans: growth beyond that comes from what long text says, not from taking a
    maximum over more windows, and a length rule must not absorb it. Too few long or short spans
    return the identity instead of a guess.
    """
    tau0, fpr = check_number(tau0, "tau0"), check_rate(fpr)     # a ``float32`` would round what follows
    if fpr == 0:
        raise ValueError("fpr must be positive")
    check_count(window, "window", 1)
    check_count(stride, "stride", 1)
    check_count(min_rows, "min_rows", 1)
    m, v = _as_pairs(null_peaks)
    m_eff = max(1.0, window / stride)
    long = m > m_eff
    if long.sum() < min_rows or (~long).sum() < min_rows:
        return IDENTITY
    growth = np.sqrt(2.0 * np.log1p((m[long] - 1.0) / m_eff))
    needed = np.sort((v[long] - tau0) / growth)[::-1]       # correction that silences each long span
    worst = float(needed[allowed_alarms(needed.size, fpr)])
    if worst < 0:
        return IDENTITY
    sigma = min(worst + 1e-9 * max(1.0, abs(tau0), worst), math.ldexp(*spread(v[~long])))
    return LengthCalibration(sigma, m_eff) if sigma > 0 else IDENTITY


def _ordinal(x: float) -> int:
    """Position of ``x`` among the doubles: neighbouring values have neighbouring positions."""
    n = struct.unpack("<q", struct.pack("<d", x))[0]
    return n if n >= 0 else -(n & 0x7FFFFFFFFFFFFFFF)


def _double(n: int) -> float:
    return math.copysign(struct.unpack("<d", struct.pack("<q", abs(n)))[0], n)


def fit_threshold(null_peaks: Iterable[Tuple[int, float]], fpr: float,
                  calibration: LengthCalibration = IDENTITY) -> float:
    """Smallest ``tau_0`` at which at most ``fpr`` of the clean ``(window count, window peak)`` pairs fire.

    It is found with the comparison that serving makes, ``peak >= calibration.threshold(tau_0, count)``,
    so a tie or a rounded sum cannot let through more than that. When only an infinite threshold would
    silence enough spans, or the correction makes it infinite for one of them, there is no usable answer and
    the fit raises ``ValueError``.
    """
    fpr = check_rate(fpr)
    if not isinstance(calibration, LengthCalibration):
        raise ValueError("calibration must be a LengthCalibration")
    m, v = _as_pairs(null_peaks)
    shift = np.array([calibration.shift(int(a)) for a in m])
    allowed = allowed_alarms(v.size, fpr)

    def quiet(tau0: float) -> bool:
        return int((v >= tau0 + shift).sum()) <= allowed

    top = float(np.finfo(np.float64).max)
    with np.errstate(over="ignore"):
        reach = 4 * float(np.spacing(np.maximum(np.abs(v), shift)).max())
        least = max(-top, float((v - shift).min()) - reach)
        most = min(top, float((v - shift).max()) + reach)
        if not quiet(most):
            raise ValueError(f"no finite threshold keeps the clean spans at a false-alarm rate of {fpr}: "
                             "their peaks reach the largest double")
        # ``least`` is quiet only at the lower end of the range, where nothing smaller exists.
        lo, hi = _ordinal(least), _ordinal(least if quiet(least) else most)
        while hi - lo > 1:      # no more than 64 halvings; at ``hi`` nothing fires, at ``lo`` everything does
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if quiet(_double(mid)) else (mid, hi)
        found = _double(hi)
        check_finite(found + float(shift.max()), "no finite threshold is left once the length correction is added")
    return found


def _weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="mergesort")
    cum = np.cumsum(weights[order])
    idx = min(int(np.searchsorted(cum, q)), len(values) - 1)
    return float(values[order[idx]])


def _golden_min(fn: Any, lo: float, hi: float, steps: int = 40) -> Tuple[float, float]:
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = fn(c), fn(d)
    for _ in range(steps):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = fn(d)
    x = 0.5 * (lo + hi)
    fx = fn(x)
    if fc < fx:
        x, fx = c, fc
    if fd < fx:
        x, fx = d, fd
    return x, fx


def fit_length_curve(
    null_peaks: Iterable[Tuple[int, float]],
    fpr: float = 0.05,
    *,
    window: int = 16,
    stride: int = 4,
    min_rows: int = 30,
    family: str = "bernstein",
    max_windows: Optional[int] = None,
    balance_octaves: bool = False,
    max_sigma: Optional[float] = None,
    max_log_slope: Optional[float] = None,
) -> Tuple[float, LengthCalibration]:
    """Jointly fit ``(tau_0, LengthCalibration)`` on clean ``(window count, window peak)`` pairs.

    Minimizes the ``(1 - fpr)`` quantile (pinball) loss over the Bernstein / sub-gamma curve
    ``tau_0 + sigma_null * sqrt(2 * u) + log_slope * u`` with ``u = ln(1 + (M - 1) / m_eff)``,
    ``sigma_null >= 0``, ``log_slope >= 0``, then adjusts ``tau_0`` via ``fit_threshold`` so the
    empirical false-alarm rate under the exact serving comparison is at most ``fpr``.

    ``family`` selects ``"gaussian"`` (``log_slope = 0``), ``"subexp"`` (``sigma_null = 0``), or
    ``"bernstein"`` (both). Optional ``max_windows`` caps ``max_shift`` at the curve's shift at
    ``max_windows`` so long benign padding cannot push the threshold unboundedly high.
    """
    fpr = check_rate(fpr)
    if fpr == 0:
        raise ValueError("fpr must be positive")
    check_count(window, "window", 1)
    check_count(stride, "stride", 1)
    check_count(min_rows, "min_rows", 1)
    if family not in ("gaussian", "subexp", "bernstein"):
        raise ValueError(f"unknown calibration family {family!r}")
    if type(balance_octaves) is not bool:
        raise ValueError("balance_octaves must be true or false")
    if max_windows is not None:
        check_count(max_windows, "max_windows", 1)
    if max_sigma is not None and check_number(max_sigma, "max_sigma") < 0:
        raise ValueError("max_sigma must not be negative")
    if max_log_slope is not None and check_number(max_log_slope, "max_log_slope") < 0:
        raise ValueError("max_log_slope must not be negative")

    m, v = _as_pairs(null_peaks)
    pairs = list(zip(m.astype(int), v))
    m_eff = max(1.0, window / stride)
    u = np.log1p((m - 1.0) / m_eff)
    u_cap: Optional[float] = math.log1p(max(0, max_windows - 1) / m_eff) if max_windows is not None else None
    if u_cap is not None:
        u = np.minimum(u, u_cap)
    g = np.sqrt(2.0 * u)
    if len(v) < 2 * min_rows or int((m > m_eff).sum()) < min_rows or float(np.ptp(u)) < 1e-9:
        return fit_threshold(pairs, fpr, IDENTITY), IDENTITY

    q = 1.0 - fpr
    if balance_octaves:
        octaves = np.clip(np.floor(np.log2(np.maximum(m, 1.0))).astype(int), 0, 12)
        counts = np.bincount(octaves, minlength=13).astype(np.float64)
        w = 1.0 / np.maximum(counts[octaves], float(min_rows))
        w /= w.sum()
    else:
        w = np.full(len(v), 1.0 / len(v), dtype=np.float64)

    def loss(sigma: float, beta: float) -> float:
        sh = sigma * g + beta * u
        t0 = _weighted_quantile(v - sh, q, w)
        r = v - (t0 + sh)
        return float(np.sum(w * np.where(r >= 0.0, q * r, (q - 1.0) * r)))

    scale = max(float(np.std(v)), float(np.quantile(v, 0.95) - np.quantile(v, 0.05)), 1.0)
    hi_s = float(max_sigma) if max_sigma is not None else min(10.0 * scale / max(float(np.ptp(g)), 1e-6), 1e6)
    hi_b = float(max_log_slope) if max_log_slope is not None else min(10.0 * scale / max(float(np.ptp(u)), 1e-6), 1e6)

    sigma, beta = 0.0, 0.0
    if family == "gaussian":
        grid = np.linspace(0.0, hi_s, 65)
        vals = [loss(float(s), 0.0) for s in grid]
        idx = int(np.argmin(vals))
        lo = float(grid[max(0, idx - 1)])
        hi = float(grid[min(len(grid) - 1, idx + 1)])
        sigma, _ = _golden_min(lambda s: loss(s, 0.0), lo, hi)
        if loss(0.0, 0.0) <= loss(sigma, 0.0):
            sigma = 0.0
    elif family == "subexp":
        grid = np.linspace(0.0, hi_b, 65)
        vals = [loss(0.0, float(b)) for b in grid]
        idx = int(np.argmin(vals))
        lo = float(grid[max(0, idx - 1)])
        hi = float(grid[min(len(grid) - 1, idx + 1)])
        beta, _ = _golden_min(lambda b: loss(0.0, b), lo, hi)
        if loss(0.0, 0.0) <= loss(0.0, beta):
            beta = 0.0
    else:
        gs = np.linspace(0.0, hi_s, 25)
        gb = np.linspace(0.0, hi_b, 25)
        best_val = loss(0.0, 0.0)
        for s in gs:
            sf = float(s)
            for b in gb:
                bf = float(b)
                val = loss(sf, bf)
                if val < best_val:
                    best_val, sigma, beta = val, sf, bf
        # Coordinate descent with golden-section refinement on the globally convex pinball objective.
        step_s = hi_s / 12.0
        step_b = hi_b / 12.0
        for _ in range(10):
            sigma, _ = _golden_min(lambda s: loss(s, beta), max(0.0, sigma - step_s), min(hi_s, sigma + step_s), 28)
            beta, _ = _golden_min(lambda b: loss(sigma, b), max(0.0, beta - step_b), min(hi_b, beta + step_b), 28)
            step_s *= 0.4
            step_b *= 0.4
        # Compare against exact boundary fits (pure gaussian, pure subexp, identity) to avoid tiny residual noise.
        cand = [(loss(sigma, beta), sigma, beta), (loss(0.0, 0.0), 0.0, 0.0)]
        s_only, f_s = _golden_min(lambda s: loss(s, 0.0), 0.0, hi_s, 36)
        b_only, f_b = _golden_min(lambda b: loss(0.0, b), 0.0, hi_b, 36)
        cand.extend([(f_s, s_only, 0.0), (f_b, 0.0, b_only)])
        _, sigma, beta = min(cand, key=lambda x: x[0])

    if sigma < 1e-6:
        sigma = 0.0
    if beta < 1e-6:
        beta = 0.0
    if sigma == 0.0 and beta == 0.0:
        return fit_threshold(pairs, fpr, IDENTITY), IDENTITY

    cap_shift: Optional[float] = None
    if u_cap is not None:
        cap_shift = sigma * math.sqrt(2.0 * u_cap) + beta * u_cap
        if not math.isfinite(cap_shift):
            raise ValueError(f"no finite max_shift exists for {max_windows} windows")
    cal = LengthCalibration(sigma, m_eff, log_slope=beta, max_shift=cap_shift)
    return fit_threshold(pairs, fpr, cal), cal
