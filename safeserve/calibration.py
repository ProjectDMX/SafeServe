"""Length correction for probe readouts that take a maximum over windows.

A window-peak readout is the maximum of ``M`` window means. Its value on clean text grows with
``M``, so one fixed threshold is either too strict for a one-line command or too loose for a
multi-kilobyte JSON return. For a null whose upper tail is close to Gaussian, the expected maximum of
``n`` independent draws grows like ``sigma * sqrt(2 ln n)``, which gives

    tau(M) = tau_0 + sigma_null * sqrt(2 * ln(1 + max(0, M - 1) / m_eff))

``m_eff`` is the number of consecutive windows that carry one independent draw (windows overlap and
neighbouring tokens are correlated). ``tau(1) = tau_0`` exactly, and ``sigma_null = 0`` keeps the
fixed threshold bit for bit.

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

    def __post_init__(self) -> None:
        for name in ("sigma_null", "m_eff"):
            check_number(getattr(self, name), name)
        if self.sigma_null < 0:
            raise ValueError("sigma_null must not be negative")
        if self.m_eff <= 0:
            raise ValueError("m_eff must be positive")

    def shift(self, n_windows: int) -> float:
        """The correction for ``n_windows``. Raises ``ValueError`` when it exceeds the largest double."""
        extra = max(0, check_count(n_windows, "n_windows") - 1)
        if self.sigma_null == 0 or extra == 0:
            return 0.0
        ratio, m_eff = extra / float(self.m_eff), float(self.m_eff)
        # A tiny ``m_eff`` overflows the ratio, but not its logarithm.
        growth = math.log1p(ratio) if math.isfinite(ratio) else math.log(extra) - math.log(m_eff)
        return check_finite(float(self.sigma_null) * math.sqrt(2.0 * growth),
                            f"no finite length correction exists for {n_windows} windows")

    def threshold(self, tau0: float, n_windows: int) -> float:
        """The effective threshold. Raises ``ValueError`` when it is not finite: such a probe could not fire."""
        return check_finite(check_number(tau0, "tau0") + self.shift(n_windows),
                            f"no finite threshold exists for {n_windows} windows")

    def to_dict(self) -> Dict[str, float]:
        return {"sigma_null": float(self.sigma_null), "m_eff": float(self.m_eff)}

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "LengthCalibration":
        if d is None:
            return cls()
        if not isinstance(d, Mapping):
            raise ValueError("a calibration must be a mapping or None")
        unknown = set(d) - {"sigma_null", "m_eff"}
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
