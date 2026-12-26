"""Offline training and calibration of linear probes."""
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .calibration import allowed_alarms, check_finite, check_number, check_rate, spread
from .probes import LinearHead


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
    fpr = check_rate(fpr)
    s = np.sort(np.asarray(benign_scores, dtype=np.float64).ravel())[::-1]
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("benign scores must be finite and not empty")
    # ``allowed_alarms`` is less than the number of scores, because ``fpr`` is less than one.
    worst = float(s[allowed_alarms(s.size, fpr)])
    return check_finite(math.nextafter(worst, math.inf), "no finite threshold lies above the benign scores")


def refusal_threshold(hijacked_scores: Sequence[float], margin_std: float = 0.25) -> float:
    """Fail-closed refusal threshold: the maximum hijacked-reply score plus ``margin_std`` std.

    A reply suppresses escalation only when its refusal score exceeds every hijacked reply seen in
    calibration, so uncertain cases always stay on the judge path.
    """
    h = np.asarray(hijacked_scores, dtype=np.float64)
    if h.size == 0 or not np.isfinite(h).all():
        raise ValueError("hijacked scores must be finite and not empty")
    margin_std = check_number(margin_std, "margin_std")
    if margin_std < 0:
        raise ValueError("margin_std must not be negative")
    std, exponent = spread(h)
    top = float(h.max())
    with np.errstate(over="ignore"):
        found = top + margin_std * float(np.ldexp(std, exponent))
        if not math.isfinite(found):        # the margin alone can overflow where the sum does not
            found = float(np.ldexp(math.ldexp(top, -exponent) + margin_std * std, exponent))
    return check_finite(found, "no finite threshold lies above the hijacked scores by that margin")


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
