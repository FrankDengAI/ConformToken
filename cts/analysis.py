"""Offline statistical helpers for calibration diagnostics (CPU / NumPy friendly)."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np


def empirical_cdf(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Evaluate empirical CDF of ``x`` at points ``grid`` (1D arrays)."""
    x = np.sort(np.asarray(x).ravel())
    out = np.searchsorted(x, grid, side="right") / max(len(x), 1)
    return out.astype(np.float64)


def mean_confidence_interval(
    x: Sequence[float],
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Bootstrap percentile CI for the mean of ``x``."""
    rng = np.random.default_rng(seed)
    xs = np.asarray(list(x), dtype=np.float64)
    if xs.size == 0:
        return float("nan"), float("nan"), float("nan"))
    boots = []
    n = xs.size
    for _ in range(n_boot):
        samp = rng.choice(xs, size=n, replace=True)
        boots.append(float(samp.mean()))
    boots.sort()
    lo = int((1.0 - confidence) / 2 * n_boot)
    hi = int((1.0 + confidence) / 2 * n_boot)
    return float(xs.mean()), float(boots[lo]), float(boots[min(hi, n_boot - 1)])


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Centered rolling mean with edge padding (for plotting smoothed curves)."""
    if window < 1:
        raise ValueError("window must be positive")
    x = np.asarray(x, dtype=np.float64)
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    ker = np.ones(window, dtype=np.float64) / window
    out = np.convolve(xp, ker, mode="valid")
    if out.size > x.size:
        out = out[: x.size]
    elif out.size < x.size:
        out = np.pad(out, (0, x.size - out.size), mode="edge")
    return out


def histogram_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Discrete KL divergence KL(p || q) for normalized histograms."""
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    mask = p > 0
    return float((p[mask] * (np.log(p[mask] + eps) - np.log(q[mask] + eps))).sum())


def gini_coefficient(x: np.ndarray) -> float:
    """Gini coefficient for nonnegative scores (e.g., set sizes)."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n = x.size
    if n == 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((np.sum((2 * idx - n - 1) * x)) / (n * np.sum(x) + 1e-12))


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    ECE for binary correctness vs predicted confidence (1D arrays, same length).

    Bins are uniform in [0,1] on confidence axis.
    """
    if confidences.shape != accuracies.shape:
        raise ValueError("shape mismatch")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confidences >= lo) & (confidences < hi if i < n_bins - 1 else confidences <= hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        acc = float(accuracies[m].mean())
        conf = float(confidences[m].mean())
        ece += (cnt / max(confidences.size, 1)) * abs(acc - conf)
    return float(ece)


def autocorr_1d(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalized autocorrelation for diagnostics on score sequences."""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x - x.mean()
    denom = float(np.dot(x, x) + 1e-12)
    out = []
    for lag in range(max_lag + 1):
        if lag == 0:
            out.append(1.0)
        else:
            out.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.asarray(out, dtype=np.float64)


def summarize_array(x: Iterable[float]) -> dict:
    """Robust scalar summary dict for logging tables."""
    a = np.asarray(list(x), dtype=np.float64)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p05": float(np.percentile(a, 5)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def piecewise_linear_nodes(
    xs: Sequence[float],
    ys: Sequence[float],
    num_samples: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate piecewise-linear curve for exporting to plotting tools."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need at least two nodes")
    xn = np.linspace(min(xs), max(xs), num=num_samples)
    yn = np.interp(xn, np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))
    return xn, yn


def safe_logit(p: np.ndarray) -> np.ndarray:
    """Logit with clipping for numerical stability."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def skewness(x: np.ndarray) -> float:
    """Standardized third moment (population-style)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < 2:
        return float("nan")
    m = x.mean()
    s = x.std()
    if s < 1e-12:
        return 0.0
    z = (x - m) / s
    return float(np.mean(z**3))


def kurtosis_excess(x: np.ndarray) -> float:
    """Excess kurtosis E[(z^4)] - 3 for standardized z."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < 2:
        return float("nan")
    m = x.mean()
    s = x.std()
    if s < 1e-12:
        return 0.0
    z = (x - m) / s
    return float(np.mean(z**4) - 3.0)


def harmonic_mean(xs: Sequence[float]) -> float:
    """Harmonic mean with positive entries."""
    a = np.asarray(list(xs), dtype=np.float64)
    a = a[a > 0]
    if a.size == 0:
        return float("nan")
    return float(a.size / np.sum(1.0 / a))


def softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Stable softmax for offline numpy-only pipelines."""
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def perplexity_from_nll(nll_per_token: np.ndarray) -> float:
    """Mean NLL -> perplexity."""
    return float(math.exp(float(np.mean(nll_per_token))))
