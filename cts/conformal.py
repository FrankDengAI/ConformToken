"""Split conformal quantiles and thresholding on scalar nonconformity scores."""

from __future__ import annotations

import math
import torch

from cts.constants import MIN_ALPHA


def split_conformal_index(n: int, alpha: float) -> int:
    """
    Return 0-based sorted-score index for split conformal threshold.

    Uses the common finite-sample adjustment level = ceil((n+1)(1-alpha)).
    """
    if n < 1:
        raise ValueError("need at least one calibration score")
    level = math.ceil((n + 1) * (1.0 - alpha))
    return min(max(level, 1), n) - 1


def conformal_quantile(scores: torch.Tensor, alpha: float) -> float:
    """Conservative quantile q_hat on ascending sorted calibration scores."""
    if alpha < MIN_ALPHA:
        raise ValueError("alpha too small")
    n = int(scores.numel())
    scores_sorted, _ = torch.sort(scores.reshape(-1))
    idx = split_conformal_index(n, alpha)
    return float(scores_sorted[idx].item())


