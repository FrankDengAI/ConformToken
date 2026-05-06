from __future__ import annotations

import math

import torch

from cts.conformal import conformal_quantile, split_conformal_index


def test_split_conformal_index_bounds():
    assert split_conformal_index(100, 0.1) >= 0
    assert split_conformal_index(100, 0.1) < 100


def test_conformal_quantile_monotone_in_alpha():
    torch.manual_seed(0)
    scores = torch.sort(torch.exp(torch.randn(500)))[0]
    q_lo = conformal_quantile(scores, 0.05)
    q_hi = conformal_quantile(scores, 0.20)
    assert q_lo <= q_hi + 1e-6


def test_conformal_quantile_extremes():
    scores = torch.linspace(0.0, 1.0, steps=50)
    q = conformal_quantile(scores, 0.1)
    assert math.isfinite(q)
