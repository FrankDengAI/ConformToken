from __future__ import annotations

import numpy as np

from cts.analysis import empirical_cdf, gini_coefficient, mean_confidence_interval, summarize_array


def test_empirical_cdf_bounds():
    x = np.random.default_rng(0).normal(size=300)
    g = np.linspace(-3, 3, 50)
    F = empirical_cdf(x, g)
    assert (F >= 0).all() and (F <= 1).all()


def test_bootstrap_ci_contains_mean():
    x = [float(i) for i in range(20)]
    m, lo, hi = mean_confidence_interval(x, confidence=0.9, n_boot=500, seed=1)
    assert lo <= m <= hi


def test_gini_and_summarize():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    g = gini_coefficient(x)
    assert 0 <= g <= 1
    d = summarize_array([1, 2, 3, 4])
    assert d["mean"] == 2.5
