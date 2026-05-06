from __future__ import annotations

import pytest

from cts.config import CTSConfig, RunArguments


def test_cts_config_valid():
    c = CTSConfig(alpha=0.1, top_k_budget=64)
    assert c.alpha == 0.1


def test_cts_config_alpha_oob():
    with pytest.raises(ValueError):
        CTSConfig(alpha=0.9)


def test_run_arguments_roundtrip():
    ra = RunArguments(alpha=0.12, top_k_budget=32)
    cfg = ra.to_cts_config()
    assert cfg.alpha == 0.12
    assert cfg.top_k_budget == 32
