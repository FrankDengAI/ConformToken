"""Ablation helpers: baseline masks vs CTS, entropy thresholds, etc."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class BaselineConfig:
    """Top-k-only or entropy-threshold baseline."""

    mode: str  # "topk" | "entropy"
    k: int = 64
    entropy_threshold: float = 2.5


def topk_only_mask(log_probs_btV: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask selecting top-k logits per position (no conformal cut)."""
    idx = torch.topk(log_probs_btV, k=min(k, log_probs_btV.size(-1)), dim=-1).indices
    m = torch.zeros_like(log_probs_btV, dtype=torch.bool)
    m.scatter_(-1, idx, True)
    return m


def entropy_threshold_mask(log_probs_btV: torch.Tensor, H_max: float) -> torch.Tensor:
    """Keep all tokens if row entropy <= H_max else keep top-1 (toy baseline)."""
    p = log_probs_btV.exp()
    H = -(p * log_probs_btV).sum(dim=-1, keepdim=True)
    always = torch.ones_like(log_probs_btV, dtype=torch.bool)
    greedy = torch.zeros_like(log_probs_btV, dtype=torch.bool)
    greedy.scatter_(-1, torch.argmax(log_probs_btV, dim=-1, keepdim=True), True)
    return torch.where(H <= H_max, always, greedy)


def baseline_eval_token(
    log_probs_row: torch.Tensor,
    target: int,
    baseline: BaselineConfig,
) -> Tuple[bool, int]:
    """Return (covered, set_size) for one position under baseline."""
    if baseline.mode == "topk":
        m = topk_only_mask(log_probs_row.unsqueeze(0), baseline.k).squeeze(0)
    elif baseline.mode == "entropy":
        m = entropy_threshold_mask(log_probs_row.unsqueeze(0), baseline.entropy_threshold).squeeze(0)
    else:
        raise ValueError(baseline.mode)
    size = int(m.sum().item())
    covered = bool(m[target].item())
    return covered, size
