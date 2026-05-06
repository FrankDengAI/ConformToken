"""Top-k logit envelopes and CTS mask construction."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def topk_mask_from_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Boolean mask [..., V] that is True exactly on the top-k indices by logit value.

    Ties broken arbitrarily by torch.topk (stable enough for engineering use).
    """
    if k >= logits.size(-1):
        return torch.ones_like(logits, dtype=torch.bool)
    idx = torch.topk(logits, k=k, dim=-1).indices
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    return mask


def cts_mask_row(
    log_probs_row: torch.Tensor,
    q_hat: float,
    k: int,
) -> torch.Tensor:
    """
    Single position: conformal mask intersect top-k on log-probability rows.

    log_probs_row shape [V].
    """
    nll = -log_probs_row
    cf = nll <= q_hat
    if k >= log_probs_row.numel():
        return cf
    top_idx = torch.topk(log_probs_row, k=k).indices
    env = torch.zeros_like(cf)
    env[top_idx] = True
    return cf & env


def batched_cts_masks(
    log_probs_btV: torch.Tensor,
    q_hat: float,
    k: int,
) -> torch.Tensor:
    """Batched version; returns bool [B, T, V]."""
    nll = -log_probs_btV
    cf = nll <= q_hat
    if k >= log_probs_btV.size(-1):
        return cf
    top_idx = torch.topk(log_probs_btV, k=k, dim=-1).indices
    env = torch.zeros_like(cf)
    env.scatter_(-1, top_idx, True)
    return cf & env


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply -inf to masked-out logits before softmax (for constrained decoding stubs)."""
    neg = torch.finfo(logits.dtype).min / 4
    adj = logits.masked_fill(~mask, neg)
    return F.log_softmax(adj, dim=-1)
