"""Utilities for constrained next-token distributions (decoding stubs)."""

from __future__ import annotations

from typing import Optional

import torch

from cts.envelopes import masked_log_probs


def greedy_next_token(
    logits_row: torch.Tensor,
    mask_row: Optional[torch.Tensor] = None,
) -> int:
    """Argmax over vocabulary, optionally restricted to ``mask_row`` True entries."""
    if mask_row is None:
        return int(torch.argmax(logits_row).item())
    adj = logits_row.clone()
    adj.masked_fill_(~mask_row, torch.finfo(logits_row.dtype).min / 4)
    return int(torch.argmax(adj).item())


def sample_next_token(
    logits_row: torch.Tensor,
    mask_row: torch.Tensor,
    rng: torch.Generator | None = None,
) -> int:
    """Categorical sample from CTS-masked distribution."""
    lp = masked_log_probs(logits_row.unsqueeze(0), mask_row.unsqueeze(0)).squeeze(0)
    p = lp.exp()
    return int(torch.multinomial(p, 1, generator=rng).item())


def kl_to_uniform(logits_row: torch.Tensor, mask_row: torch.Tensor) -> float:
    """Diagnostic: KL( p_masked || uniform_on_support ) for analysis scripts."""
    lp = masked_log_probs(logits_row.unsqueeze(0), mask_row.unsqueeze(0)).squeeze(0)
    p = lp.exp()
    support = mask_row.sum().clamp(min=1).float()
    u = mask_row.float() / support
    mask = mask_row & (p > 0)
    kl = (p * (torch.log(p.clamp(min=1e-12)) - torch.log(u.clamp(min=1e-12)))).sum()
    return float(kl.item())
