"""Nonconformity scores from causal LM logits (NLL of realized tokens)."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cts.chunking import chunked, stack_windows


@torch.inference_mode()
def nll_scores_from_logits(
    logits_btV: torch.Tensor,
    targets_bt: torch.Tensor,
) -> torch.Tensor:
    """
    Per-position negative log-likelihood of the realized next token.

    logits_btV: [B, T, V] for positions predicting token at t+1
    targets_bt: [B, T] integer token ids
    Returns flattened scores length B*T.
    """
    logp = F.log_softmax(logits_btV, dim=-1)
    idx = targets_bt.unsqueeze(-1)
    chosen = logp.gather(-1, idx).squeeze(-1)
    nll = -chosen
    return nll.reshape(-1).detach().cpu()


@torch.inference_mode()
def collect_nll_scores_from_windows(
    model: nn.Module,
    device: torch.device,
    windows: Sequence[torch.Tensor],
    batch_size: int,
) -> torch.Tensor:
    """Run model on 1D token windows and concatenate all position-wise NLL scores."""
    parts: List[torch.Tensor] = []
    for batch in chunked(list(windows), batch_size):
        input_ids = stack_windows(batch).to(device)
        logits = model(input_ids).logits[:, :-1]
        targets = input_ids[:, 1:]
        parts.append(nll_scores_from_logits(logits, targets))
    if not parts:
        return torch.zeros(0)
    return torch.cat(parts, dim=0)


@torch.inference_mode()
def entropy_from_logits(logits_btV: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of softmax at each position, shape [B, T]."""
    logp = F.log_softmax(logits_btV, dim=-1)
    p = logp.exp()
    ent = -(p * logp).sum(dim=-1)
    return ent
