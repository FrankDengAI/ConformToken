"""
Optional training utilities (LoRA-style adapter stubs).

CTS decoding itself is **inference-time** calibration; this module exists so that
researchers can extend the repo with lightweight finetuning without forking
the evaluation stack. Default paper experiments **do not** call these functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW


@dataclass
class TrainConfig:
    lr: float = 2e-4
    weight_decay: float = 0.01
    max_steps: int = 100
    grad_clip: float = 1.0


def noop_train_step(model: nn.Module, batch: torch.Tensor) -> float:
    """Return 0.0 loss without mutating ``model`` (connectivity test)."""
    with torch.no_grad():
        _ = model(batch)
    return 0.0


def simple_lm_train_loop(
    model: nn.Module,
    batches: Iterator[torch.Tensor],
    cfg: TrainConfig,
    *,
    device: torch.device,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
) -> List[float]:
    """
    Minimal LM next-token CE loop (only runs if ``loss_fn`` provided).

    If ``loss_fn`` is None, runs ``noop_train_step`` for each batch (safe dry-run).
    """
    model.train()
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses: List[float] = []
    step = 0
    for batch in batches:
        if step >= cfg.max_steps:
            break
        batch = batch.to(device)
        if loss_fn is None:
            losses.append(noop_train_step(model, batch))
            step += 1
            continue
        logits = model(batch).logits[:, :-1]
        targets = batch[:, 1:]
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(float(loss.detach().cpu().item()))
        step += 1
    model.eval()
    return losses
