"""Evaluation metrics for CTS decoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cts.chunking import chunked, stack_windows


@dataclass(frozen=True)
class CTSEvalResult:
    """Aggregated evaluation numbers on a token-position corpus."""

    coverage: float
    mean_set_size: float
    abstention_rate: float
    num_positions: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "coverage": self.coverage,
            "mean_set_size": self.mean_set_size,
            "abstention_rate": self.abstention_rate,
            "num_positions": float(self.num_positions),
        }


@torch.inference_mode()
def evaluate_cts_on_windows(
    model: nn.Module,
    device: torch.device,
    windows: Sequence[torch.Tensor],
    q_hat: float,
    top_k_budget: int,
    batch_size: int = 8,
) -> CTSEvalResult:
    """
    Empirical coverage / mean set cardinality / abstention on held-out windows.

    Abstention: realized next token not in CTS set after top-k intersection.
    """
    covered = 0
    total = 0
    set_sizes: List[int] = []
    abstentions = 0

    for batch in chunked(list(windows), batch_size):
        input_ids = stack_windows(batch).to(device)
        logits = model(input_ids).logits[:, :-1]
        targets = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        nll = -log_probs
        topk_idx = torch.topk(log_probs, k=min(top_k_budget, log_probs.size(-1)), dim=-1).indices

        bsz, tlen, vocab = nll.shape
        for b in range(bsz):
            for t in range(tlen):
                total += 1
                tgt = int(targets[b, t].item())
                row = nll[b, t]
                mask = row <= q_hat
                if top_k_budget < vocab:
                    env = torch.zeros_like(mask, dtype=torch.bool)
                    env[topk_idx[b, t]] = True
                    mask = mask & env
                if mask[tgt]:
                    covered += 1
                else:
                    abstentions += 1
                set_sizes.append(int(mask.sum().item()))

    mean_size = float(sum(set_sizes) / max(len(set_sizes), 1))
    return CTSEvalResult(
        coverage=covered / max(total, 1),
        mean_set_size=mean_size,
        abstention_rate=abstentions / max(total, 1),
        num_positions=total,
    )


def summarize_runs(results: Sequence[CTSEvalResult]) -> Dict[str, float]:
    """Mean/std of coverage and abstention across repeated runs."""
    import math

    if not results:
        return {}
    cov = [r.coverage for r in results]
    abst = [r.abstention_rate for r in results]
    ms = [r.mean_set_size for r in results]

    def _mean_std(xs: List[float]) -> tuple[float, float]:
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1)
        return m, math.sqrt(v)

    c_m, c_s = _mean_std(cov)
    a_m, a_s = _mean_std(abst)
    s_m, s_s = _mean_std(ms)
    return {
        "coverage_mean": c_m,
        "coverage_std": c_s,
        "abstention_mean": a_m,
        "abstention_std": a_s,
        "mean_set_mean": s_m,
        "mean_set_std": s_s,
    }
