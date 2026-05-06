"""Declarative hyperparameter grids for sweeps and ablation studies."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple


@dataclass(frozen=True)
class SweepAxis:
    """One named axis in a Cartesian product sweep."""

    name: str
    values: Tuple[Any, ...]


def cartesian_product(axes: Sequence[SweepAxis]) -> Iterator[Dict[str, Any]]:
    """Yield dicts mapping axis name -> value for full Cartesian grid."""
    if not axes:
        yield {}
        return
    names = [a.name for a in axes]
    vals = [list(a.values) for a in axes]
    for combo in product(*vals):
        yield dict(zip(names, combo))


def cts_default_sweep_axes() -> List[SweepAxis]:
    """Reasonable small grid for local debugging (not full paper-scale)."""
    return [
        SweepAxis("alpha", (0.05, 0.10, 0.15)),
        SweepAxis("top_k_budget", (32, 64, 128)),
        SweepAxis("max_windows", (256, 512, 1024)),
    ]


def format_sweep_row(cfg: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten config + metrics for CSV export."""
    row: Dict[str, Any] = {}
    row.update(cfg)
    row.update(metrics)
    return row


def learning_rate_schedule(
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.1,
) -> List[float]:
    """
    Linear warmup + cosine decay to ``base_lr * min_ratio``.

    Reserved for optional adapter finetuning experiments (not used in CTS core).
    """
    if warmup_steps < 0 or total_steps < 1:
        raise ValueError("invalid schedule")
    out: List[float] = []
    min_lr = base_lr * min_ratio
    for t in range(total_steps):
        if t < warmup_steps:
            lr = base_lr * (t + 1) / max(warmup_steps, 1)
        else:
            progress = (t - warmup_steps) / max(total_steps - warmup_steps, 1)
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + __import__("math").cos(__import__("math").pi * progress))
        out.append(float(lr))
    return out
