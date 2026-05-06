"""Batch iterators for variable-length window tensors."""

from __future__ import annotations

from typing import Generic, Iterator, List, Sequence, TypeVar

import torch

T = TypeVar("T")


def chunked(items: Sequence[T], size: int) -> Iterator[List[T]]:
    """Yield non-overlapping chunks of ``items``; last chunk may be shorter."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    buf: List[T] = []
    for it in items:
        buf.append(it)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def stack_windows(batch: Sequence[torch.Tensor]) -> torch.Tensor:
    """Stack 1D int64 windows into [B, T] tensor."""
    return torch.stack(list(batch), dim=0)
