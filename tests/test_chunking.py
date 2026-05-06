from __future__ import annotations

import torch

from cts.chunking import chunked, stack_windows


def test_chunked_yields_all():
    xs = list(range(10))
    out = [list(c) for c in chunked(xs, 3)]
    assert out == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]


def test_stack_windows():
    batch = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])]
    t = stack_windows(batch)
    assert t.shape == (2, 3)
