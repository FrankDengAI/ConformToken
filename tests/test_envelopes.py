from __future__ import annotations

import torch

from cts.envelopes import batched_cts_masks, topk_mask_from_logits


def test_topk_mask_count():
    logits = torch.randn(2, 3, 50)
    m = topk_mask_from_logits(logits, k=7)
    assert m.shape == logits.shape
    assert int(m[0, 0].sum()) == 7


def test_batched_cts_masks_subset_of_topk():
    torch.manual_seed(1)
    logp = torch.log_softmax(torch.randn(2, 4, 32), dim=-1)
    q_hat = 5.0
    k = 10
    m = batched_cts_masks(logp, q_hat, k)
    top = topk_mask_from_logits(logp, k)
    assert bool((m & ~top).sum() == 0)
