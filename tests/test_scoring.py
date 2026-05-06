from __future__ import annotations

import torch
import torch.nn as nn

from cts.scoring import entropy_from_logits, nll_scores_from_logits


class ToyLM(nn.Module):
    def __init__(self, vocab: int = 11) -> None:
        super().__init__()
        self.vocab = vocab
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids):  # noqa: N802
        b, t = input_ids.shape
        logits = torch.randn(b, t, self.vocab, device=input_ids.device) * 0.1 + self.w
        out = type("O", (), {})()
        out.logits = logits
        return out


def test_nll_scores_shape():
    m = ToyLM()
    x = torch.randint(0, 11, (2, 8))
    logits = m(x).logits[:, :-1]
    tgt = x[:, 1:]
    s = nll_scores_from_logits(logits, tgt)
    assert s.numel() == 2 * 7


def test_entropy_positive():
    logits = torch.randn(1, 2, 15)
    h = entropy_from_logits(logits)
    assert (h >= 0).all()
