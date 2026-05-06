"""HuggingFace causal LM loading with dtype and device helpers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_name: str, **kwargs: Any) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_name, **kwargs)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(
    model_name: str,
    device: torch.device,
    *,
    torch_dtype: Optional[torch.dtype] = None,
    low_cpu_mem_usage: bool = True,
    **kwargs: Any,
) -> Tuple[nn.Module, AutoTokenizer]:
    """
    Load ``AutoModelForCausalLM`` in eval mode on ``device``.

    If CUDA is available and ``torch_dtype`` is None, defaults to ``float16``.
    """
    tokenizer = load_tokenizer(model_name)
    if torch_dtype is None and device.type == "cuda":
        torch_dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=low_cpu_mem_usage,
        **kwargs,
    )
    model.eval()
    model.to(device)
    return model, tokenizer


def model_summary(model: nn.Module) -> str:
    """Return parameter count string for logging."""
    n_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"parameters={n_params:,} trainable={trainable:,}"
