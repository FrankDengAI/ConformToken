#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Micro-benchmark: batched forward passes through a causal LM.

Measures wall time for ``n_batches`` of shape [B, T] on CUDA (if available).
Not a rigorous MLPerf submission — intended for regression tracking in CI.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from cts.models import load_causal_lm
from cts.seed import set_global_seed, torch_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LM forward micro-benchmark.")
    p.add_argument("--model_name", type=str, default="gpt2")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--n_batches", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    set_global_seed(args.seed)
    device = torch_device()
    model, tok = load_causal_lm(args.model_name, device)
    vocab = tok.vocab_size
    times: list[float] = []
    for i in range(args.warmup + args.n_batches):
        x = torch.randint(0, vocab, (args.batch_size, args.seq_len), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x).logits
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= args.warmup:
            times.append(dt)
    mean_ms = 1000.0 * statistics.mean(times)
    std_ms = 1000.0 * statistics.pstdev(times) if len(times) > 1 else 0.0
    print(
        f"mean_batch_ms={mean_ms:.3f} std_batch_ms={std_ms:.3f} "
        f"batch={args.batch_size} seq={args.seq_len} device={device}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
