#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export calibration NLL scores to ``.npz`` for offline analysis / plotting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from cts.config import CTSConfig
from cts.datasets import materialize_windows
from cts.io_utils import save_scores_npz
from cts.models import load_causal_lm
from cts.scoring import collect_nll_scores_from_windows
from cts.seed import set_global_seed, torch_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export calibration scores.")
    p.add_argument("--model_name", type=str, default="gpt2")
    p.add_argument("--max_windows", type=int, default=800)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--out", type=str, default="artifacts/calib_scores.npz")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_global_seed(args.seed)
    device = torch_device()
    model, tok = load_causal_lm(args.model_name, device)
    cfg = CTSConfig(
        model_name=args.model_name,
        max_length=args.max_length,
        max_windows=args.max_windows,
        seed=args.seed,
    )
    windows = materialize_windows(tok, "train", cfg.max_length, cfg.max_windows)
    mid = max(1, len(windows) // 2)
    cal = windows[:mid]
    scores = collect_nll_scores_from_windows(model, device, cal, cfg.score_batch_size)
    out_path = ROOT / args.out
    save_scores_npz(
        out_path,
        scores,
        meta={
            "model_name": args.model_name,
            "num_windows": len(cal),
            "max_length": args.max_length,
        },
    )
    print(f"Wrote {scores.numel()} scores to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
