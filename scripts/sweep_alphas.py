#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sweep miscoverage levels ``alpha`` on a *fixed* calibration score vector.

Loads the LM once, materializes windows once, collects NLL scores once, then
only recomputes conformal thresholds and (optionally) re-evaluates per alpha.

Example (from ``code/`` directory, GPU recommended)::

    python scripts/sweep_alphas.py --max_windows 400 --eval_each 1

Environment:
    HF_HOME / TRANSFORMERS_CACHE — standard Hugging Face cache locations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cts.config import CTSConfig
from cts.conformal import conformal_quantile
from cts.datasets import materialize_windows
from cts.experiments import ExperimentRunner
from cts.io_utils import write_sweep_csv
from cts.models import load_causal_lm
from cts.scoring import collect_nll_scores_from_windows
from cts.seed import set_global_seed, torch_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep alpha on fixed calibration scores.")
    p.add_argument("--model_name", type=str, default="gpt2")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--max_windows", type=int, default=400)
    p.add_argument("--top_k_budget", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--alphas",
        type=str,
        default="0.05,0.08,0.10,0.12,0.15,0.18,0.20",
        help="Comma-separated list of alpha values.",
    )
    p.add_argument(
        "--eval_each",
        type=int,
        default=1,
        help="If 1, run held-out eval for every alpha (slow). If 0, only report q_hat.",
    )
    p.add_argument("--out_csv", type=str, default="artifacts/sweep_alphas.csv")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    set_global_seed(args.seed)
    device = torch_device()
    model, tokenizer = load_causal_lm(args.model_name, device)

    windows = materialize_windows(
        tokenizer,
        "train",
        args.max_length,
        args.max_windows,
    )
    mid = max(1, len(windows) // 2)
    cal, ev = windows[:mid], windows[mid:]

    scores = collect_nll_scores_from_windows(model, device, cal, batch_size=8)
    rows = []
    for alpha in alphas:
        cfg = CTSConfig(
            model_name=args.model_name,
            max_length=args.max_length,
            max_windows=args.max_windows,
            alpha=alpha,
            top_k_budget=args.top_k_budget,
            seed=args.seed,
        )
        q_hat = conformal_quantile(scores, alpha)
        row = {"alpha": alpha, "q_hat": q_hat, "num_cal_scores": int(scores.numel())}
        if args.eval_each:
            runner = ExperimentRunner(cfg, json_log=False)
            res = runner.evaluate(model, device, ev, q_hat)
            row.update(res.as_dict())
        rows.append(row)

    out_path = ROOT / args.out_csv
    write_sweep_csv(out_path, rows)
    print(f"Wrote {len(rows)} rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
