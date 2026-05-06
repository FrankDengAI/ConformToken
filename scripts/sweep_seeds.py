#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repeat CTS calibration/eval with different RNG seeds; aggregate mean/std."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cts.config import CTSConfig
from cts.experiments import ExperimentRunner, aggregate_eval_results
from cts.metrics import CTSEvalResult


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-seed CTS stability.")
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--model_name", type=str, default="gpt2")
    p.add_argument("--max_windows", type=int, default=512)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--top_k_budget", type=int, default=64)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    val_results: list[CTSEvalResult] = []
    for sd in seeds:
        cfg = CTSConfig(
            model_name=args.model_name,
            max_windows=args.max_windows,
            alpha=args.alpha,
            top_k_budget=args.top_k_budget,
            seed=sd,
        )
        runner = ExperimentRunner(cfg)
        out = runner.run_default_pipeline()
        val_results.append(
            CTSEvalResult(
                coverage=out["validation_eval"]["coverage"],
                mean_set_size=out["validation_eval"]["mean_set_size"],
                abstention_rate=out["validation_eval"]["abstention_rate"],
                num_positions=int(out["validation_eval"]["num_positions"]),
            )
        )
    agg = aggregate_eval_results(val_results)
    print("Validation aggregate across seeds:", agg, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
