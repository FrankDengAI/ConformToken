"""CLI entrypoints that print human-readable summaries."""

from __future__ import annotations

import argparse

from cts.cli import build_cts_decode_parser, run_arguments_from_namespace
from cts.experiments import ExperimentRunner


def run_calibration_eval_cli(args: argparse.Namespace | None = None) -> None:
    """Default paper reproduction: calibrate on train split, eval on remainder + validation."""
    parser = build_cts_decode_parser()
    ns = parser.parse_args(args)
    ra = run_arguments_from_namespace(ns)
    cfg = ra.to_cts_config()
    runner = ExperimentRunner(cfg, json_log=ra.json_log)
    out = runner.run_default_pipeline()
    q_hat = out["q_hat"]
    print(f"Calibrated quantile q_hat (NLL threshold): {q_hat:.4f}", flush=True)
    sb = out["split_eval"]
    print(
        f"Split evaluation | coverage={sb['coverage']:.4f} | mean |C_t|={sb['mean_set_size']:.2f} | "
        f"abstention={sb['abstention_rate']:.4f}",
        flush=True,
    )
    sv = out["validation_eval"]
    print(
        f"Validation | coverage={sv['coverage']:.4f} | mean |C_t|={sv['mean_set_size']:.2f} | "
        f"abstention={sv['abstention_rate']:.4f}",
        flush=True,
    )
