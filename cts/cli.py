"""Argument parsers for CTS command-line tools."""

from __future__ import annotations

import argparse

from cts.config import RunArguments
from cts.constants import (
    DEFAULT_ALPHA,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MAX_WINDOWS,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
)


def build_cts_decode_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cts_decode.py",
        description="CTS: calibrate conformal NLL threshold and evaluate on WikiText windows.",
    )
    p.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    p.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    p.add_argument("--max_windows", type=int, default=DEFAULT_MAX_WINDOWS)
    p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    p.add_argument("--top_k_budget", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--calib_fraction", type=float, default=0.5)
    p.add_argument("--json_log", action="store_true", help="Emit JSONL progress lines.")
    return p


def run_arguments_from_namespace(ns: argparse.Namespace) -> RunArguments:
    return RunArguments(
        model_name=ns.model_name,
        max_length=ns.max_length,
        max_windows=ns.max_windows,
        alpha=ns.alpha,
        top_k_budget=ns.top_k_budget,
        seed=ns.seed,
        calib_fraction=ns.calib_fraction,
        json_log=bool(ns.json_log),
    )
