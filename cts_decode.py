#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CTS decoding — CLI entry (paper reproduction).

Implementation lives in the ``cts`` package; this file remains the canonical
script path cited by the LaTeX appendix.

Usage:
  python cts_decode.py --max_windows 2000 --alpha 0.1 --top_k_budget 64
"""

from __future__ import annotations

from cts.pipeline import run_calibration_eval_cli

if __name__ == "__main__":
    run_calibration_eval_cli()
