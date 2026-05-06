"""
CTS (Conformal Token Set) decoding — token-level split conformal sets with top-k envelopes.

Public API re-exports stable entry points for scripts and tests.
"""

from cts.config import CTSConfig, RunArguments
from cts.conformal import conformal_quantile, split_conformal_index
from cts.experiments import ExperimentRunner
from cts.metrics import CTSEvalResult, summarize_runs
from cts.scoring import collect_nll_scores_from_windows
from cts.pipeline import run_calibration_eval_cli

__all__ = [
    "CTSConfig",
    "RunArguments",
    "CTSEvalResult",
    "ExperimentRunner",
    "conformal_quantile",
    "split_conformal_index",
    "collect_nll_scores_from_windows",
    "summarize_runs",
    "run_calibration_eval_cli",
]

__version__ = "0.2.0"
