"""High-level experiment orchestration (calibration splits, eval loops, sweeps)."""

from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional, Sequence, Tuple

import torch

from cts.config import CTSConfig
from cts.conformal import conformal_quantile
from cts.datasets import materialize_windows
from cts.logging_utils import JsonlLogger
from cts.metrics import CTSEvalResult, evaluate_cts_on_windows, summarize_runs
from cts.models import load_causal_lm
from cts.scoring import collect_nll_scores_from_windows
from cts.seed import set_global_seed, torch_device


class ExperimentRunner:
    """
    End-to-end runner: materialize windows, split for calibration, compute q_hat, evaluate.

    Designed for single-GPU academic-scale runs (WikiText-2 + GPT-2 class models).
    """

    def __init__(self, cfg: CTSConfig, *, json_log: bool = False) -> None:
        self.cfg = cfg
        self._log = JsonlLogger() if json_log else None

    def _emit(self, event: str, **fields) -> None:
        if self._log:
            self._log.log(event, **fields)

    def prepare_model(self) -> Tuple[torch.device, object, object]:
        set_global_seed(self.cfg.seed)
        device = torch_device(self.cfg.device)
        model, tokenizer = load_causal_lm(self.cfg.model_name, device)
        self._emit("model_loaded", model=self.cfg.model_name, device=str(device))
        return device, model, tokenizer

    def load_windows(
        self,
        tokenizer,
        split: str,
        max_windows: Optional[int] = None,
    ) -> List[torch.Tensor]:
        mw = max_windows if max_windows is not None else self.cfg.max_windows
        return materialize_windows(
            tokenizer,
            split,
            self.cfg.max_length,
            mw,
            dataset_name=self.cfg.dataset_name,
            dataset_config=self.cfg.dataset_config,
            text_column=self.cfg.text_column,
        )

    def calibration_split(
        self,
        windows: Sequence[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        n = len(windows)
        mid = max(1, int(n * self.cfg.calib_fraction))
        return list(windows[:mid]), list(windows[mid:])

    def calibrate_threshold(
        self,
        model,
        device: torch.device,
        calib_windows: Sequence[torch.Tensor],
    ) -> float:
        print("Computing calibration scores on first split...", flush=True)
        scores = collect_nll_scores_from_windows(
            model,
            device,
            calib_windows,
            self.cfg.score_batch_size,
        )
        q_hat = conformal_quantile(scores, self.cfg.alpha)
        self._emit(
            "calibration_done",
            num_scores=int(scores.numel()),
            q_hat=q_hat,
            alpha=self.cfg.alpha,
        )
        return q_hat

    def evaluate(
        self,
        model,
        device: torch.device,
        eval_windows: Sequence[torch.Tensor],
        q_hat: float,
    ) -> CTSEvalResult:
        res = evaluate_cts_on_windows(
            model,
            device,
            eval_windows,
            q_hat,
            self.cfg.top_k_budget,
            batch_size=self.cfg.score_batch_size,
        )
        self._emit("eval_done", **res.as_dict())
        return res

    def run_default_pipeline(self) -> dict:
        """Train-free calibration + split eval + small validation eval (paper script)."""
        device, model, tokenizer = self.prepare_model()
        print("Materializing train windows (streaming)...", flush=True)
        all_w = self.load_windows(tokenizer, "train", self.cfg.max_windows)
        cal_a, cal_b = self.calibration_split(all_w)
        q_hat = self.calibrate_threshold(model, device, cal_a)
        print("Evaluating on held-out train windows...", flush=True)
        res_b = self.evaluate(model, device, cal_b, q_hat)
        print("Materializing validation windows...", flush=True)
        val_w = self.load_windows(
            tokenizer,
            "validation",
            max(500, self.cfg.max_windows // 4),
        )
        print("Evaluating on validation windows...", flush=True)
        res_v = self.evaluate(model, device, val_w, q_hat)
        return {
            "config": asdict(self.cfg),
            "q_hat": q_hat,
            "split_eval": res_b.as_dict(),
            "validation_eval": res_v.as_dict(),
        }

def aggregate_eval_results(results: Sequence[CTSEvalResult]) -> dict:
    """Wrapper around ``summarize_runs`` for notebooks."""
    return summarize_runs(results)
