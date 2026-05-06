"""Configuration dataclasses with validation for CTS experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from cts.constants import (
    DEFAULT_ALPHA,
    DEFAULT_CALIB_FRACTION,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MAX_WINDOWS,
    DEFAULT_MODEL,
    DEFAULT_SCORE_BATCH,
    DEFAULT_TOP_K,
    DEFAULT_WIKITEXT_CONFIG,
    DEFAULT_WIKITEXT_PATH,
    MAX_ALPHA,
    MIN_ALPHA,
    MIN_TOP_K,
)


def _clip_alpha(alpha: float) -> float:
    if not (MIN_ALPHA <= alpha <= MAX_ALPHA):
        raise ValueError(f"alpha must lie in [{MIN_ALPHA}, {MAX_ALPHA}], got {alpha}")
    return float(alpha)


@dataclass(frozen=True)
class CTSConfig:
    """Immutable hyperparameters shared across calibration and evaluation."""

    model_name: str = DEFAULT_MODEL
    dataset_name: str = DEFAULT_WIKITEXT_PATH
    dataset_config: str = DEFAULT_WIKITEXT_CONFIG
    text_column: str = "text"
    max_length: int = DEFAULT_MAX_LENGTH
    score_batch_size: int = DEFAULT_SCORE_BATCH
    calib_fraction: float = DEFAULT_CALIB_FRACTION
    alpha: float = DEFAULT_ALPHA
    top_k_budget: int = DEFAULT_TOP_K
    seed: int = 0
    max_windows: int = DEFAULT_MAX_WINDOWS
    device: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha", _clip_alpha(self.alpha))
        if self.max_length < 8:
            raise ValueError("max_length too small for meaningful LM context")
        if not (0.0 < self.calib_fraction < 1.0):
            raise ValueError("calib_fraction must be in (0,1)")
        if self.top_k_budget < MIN_TOP_K:
            raise ValueError(f"top_k_budget must be >= {MIN_TOP_K}")
        if self.score_batch_size < 1:
            raise ValueError("score_batch_size must be >= 1")


@dataclass
class RunArguments:
    """Mutable CLI-backed arguments (mirrors argparse namespace)."""

    model_name: str = DEFAULT_MODEL
    max_length: int = DEFAULT_MAX_LENGTH
    max_windows: int = DEFAULT_MAX_WINDOWS
    alpha: float = DEFAULT_ALPHA
    top_k_budget: int = DEFAULT_TOP_K
    seed: int = 0
    calib_fraction: float = DEFAULT_CALIB_FRACTION
    json_log: bool = field(default=False)

    def to_cts_config(self) -> CTSConfig:
        return CTSConfig(
            model_name=self.model_name,
            max_length=self.max_length,
            max_windows=self.max_windows,
            alpha=self.alpha,
            top_k_budget=self.top_k_budget,
            seed=self.seed,
            calib_fraction=self.calib_fraction,
        )
