"""Centralized literals for datasets, defaults, and numerical guards."""

from __future__ import annotations

DEFAULT_WIKITEXT_PATH = "wikitext"
DEFAULT_WIKITEXT_CONFIG = "wikitext-2-raw-v1"
DEFAULT_TEXT_COLUMN = "text"

DEFAULT_MODEL = "gpt2"
DEFAULT_MAX_LENGTH = 128
DEFAULT_CALIB_FRACTION = 0.5
DEFAULT_ALPHA = 0.1
DEFAULT_TOP_K = 64
DEFAULT_MAX_WINDOWS = 2000
DEFAULT_SCORE_BATCH = 8

MIN_ALPHA = 1e-6
MAX_ALPHA = 0.499
MIN_TOP_K = 1
EPS_LOG = 1e-12
