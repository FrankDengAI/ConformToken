"""Streaming WikiText windows and materialization helpers."""

from __future__ import annotations

from typing import Iterator, List, Sequence

import torch
from datasets import load_dataset
from torch.utils.data import IterableDataset
from transformers import AutoTokenizer

from cts.constants import DEFAULT_TEXT_COLUMN, DEFAULT_WIKITEXT_CONFIG, DEFAULT_WIKITEXT_PATH


def iter_text_windows(
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    max_length: int,
    max_windows: int,
) -> Iterator[torch.Tensor]:
    """Yield token windows of length ``max_length`` from text pieces."""
    buffer: List[int] = []
    count = 0
    for piece in texts:
        if not piece or not piece.strip():
            continue
        ids = tokenizer.encode(piece, add_special_tokens=False)
        buffer.extend(ids)
        while len(buffer) >= max_length and count < max_windows:
            window = buffer[:max_length]
            buffer = buffer[max_length // 2 :]
            yield torch.tensor(window, dtype=torch.long)
            count += 1


class WikiTextWindowDataset(IterableDataset):
    """IterableDataset over HuggingFace WikiText streaming split."""

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        split: str,
        max_length: int,
        max_windows: int,
        *,
        dataset_name: str = DEFAULT_WIKITEXT_PATH,
        dataset_config: str = DEFAULT_WIKITEXT_CONFIG,
        text_column: str = DEFAULT_TEXT_COLUMN,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.split = split
        self.max_length = max_length
        self.max_windows = max_windows
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.text_column = text_column

    def __iter__(self) -> Iterator[torch.Tensor]:
        ds = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split,
            streaming=True,
        )
        texts = (row[self.text_column] for row in ds)
        yield from iter_text_windows(
            self.tokenizer, texts, self.max_length, self.max_windows
        )


def materialize_windows(
    tokenizer: AutoTokenizer,
    split: str,
    max_length: int,
    max_windows: int,
    **kwargs,
) -> List[torch.Tensor]:
    """Eagerly clone all windows from a streaming iterator into RAM."""
    ds = WikiTextWindowDataset(
        tokenizer,
        split,
        max_length,
        max_windows,
        **kwargs,
    )
    return [w.clone() for w in ds]
