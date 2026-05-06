"""Lightweight structured logging without external dependencies."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping, TextIO


class JsonlLogger:
    """Append one JSON object per line to a stream (stdout by default)."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream or sys.stdout

    def log(self, event: str, **fields: Any) -> None:
        payload = {"ts": time.time(), "event": event, **fields}
        self._stream.write(json.dumps(payload, default=_json_default) + "\n")
        self._stream.flush()


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Mapping):
        return dict(obj)
    return str(obj)
