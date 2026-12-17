"""Optional machine-readable progress events."""
from __future__ import annotations

import json
import sys
import threading
from typing import TextIO

_stream: TextIO | None = None
_lock = threading.Lock()


def enable(stream: TextIO) -> None:
    global _stream
    _stream = stream


def disable() -> None:
    global _stream
    with _lock:
        _stream = None


def enabled() -> bool:
    return _stream is not None


def emit(ev: str, **fields: object) -> None:
    stream = _stream
    if stream is None:
        return
    line = json.dumps({"v": 1, "ev": ev, **fields}, ensure_ascii=False)
    with _lock:
        stream.write(line + "\n")
        stream.flush()
