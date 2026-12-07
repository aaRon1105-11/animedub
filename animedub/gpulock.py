"""One GPU job at a time.

The target laptop has 8 GB of VRAM and desktop apps already hold a few GB,
so two models loaded at once (e.g. separation + TTS) will run out of memory.
Every stage that puts a model on the GPU wraps that work in `gpu_lock()`.
The lock is a file created with O_EXCL; a lock older than STALE_SEC (a
crashed process) is taken over.
"""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

LOCK = Path(os.environ.get("ANIMEDUB_GPU_LOCK", Path(__file__).resolve().parents[1] / "work" / "gpu.lock"))
STALE_SEC = 3 * 3600


@contextlib.contextmanager
def gpu_lock(owner: str = "", poll: float = 2.0):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {owner} {time.ctime()}".encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > STALE_SEC:
                    LOCK.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(poll)
    try:
        yield
    finally:
        LOCK.unlink(missing_ok=True)
