"""One GPU job at a time.

The target laptop has 8 GB of VRAM and desktop apps already hold a few GB,
so two models loaded at once (e.g. separation + TTS) will run out of memory.
Every stage that puts a model on the GPU wraps that work in `gpu_lock()`.
The lock is a file created with O_EXCL holding the owner's PID. A lock whose
owner process is gone (a crashed or killed worker never runs its `finally`)
is taken over at once; one older than STALE_SEC is taken over regardless.
"""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

LOCK = Path(os.environ.get("ANIMEDUB_GPU_LOCK", Path(__file__).resolve().parents[1] / "work" / "gpu.lock"))
STALE_SEC = 3 * 3600


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _owner_dead() -> bool:
    try:
        pid = int(LOCK.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return False                                   # unreadable / being written: wait
    return not _alive(pid)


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
                if _owner_dead() or time.time() - LOCK.stat().st_mtime > STALE_SEC:
                    LOCK.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            time.sleep(poll)
    try:
        yield
    finally:
        LOCK.unlink(missing_ok=True)
