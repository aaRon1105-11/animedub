"""Preflight check for free GPU VRAM and system RAM before heavy stages.

IndexTTS and vocal separation silently spill into shared memory and time out
when desktop apps hold VRAM or system RAM is nearly full; report the likely
culprits by name before starting those stages.
"""
from __future__ import annotations

import csv
import ctypes
import io
import os
import subprocess
import sys

from . import progress

# What the stage itself takes, on top of the ~1.3 GB the Windows desktop
# always holds (IndexTTS-2.5 bf16 peaked at 7.3 GB total = ~6 GB its own).
STAGE_VRAM_MB = {
    "dub": 5800,
    "prepare": 3500,
    "asr": 3000,
    "prosody": 2500,
}
MIN_RAM_MB = 2500
TIMEOUT_SEC = 10

KNOWN_VRAM_APPS = (
    "Adobe Premiere Pro.exe",
    "AfterFX.exe",
    "Photoshop.exe",
    "Resolve.exe",
    "Lively.exe",
    "Livelywpf.exe",
    "obs64.exe",
    "chrome.exe",
    "msedge.exe",
    "Discord.exe",
    "brave.exe",
)
INFO = "info: "            # a warning with this prefix is a note, not a reason to stop
_KNOWN_LOWER = {name.lower() for name in KNOWN_VRAM_APPS}


def _parse_int_mb(text: str) -> int | None:
    s = text.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"):
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _run_text(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_SEC)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def gpu_status() -> dict | None:
    """Return total/used/free VRAM in MB and active compute apps, or None."""
    mem_out = _run_text([
        "nvidia-smi",
        "--query-gpu=memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ])
    if mem_out is None:
        return None

    total_mb = used_mb = None
    for line in mem_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            total_mb = _parse_int_mb(parts[0])
            used_mb = _parse_int_mb(parts[1])
            if total_mb is not None and used_mb is not None:
                break
    if total_mb is None or used_mb is None:
        return None

    apps_out = _run_text([
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    if apps_out is None:
        return None

    apps: list[dict] = []
    for line in apps_out.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        name = ", ".join(parts[1:-1])
        apps.append({
            "pid": pid,
            "name": name,
            "used_mb": _parse_int_mb(parts[-1]),
        })

    return {
        "total_mb": total_mb,
        "used_mb": used_mb,
        "free_mb": total_mb - used_mb,
        "apps": apps,
    }


def running_known_apps() -> list[str]:
    """Return known VRAM-heavy desktop process names currently running."""
    out = _run_text(["tasklist", "/FO", "CSV", "/NH"])
    if not out:
        return []
    seen: dict[str, str] = {}
    for row in csv.reader(io.StringIO(out)):
        if not row:
            continue
        name = row[0].strip()
        if not name:
            continue
        low = name.lower()
        if low in _KNOWN_LOWER or "wallpaper" in low:
            seen.setdefault(low, name)
    return list(seen.values())


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def ram_status() -> dict:
    """Return total_mb and available_mb of physical RAM."""
    if os.name == "nt":
        mem = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            raise ctypes.WinError()
        mb = 1024 * 1024
        return {
            "total_mb": int(mem.ullTotalPhys // mb),
            "available_mb": int(mem.ullAvailPhys // mb),
        }
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = int(rest.strip().split()[0]) // 1024
    except OSError:
        pass
    return {
        "total_mb": info.get("MemTotal", 0),
        "available_mb": info.get("MemAvailable", 0),
    }


def _short_name(path_or_name: str) -> str:
    return path_or_name.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]


def check(stage: str) -> list[str]:
    """Return preflight warnings for `stage` (or skipped notice if nvidia-smi is missing)."""
    warnings: list[str] = []
    need_vram = STAGE_VRAM_MB.get(stage, 0)

    gpu = gpu_status()
    if gpu is None:
        warnings.append(INFO + "nvidia-smi unavailable; GPU VRAM check skipped")
    elif need_vram and gpu["free_mb"] < need_vram:
        msg = (
            f"low free VRAM for {stage}: {gpu['free_mb']} MB free, "
            f"{need_vram} MB needed ({gpu['used_mb']}/{gpu['total_mb']} MB used)"
        )
        known = running_known_apps()
        if known:
            msg += f"; close VRAM-heavy apps: {', '.join(known)}"
        # On Windows (WDDM) every windowed process shows up here with
        # used_memory [N/A]; only the ones with a real number say anything.
        sized = sorted((a for a in gpu["apps"] if a["used_mb"]), key=lambda a: -a["used_mb"])
        if sized:
            bits = [f"{_short_name(a['name'])} (PID {a['pid']}, {a['used_mb']} MB)" for a in sized]
            msg += f"; GPU memory users: {', '.join(bits)}"
        warnings.append(msg)

    ram = ram_status()
    if ram["available_mb"] < MIN_RAM_MB:
        warnings.append(
            f"low available RAM: {ram['available_mb']} MB free, "
            f"{MIN_RAM_MB} MB recommended ({ram['total_mb']} MB total)"
        )

    return warnings


def _interactive() -> bool:
    """True only when a person can answer. On Windows the NUL device reports
    isatty() == True, so `< /dev/null` / `< NUL` would prompt, read EOF and
    abort an unattended run; ask the console API instead."""
    if not sys.stdin.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import msvcrt
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return True                       # no real descriptor: trust isatty()
    mode = ctypes.c_ulong()
    return bool(ctypes.windll.kernel32.GetConsoleMode(ctypes.c_void_p(handle), ctypes.byref(mode)))


def confirm(stage: str) -> bool:
    """Print preflight warnings to stderr and prompt on TTY; return True to proceed."""
    warnings = check(stage)
    for w in warnings:
        print(f"preflight: {w}", file=sys.stderr)
        progress.emit("warn", msg=w)
    if progress.enabled():
        return True
    if all(w.startswith(INFO) for w in warnings) or not _interactive():
        return True
    try:
        ans = input("Continue anyway? [y/N] ")
    except EOFError:
        return False
    return ans.strip().lower() in ("y", "yes")
