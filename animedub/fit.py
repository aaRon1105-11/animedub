"""Fit a synthesized line into the time slot of the original Japanese line.

Policy (from the research: heavy speed-ups are the #1 audible artefact):
  * trim leading/trailing silence from the TTS output first;
  * a line may run past the original end into the following silence
    ("time borrowing"), but never into the next line;
  * speed changes are capped (default 0.93x-1.15x); anything that needs more
    is reported as too_long / too_short so the caller can regenerate with a
    shorter/longer translation or a different TTS duration target instead
    of chipmunking it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import frame_rms_db

MAX_SPEEDUP = 1.15
MAX_SLOWDOWN = 0.93          # stretch factor < 1 = slower
BORROW_LIMIT = 0.6           # max seconds a line may overrun its original end
GAP_BEFORE_NEXT = 0.10       # keep at least this much silence before the next line


@dataclass
class FitResult:
    audio: np.ndarray
    stretch: float           # applied speed factor (>1 faster)
    verdict: str             # ok | too_long | too_short
    natural_dur: float
    final_dur: float


def trim_silence(x: np.ndarray, sr: int, thresh_below_peak_db: float = 45.0, pad: float = 0.03) -> np.ndarray:
    db = frame_rms_db(x, sr, win=0.01)
    if db.max() < -90:
        return x[:0]
    voiced = np.where(db >= db.max() - thresh_below_peak_db)[0]
    hop = int(0.01 * sr)
    a = max(0, voiced[0] * hop - int(pad * sr))
    b = min(len(x), (voiced[-1] + 1) * hop + int(pad * sr))
    return x[a:b]


def slot_max(start: float, end: float, next_start: float | None, clip_end: float) -> float:
    """Longest duration a line starting at `start` may occupy."""
    limit = end + BORROW_LIMIT
    hard = (next_start if next_start is not None else clip_end) - GAP_BEFORE_NEXT
    return max(end - start, min(limit, hard) - start)


def stretch(x: np.ndarray, sr: int, factor: float) -> np.ndarray:
    """Time-stretch without changing pitch. factor > 1 = faster/shorter."""
    if abs(factor - 1.0) < 0.01:
        return x
    import pedalboard  # lazy: heavy import

    flat = x.ndim == 1
    x2 = x[:, None] if flat else x
    y = pedalboard.time_stretch(np.ascontiguousarray(x2.T), sr, stretch_factor=float(factor),
                                high_quality=True, preserve_formants=True)
    y = np.ascontiguousarray(y.T).astype("float32")
    return y[:, 0] if flat else y


def fit(x: np.ndarray, sr: int, target: float, max_dur: float) -> FitResult:
    """Fit audio `x` to a slot whose original length is `target` seconds and
    which may stretch to `max_dur` seconds."""
    x = trim_silence(x, sr)
    d = len(x) / sr
    if d == 0:
        return FitResult(x, 1.0, "too_short", 0.0, 0.0)
    if max_dur <= 0 or target <= 0:              # degenerate slot: nothing sensible fits
        return FitResult(x, 1.0, "too_long", d, d)

    factor, verdict = 1.0, "ok"
    if d > max_dur:
        need = d / max_dur
        if need <= MAX_SPEEDUP:
            factor = need
        else:
            factor, verdict = MAX_SPEEDUP, "too_long"
    elif d < 0.7 * target:
        # Much shorter than the original: slow down a little, flag if still short.
        factor = max(MAX_SLOWDOWN, d / (0.85 * target))
        if d / factor < 0.6 * target:
            verdict = "too_short"

    y = stretch(x, sr, factor)
    return FitResult(y, factor, verdict, d, len(y) / sr)
