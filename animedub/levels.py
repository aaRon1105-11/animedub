"""Make each dubbed line as loud as the Japanese line it replaces, and follow
its rough dynamic shape (e.g. a line that starts quiet and ends in a shout).

Two steps, both bounded so a bad reference cannot blow a line up:
  1. overall gain so the voiced level of the dub equals the original's;
  2. a smooth gain curve over N equal parts of the line that copies how the
     original's level rises and falls (clamped to +/- SHAPE_MAX_DB).
The syllables of the two languages do not line up, so only the coarse shape
is copied, never the fine envelope.
"""
from __future__ import annotations

import numpy as np

from .audio import active_level_db, gain_db

MAX_GAIN_DB = 18.0
SHAPE_PARTS = 4
SHAPE_MAX_DB = 6.0


def _part_levels(x: np.ndarray, sr: int, parts: int) -> np.ndarray:
    edges = np.linspace(0, len(x), parts + 1).astype(int)
    return np.array([active_level_db(x[a:b], sr) if b - a > sr * 0.05 else -120.0
                     for a, b in zip(edges[:-1], edges[1:])])


def match(dub: np.ndarray, ref: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Return (level-matched dub, overall gain applied in dB).
    Both arrays are (frames, channels); 1-D input is treated as mono."""
    if dub.ndim == 1:
        dub = dub[:, None]
    ref_db, dub_db = active_level_db(ref, sr), active_level_db(dub, sr)
    if ref_db < -80 or dub_db < -80:
        return dub, 0.0
    g = float(np.clip(ref_db - dub_db, -MAX_GAIN_DB, MAX_GAIN_DB))
    out = gain_db(dub, g)

    ref_parts = _part_levels(ref, sr, SHAPE_PARTS)
    dub_parts = _part_levels(out, sr, SHAPE_PARTS)
    valid = (ref_parts > -80) & (dub_parts > -80)
    if valid.sum() >= 2:
        # Shape = how far each part sits from that line's own average.
        ref_shape = ref_parts - ref_parts[valid].mean()
        dub_shape = dub_parts - dub_parts[valid].mean()
        delta = np.where(valid, np.clip(ref_shape - dub_shape, -SHAPE_MAX_DB, SHAPE_MAX_DB), 0.0)
        centers = (np.arange(SHAPE_PARTS) + 0.5) / SHAPE_PARTS * len(out)
        curve_db = np.interp(np.arange(len(out)), centers, delta)
        out = (out * (10 ** (curve_db / 20))[:, None]).astype("float32")
        # The shape curve is relative to an unweighted mean of the parts, so it
        # can move the overall level (a line with one quiet part lifts the
        # loud ones). Re-lock the voiced level to the reference afterwards.
        trim = float(np.clip(ref_db - active_level_db(out, sr), -MAX_GAIN_DB - g, MAX_GAIN_DB - g))
        out = gain_db(out, trim)
        g += trim
    return out, g
