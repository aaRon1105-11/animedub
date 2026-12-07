"""Find opening/ending songs (and other sung inserts) from the separated stems.

The hallucination guard in asr.py only catches songs whose lyrics come out
as garbage. Cleanly transcribed lyrics pass it, and would then be "dubbed".
The stems give a better signal than the text: in a song the backing track
is continuous and about as loud as the voice, while under dialogue the
background music is patchy or sits 10-25 dB below the voices.

Measured on Dark Summoner ep 10 (5 s windows), music level minus voice level:
  opening / ending song   -4 ... +10 dB, music present in 90-100% of frames
  dialogue scenes        -10 ... -30 dB, or music present in < 70% of frames
"""
from __future__ import annotations

import numpy as np

from . import audio

SR = 16000
HOP = 0.02             # frame size for levels
WIN = 5.0              # decision window
ACTIVE_DB = -40.0      # a frame above this is "present"
MIN_MUSIC_COV = 0.85   # share of music frames present in a song window
MIN_REL_DB = -6.0      # music median level minus voice median level
MIN_VOICE_COV = 0.25   # someone has to be singing
MIN_SONG_SEC = 20.0    # shorter runs are a dramatic BGM swell, not a song
MAX_GAP_WIN = 1        # a song may have one quiet window (a break) inside


def _frame_db(x: np.ndarray, sr: int) -> np.ndarray:
    hop = int(HOP * sr)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, "float32")
    f = x[: n * hop].reshape(n, hop).astype("float64")
    return (10 * np.log10(np.mean(f * f, axis=1) + 1e-12)).astype("float32")


def window_flags(vocals: np.ndarray, music: np.ndarray, sr: int) -> np.ndarray:
    """One bool per WIN-second window: does it look like a song?"""
    vd, md = _frame_db(vocals, sr), _frame_db(music, sr)
    per = int(round(WIN / HOP))
    n = min(len(vd), len(md)) // per
    out = np.zeros(n, bool)
    for i in range(n):
        v, m = vd[i * per:(i + 1) * per], md[i * per:(i + 1) * per]
        va = v > ACTIVE_DB
        if va.mean() < MIN_VOICE_COV or (m > ACTIVE_DB).mean() < MIN_MUSIC_COV:
            continue
        out[i] = float(np.median(m)) - float(np.median(v[va])) >= MIN_REL_DB
    return out


def spans_from_flags(flags: np.ndarray) -> list[tuple[float, float]]:
    """Runs of song windows (bridging MAX_GAP_WIN quiet windows) that last
    at least MIN_SONG_SEC, as (start, end) seconds."""
    spans: list[list[int]] = []
    for i, f in enumerate(flags):
        if not f:
            continue
        if spans and i - spans[-1][1] <= MAX_GAP_WIN + 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return [(a * WIN, (b + 1) * WIN) for a, b in spans if (b + 1 - a) * WIN >= MIN_SONG_SEC]


def song_spans(vocals_path, music_path) -> list[tuple[float, float]]:
    v, _ = audio.read(vocals_path, sr=SR, channels=1)
    m, _ = audio.read(music_path, sr=SR, channels=1)
    return spans_from_flags(window_flags(v.reshape(-1), m.reshape(-1), SR))


def mark_songs(segs, spans: list[tuple[float, float]]) -> int:
    """Mark lines that lie mostly inside a song span as skip. Returns how many."""
    n = 0
    for s in segs:
        dur = max(s.end - s.start, 1e-6)
        inside = sum(max(0.0, min(s.end, b) - max(s.start, a)) for a, b in spans)
        if inside / dur >= 0.5 and s.kind != "skip":
            s.kind = "skip"
            s.notes.append("music: likely song")
            n += 1
    return n
