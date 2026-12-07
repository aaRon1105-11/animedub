"""Small audio helpers. Arrays are float32 shaped (frames, channels)."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read(path: str | Path, sr: int | None = None, channels: int | None = None) -> tuple[np.ndarray, int]:
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr is not None and file_sr != sr:
        x = resample(x, file_sr, sr)
        file_sr = sr
    if channels is not None:
        x = set_channels(x, channels)
    return x, file_sr


def write(path: str | Path, x: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype="float32"), sr, subtype="PCM_24")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g, axis=0).astype("float32")


def set_channels(x: np.ndarray, n: int) -> np.ndarray:
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == n:
        return x
    mono = x.mean(axis=1, keepdims=True)
    return np.repeat(mono, n, axis=1) if n > 1 else mono


def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def slice_sec(x: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    a = min(len(x), max(0, int(round(start * sr))))
    b = max(a, min(len(x), int(round(end * sr))))   # never a negative index
    return x[a:b]


def frame_rms_db(x: np.ndarray, sr: int, win: float = 0.025) -> np.ndarray:
    """RMS level per frame in dBFS (mono)."""
    m = mono(x)
    n = max(1, int(win * sr))
    if len(m) == 0:
        return np.array([-120.0])
    # Zero-pad the last partial frame instead of dropping it: a short burst at
    # the very end of a clip must still count (trim_silence relies on it).
    frames = np.pad(m, (0, -len(m) % n)).reshape(-1, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def active_level_db(x: np.ndarray, sr: int, gate_below_peak_db: float = 30.0) -> float:
    """Level of the 'voiced' part of a line: mean power of frames within
    `gate_below_peak_db` of the loudest frame. Pauses and breaths between
    words do not drag the number down, so a whisper and a shout of the same
    length compare by how loud the voice actually is."""
    db = frame_rms_db(x, sr)
    if db.size == 0 or db.max() < -90:
        return -120.0
    keep = db[db >= db.max() - gate_below_peak_db]
    power = np.mean(10 ** (keep / 10))
    return float(10 * np.log10(power + 1e-12))


def gain_db(x: np.ndarray, db: float) -> np.ndarray:
    return (x * (10 ** (db / 20))).astype("float32")
