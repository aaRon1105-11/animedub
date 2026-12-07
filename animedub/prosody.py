"""Stage 3.5: measure how each Japanese line was said (emotion + acoustics).

Combines emotion2vec speech emotion recognition (via animedub.emotion) with
CPU acoustic measurements (active level, pyin F0 range/median, internal pauses,
speaking rate, and vocal-vs-instrumental SNR) and normalises them against each
speaker's own episode baseline so downstream translation and routing can tell
a whisper from a shout or flat delivery from an animated one.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from . import audio
from .manifest import Job, Segment

SR = 16000
EMOTION_KEYS = (
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
)
_PUNCT_RE = re.compile(r"[\s。、！？!?…‥・「」『』（）()〜~ー—\-,.，．]+")
_PAUSE_WIN_SEC = 0.02
_PAUSE_MIN_MS = 200.0
_MIN_F0_DUR_SEC = 0.15
_MIN_VOICED_FRAMES = 5
_MIN_SPEAKER_LINES = 3


def emo_vector_from_probs(probs: dict) -> list[float]:
    """Map the 9-class emotion probabilities to IndexTTS's 8-float emo_vector."""
    def _clamp(key: str) -> float:
        val = probs.get(key, 0.0)
        if val is None:
            return 0.0
        return float(min(1.0, max(0.0, float(val))))

    return [
        _clamp("happy"),      # happy
        _clamp("angry"),      # angry
        _clamp("sad"),        # sad
        _clamp("fearful"),    # afraid
        _clamp("disgusted"),  # disgusted
        0.0,                  # melancholic
        _clamp("surprised"),  # surprised
        _clamp("neutral"),    # calm
    ]


def f0_stats(x: np.ndarray, sr: int = SR) -> tuple[float | None, float | None]:
    """Return (f0_range_st, f0_median_st) from voiced pyin frames, or (None, None)."""
    import librosa

    y = audio.mono(np.asarray(x, dtype=np.float32))
    if len(y) / sr < _MIN_F0_DUR_SEC or len(y) < 1024:
        return None, None
    f0, _, _ = librosa.pyin(y, sr=sr, fmin=70, fmax=600, frame_length=1024)
    valid = f0[np.isfinite(f0) & (f0 > 0)]
    if len(valid) < _MIN_VOICED_FRAMES:
        return None, None
    st = 12.0 * np.log2(valid)
    return float(np.percentile(st, 95) - np.percentile(st, 5)), float(np.median(st))


def detect_internal_pauses(
    x: np.ndarray,
    sr: int = SR,
    level_db: float | None = None,
) -> list[list[int]]:
    """Return [start_ms, end_ms] for >= 200 ms quiet runs strictly inside speech."""
    y = audio.mono(np.asarray(x, dtype=np.float32))
    if len(y) == 0:
        return []
    if level_db is None:
        level_db = audio.active_level_db(y, sr)
    db = audio.frame_rms_db(y, sr, win=_PAUSE_WIN_SEC)
    thresh = max(level_db - 25.0, -60.0)
    voiced = db >= thresh
    if not np.any(voiced):
        return []
    first_voiced = int(np.argmax(voiced))
    last_voiced = int(len(voiced) - 1 - np.argmax(voiced[::-1]))
    if last_voiced <= first_voiced:
        return []

    n = max(1, int(_PAUSE_WIN_SEC * sr))
    frame_ms = (n / sr) * 1000.0
    quiet = ~voiced
    pauses: list[list[int]] = []
    i = first_voiced + 1
    while i <= last_voiced:
        if quiet[i]:
            j = i + 1
            while j <= last_voiced and quiet[j]:
                j += 1
            if (j - i) * frame_ms >= _PAUSE_MIN_MS - 1e-6:
                pauses.append([int(round(i * frame_ms)), int(round(j * frame_ms))])
            i = j
        else:
            i += 1
    return pauses


def speech_rate(ja: str, dur: float, pauses_ms: list[list[int]]) -> float | None:
    """Characters per active second (excluding whitespace, punctuation, pauses)."""
    n = len(_PUNCT_RE.sub("", ja or ""))
    if n == 0:
        return None
    pause_sec = sum((end - start) / 1000.0 for start, end in pauses_ms)
    return float(n / max(0.2, dur - pause_sec))


def vocal_snr_db(voc: np.ndarray, inst: np.ndarray) -> float:
    """Energy SNR (dB) of vocals over instrumental, rounded to 0.1 dB."""
    v = np.asarray(voc, dtype=np.float64).reshape(-1)
    i = np.asarray(inst, dtype=np.float64).reshape(-1)
    v_energy = float(np.sum(v * v))
    i_energy = float(np.sum(i * i))
    return round(float(10.0 * np.log10((v_energy + 1e-12) / (i_energy + 1e-12))), 1)


def classify_intensity(db_delta: float) -> str:
    if db_delta <= -10.0:
        return "whisper"
    if db_delta <= -4.0:
        return "soft"
    if db_delta < 4.0:
        return "normal"
    if db_delta < 9.0:
        return "loud"
    return "shout"


def classify_pitch_energy(f0_range_st: float | None, baseline: float | None) -> str | None:
    if f0_range_st is None or baseline is None or baseline <= 0:
        return None
    ratio = f0_range_st / baseline
    if ratio < 0.6:
        return "flat"
    if ratio < 1.25:
        return "calm"
    if ratio < 1.8:
        return "animated"
    return "strained"


def classify_pace(cps: float | None, baseline: float | None) -> str | None:
    if cps is None or baseline is None or baseline <= 0:
        return None
    ratio = cps / baseline
    if ratio < 0.8:
        return "slow"
    if ratio > 1.25:
        return "fast"
    return "normal"


def _median_finite(values: list[float | None]) -> float | None:
    ok = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.median(ok)) if ok else None


def _round_value(val: Any, decimals: int = 2) -> Any:
    if isinstance(val, float):
        return round(val, decimals)
    if isinstance(val, dict):
        return {k: _round_value(v, decimals) for k, v in val.items()}
    if isinstance(val, list):
        return [_round_value(v, decimals) for v in val]
    return val


def _measure_segment(
    s: Segment,
    voc: np.ndarray,
    inst: np.ndarray,
    emo_res: dict | None,
) -> dict[str, Any]:
    voc_line = audio.slice_sec(voc, SR, s.start, s.end)
    inst_line = audio.slice_sec(inst, SR, s.start, s.end)

    level_db = audio.active_level_db(voc_line, SR)
    f0_range_st, f0_median_st = f0_stats(voc_line, SR)
    pauses_ms = detect_internal_pauses(voc_line, SR, level_db=level_db)
    cps = speech_rate(s.ja, s.dur, pauses_ms)
    snr_db = vocal_snr_db(voc_line, inst_line)

    if emo_res is None:
        emo_probs = None
        top_emotion = None
        emo_prior = None
    else:
        emo_probs = {k: float(emo_res.get(k, 0.0)) for k in EMOTION_KEYS}
        top_emotion = max(EMOTION_KEYS, key=lambda k: emo_probs[k])
        emo_prior = emo_vector_from_probs(emo_probs)

    return {
        "emo_probs": emo_probs,
        "top_emotion": top_emotion,
        "emo_prior": emo_prior,
        "level_db": level_db,
        "f0_range_st": f0_range_st,
        "f0_median_st": f0_median_st,
        "internal_pauses_ms": pauses_ms,
        "chars_per_sec": cps,
        "vocal_snr_db": snr_db,
    }


def run(job: Job) -> None:
    """Measure emotion and acoustic prosody for every speech line and save job."""
    speech = job.speech_segments()
    def done(s: Segment) -> bool:
        # A line whose emotion classification failed is measured again on resume.
        return isinstance(s.prosody, dict) and s.prosody.get("version") == 1             and s.prosody.get("emo_probs") is not None

    need = [s for s in speech if not done(s)]
    raw_by_id: dict[int, dict[str, Any]] = {s.id: s.prosody for s in speech if done(s)}

    if need:
        voc, _ = audio.read(job.path("vocals"), sr=SR, channels=1)
        inst, _ = audio.read(job.path("instrumental"), sr=SR, channels=1)
        voc_1d = voc.reshape(-1)
        inst_1d = inst.reshape(-1)

        wav_paths = []
        prosody_dir = job.wd / "prosody"
        for s in need:
            wav_path = prosody_dir / f"{s.id:04d}.wav"
            audio.write(wav_path, audio.slice_sec(voc_1d, SR, s.start, s.end), SR)
            wav_paths.append(wav_path)

        from . import emotion

        emo_results = emotion.classify(wav_paths)
        for s, emo_res in zip(need, emo_results):
            raw_by_id[s.id] = _measure_segment(s, voc_1d, inst_1d, emo_res)

    # Speaker baselines (fallback to episode median if < 3 lines with a value).
    metrics = ("level_db", "f0_range_st", "chars_per_sec")
    episode_medians = {
        m: _median_finite([raw_by_id[s.id].get(m) for s in speech if s.id in raw_by_id])
        for m in metrics
    }
    speaker_ids = sorted({s.speaker for s in speech if s.speaker is not None})
    baselines: dict[str, dict[str, float | None]] = {}
    for sid in speaker_ids:
        spk_lines = [raw_by_id[s.id] for s in speech if s.speaker == sid and s.id in raw_by_id]
        spk_base: dict[str, float | None] = {}
        for m in metrics:
            vals = [r.get(m) for r in spk_lines if r.get(m) is not None and math.isfinite(float(r.get(m)))]
            if len(vals) >= _MIN_SPEAKER_LINES:
                spk_base[m] = _median_finite(vals)
            else:
                spk_base[m] = episode_medians[m]
        baselines[sid] = spk_base

    for s in need:
        raw = raw_by_id[s.id]
        base = baselines.get(s.speaker, episode_medians) if s.speaker is not None else episode_medians

        base_level = base["level_db"]
        db_delta = (raw["level_db"] - base_level) if base_level is not None else 0.0
        intensity = classify_intensity(db_delta)
        pitch_energy = classify_pitch_energy(raw["f0_range_st"], base["f0_range_st"])
        pace = classify_pace(raw["chars_per_sec"], base["chars_per_sec"])

        prosody = {
            **raw,
            "db_delta": db_delta,
            "intensity": intensity,
            "pitch_energy": pitch_energy,
            "pace": pace,
            "version": 1,
        }
        rounded = _round_value(prosody, 2)
        rounded["vocal_snr_db"] = round(float(raw["vocal_snr_db"]), 1)
        s.prosody = rounded

    snrs = [
        float(s.prosody["vocal_snr_db"])
        for s in speech
        if s.prosody and s.prosody.get("vocal_snr_db") is not None
    ]
    snr_stats = {
        f"p{q}": (round(float(np.percentile(snrs, q)), 1) if snrs else None)
        for q in (10, 25, 50, 75)
    }
    speaker_stats = {
        sid: {m: (round(v, 2) if v is not None else None) for m, v in base.items()}
        for sid, base in baselines.items()
    }
    emo_counts = dict(Counter((s.prosody or {}).get("top_emotion") or "none" for s in speech))

    job.stats["prosody"] = {
        "vocal_snr_db": snr_stats,
        "speakers": speaker_stats,
        "top_emotion_counts": emo_counts,
    }
    print(
        f"[prosody] vocal SNR dB p10 {snr_stats['p10']} p25 {snr_stats['p25']} "
        f"p50 {snr_stats['p50']} p75 {snr_stats['p75']}"
    )
    print(f"[prosody] top emotions: {emo_counts}")
    job.save()
