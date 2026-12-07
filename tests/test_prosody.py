"""Synthetic CPU-only tests for animedub.prosody."""
from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import animedub
from animedub import audio, prosody
from animedub.manifest import Job, Segment

SR = prosody.SR


def _tone(sec: float, freq: float = 220.0, db: float = -20.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(round(sec * sr)), dtype=np.float64) / sr
    amp = (10.0 ** (db / 20.0)) * np.sqrt(2.0)
    return (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)


def _silence(sec: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(sec * sr)), dtype=np.float32)


def test_emo_vector_from_probs_mapping_and_clamping():
    probs = {
        "happy": 1.3,
        "angry": 0.25,
        "sad": -0.2,
        "fearful": 0.15,
        "disgusted": 0.05,
        "surprised": 0.4,
        "neutral": 0.6,
        "other": 0.99,
        "unknown": 0.88,
    }
    vec = prosody.emo_vector_from_probs(probs)
    assert vec == [1.0, 0.25, 0.0, 0.15, 0.05, 0.0, 0.4, 0.6]


def test_intensity_buckets():
    cases = [
        (-15.0, "whisper"),
        (-10.0, "whisper"),
        (-9.9, "soft"),
        (-4.0, "soft"),
        (-3.9, "normal"),
        (0.0, "normal"),
        (3.9, "normal"),
        (4.0, "loud"),
        (8.9, "loud"),
        (9.0, "shout"),
        (14.0, "shout"),
    ]
    for delta, expected in cases:
        assert prosody.classify_intensity(delta) == expected


def test_pitch_energy_and_pace_buckets_and_speech_rate():
    assert prosody.classify_pitch_energy(None, 5.0) is None
    assert prosody.classify_pitch_energy(2.0, 5.0) == "flat"
    assert prosody.classify_pitch_energy(5.0, 5.0) == "calm"
    assert prosody.classify_pitch_energy(7.5, 5.0) == "animated"
    assert prosody.classify_pitch_energy(10.0, 5.0) == "strained"

    assert prosody.classify_pace(None, 6.0) is None
    assert prosody.classify_pace(4.0, 6.0) == "slow"
    assert prosody.classify_pace(6.0, 6.0) == "normal"
    assert prosody.classify_pace(8.0, 6.0) == "fast"

    assert prosody.speech_rate("…！？「」", 1.0, []) is None
    # "あいうえお" = 5 chars after stripping punctuation & spaces; 1.2s - 0.2s pause = 1.0s
    rate = prosody.speech_rate("あ、いう えお！？", 1.2, [[400, 600]])
    assert rate == pytest.approx(5.0, abs=1e-6)


def test_pause_detector():
    # 500 ms tone + 300 ms internal gap + 500 ms tone -> one pause near [500, 800]
    with_300ms_gap = np.concatenate([_tone(0.5), _silence(0.3), _tone(0.5)])
    pauses = prosody.detect_internal_pauses(with_300ms_gap, SR)
    assert len(pauses) == 1
    assert abs(pauses[0][0] - 500) <= 40
    assert abs(pauses[0][1] - 800) <= 40

    # 100 ms internal gap -> none (< 200 ms)
    with_100ms_gap = np.concatenate([_tone(0.5), _silence(0.1), _tone(0.5)])
    assert prosody.detect_internal_pauses(with_100ms_gap, SR) == []

    # Leading and trailing silence -> none
    with_outer_silence = np.concatenate([_silence(0.5), _tone(0.6), _silence(0.5)])
    assert prosody.detect_internal_pauses(with_outer_silence, SR) == []


def test_f0_range_pure_tone_and_glide():
    pure = _tone(1.0, freq=220.0)
    rng, med = prosody.f0_stats(pure, SR)
    assert rng is not None and med is not None
    assert rng < 0.5
    assert abs(med - 12.0 * math.log2(220.0)) < 0.5

    # Exponential glide 200 -> 400 Hz over 1.0 s (12 semitones span)
    t = np.arange(SR, dtype=np.float64) / SR
    phase = 2.0 * math.pi * 200.0 * (2.0 ** t - 1.0) / math.log(2.0)
    glide = (0.1 * np.sin(phase)).astype(np.float32)
    g_rng, _ = prosody.f0_stats(glide, SR)
    assert g_rng is not None
    assert abs(g_rng - 12.0) <= 1.5

    # Short line (< 0.15 s) -> None
    assert prosody.f0_stats(_tone(0.10, freq=220.0), SR) == (None, None)


def test_vocal_snr_db():
    inst = _tone(1.0, freq=150.0, db=-30.0)
    voc = 10.0 * inst
    assert prosody.vocal_snr_db(voc, inst) == pytest.approx(20.0, abs=0.1)


def test_run_end_to_end_and_resumable(tmp_path, monkeypatch, capsys):
    # Build 6.0 s of synthetic vocals and instrumental at 16 kHz.
    # Line 0 (0.0..1.5, S0): normal tone
    # Line 1 (2.0..3.5, S0): louder tone (+10 dB over line 0)
    # Line 2 (4.0..5.2, S1): softer tone with 300 ms internal pause
    # Line 3 (5.3..5.8, S1, skip): ignored
    voc = np.zeros(int(6.0 * SR), dtype=np.float32)
    voc[0 : int(1.5 * SR)] = _tone(1.5, freq=220.0, db=-20.0)
    voc[int(2.0 * SR) : int(3.5 * SR)] = _tone(1.5, freq=260.0, db=-10.0)
    line2 = np.concatenate([_tone(0.4, freq=180.0, db=-26.0), _silence(0.3), _tone(0.5, freq=180.0, db=-26.0)])
    voc[int(4.0 * SR) : int(5.2 * SR)] = line2

    inst = _tone(6.0, freq=110.0, db=-35.0)
    voc_path = tmp_path / "vocals.wav"
    inst_path = tmp_path / "instrumental.wav"
    audio.write(voc_path, voc[:, None], SR)
    audio.write(inst_path, inst[:, None], SR)

    job = Job(
        source="dummy.mp4",
        clip_start=0.0,
        clip_dur=6.0,
        workdir=str(tmp_path),
        paths={"vocals": str(voc_path), "instrumental": str(inst_path)},
        segments=[
            Segment(id=0, start=0.0, end=1.5, kind="speech", speaker="S0", ja="こんにちは！"),
            Segment(id=1, start=2.0, end=3.5, kind="speech", speaker="S0", ja="やめてよ！"),
            Segment(id=2, start=4.0, end=5.2, kind="speech", speaker="S1", ja="えっと…そうかな"),
            Segment(id=3, start=5.3, end=5.8, kind="skip", speaker=None, ja="あ"),
        ],
    )
    job.save()

    calls: list[list[str]] = []

    def fake_classify(wavs):
        calls.append([str(w) for w in wavs])
        return [
            {
                "angry": 0.05, "disgusted": 0.0, "fearful": 0.0, "happy": 0.80,
                "neutral": 0.10, "other": 0.02, "sad": 0.01, "surprised": 0.02, "unknown": 0.0,
            },
            {
                "angry": 0.70, "disgusted": 0.05, "fearful": 0.05, "happy": 0.0,
                "neutral": 0.10, "other": 0.05, "sad": 0.0, "surprised": 0.05, "unknown": 0.0,
            },
            None,  # simulate one failed file
        ]

    fake_emotion = SimpleNamespace(classify=fake_classify)
    monkeypatch.setitem(sys.modules, "animedub.emotion", fake_emotion)
    monkeypatch.setattr(animedub, "emotion", fake_emotion, raising=False)

    prosody.run(job)
    out = capsys.readouterr().out
    assert "[prosody] vocal SNR dB" in out

    assert len(calls) == 1
    assert len(calls[0]) == 3
    for i, p in enumerate(calls[0]):
        assert p.endswith(f"{i:04d}.wav")
        assert (tmp_path / "prosody" / f"{i:04d}.wav").is_file()

    # Speech lines populated; skip line untouched.
    assert job.segments[3].prosody is None
    p0, p1, p2 = job.segments[0].prosody, job.segments[1].prosody, job.segments[2].prosody
    assert p0["version"] == 1
    assert p0["top_emotion"] == "happy"
    assert len(p0["emo_prior"]) == 8
    assert p1["top_emotion"] == "angry"
    assert p2["emo_probs"] is None and p2["top_emotion"] is None and p2["emo_prior"] is None
    assert len(p2["internal_pauses_ms"]) == 1

    # Stats populated
    st = job.stats["prosody"]
    assert set(st["vocal_snr_db"]) == {"p10", "p25", "p50", "p75"}
    assert set(st["speakers"]) == {"S0", "S1"}
    assert st["top_emotion_counts"] == {"happy": 1, "angry": 1, "none": 1}

    # Resumable: a second run re-classifies only the line whose emotion failed
    neutral = {"angry": 0.0, "disgusted": 0.0, "fearful": 0.0, "happy": 0.0, "neutral": 0.9,
               "other": 0.05, "sad": 0.05, "surprised": 0.0, "unknown": 0.0}

    def retry_classify(wavs):
        calls.append([str(w) for w in wavs])
        return [neutral for _ in wavs]

    fake_emotion.classify = retry_classify
    reloaded = Job.load(tmp_path)
    prosody.run(reloaded)
    assert len(calls) == 2 and len(calls[1]) == 1 and calls[1][0].endswith("0002.wav")
    assert reloaded.segments[2].prosody["top_emotion"] == "neutral"
    assert reloaded.segments[0].prosody == p0
    # ... and a third run has nothing left to classify
    again = Job.load(tmp_path)
    prosody.run(again)
    assert len(calls) == 2
    assert again.stats["prosody"] == reloaded.stats["prosody"]
