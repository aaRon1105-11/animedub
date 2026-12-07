"""Edge-case tests covering all scenarios from BRIEF.md step 3 (CPU-only)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from animedub import asr, audio, dub, fit, levels, manifest, mix, segment, speakers, translate
from animedub.manifest import Job, Segment

SR = 48000


def _tone(sec: float, db: float = -20.0, f: float = 220.0, ch: int = 1) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    x = (10 ** (db / 20)) * np.sqrt(2) * np.sin(2 * np.pi * f * t)
    return np.repeat(x[:, None], ch, axis=1).astype("float32")


def test_edge_clip_with_no_speech(tmp_path, monkeypatch):
    """Clip with no speech: empty segments, no speakers, mix preserves original audio."""
    wd = tmp_path / "nospeech"
    wd.mkdir()
    inst = _tone(2.0, db=-26.0, ch=2)
    voc = np.zeros((2 * SR, 2), "float32")
    audio.write(wd / "clip.wav", inst, SR)
    audio.write(wd / "instrumental.wav", inst, SR)
    audio.write(wd / "vocals.wav", voc, SR)

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=2.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
    )
    assert segment.vad_regions(str(wd / "vocals.wav")) == []
    monkeypatch.setattr(speakers, "load_model", lambda device="cpu": None)
    speakers.assign(job)
    assert job.speakers == {}

    class UnusedWorker:
        def synth(self, *a, **kw):
            raise AssertionError("should not be called")

    dub.translate_stage(job)
    counts = dub.run(job, UnusedWorker())
    assert counts == {"fitted": 0, "needs_review": 0, "failed": 0, "shortened": 0, "candidates": 0}
    out_wav = mix.render(job)
    assert out_wav.exists()
    out, _ = audio.read(out_wav, sr=SR)
    assert len(out) == 2 * SR


def test_edge_clip_only_song(tmp_path, monkeypatch):
    """Clip that is only song: ASR guard skips all lines, mix preserves 100% of original vocal stem."""
    wd = tmp_path / "song"
    wd.mkdir()
    inst = _tone(6.0, db=-18.0, f=330.0, ch=2)
    voc = _tone(6.0, db=-14.0, f=440.0, ch=2)
    audio.write(wd / "clip.wav", inst + voc, SR)
    audio.write(wd / "instrumental.wav", inst, SR)
    audio.write(wd / "vocals.wav", voc, SR)

    song_lines = [
        "グッドウウゥゥフゥフゥフゥフゥフゥフゥ…",
        "…アスタローなど、マスター・イルマス・ア・ア・ア・ア…",
        "…ディテクションウォディングラセス。ウィーズ、ノーワンもノートサス",
        "あぁ",
    ]
    regions = [(0.2, 1.5), (1.7, 3.0), (3.2, 4.5), (4.7, 5.5)]
    segs = segment.build_segments(regions, song_lines)
    reasons = [asr.hallucination_reason(t, e - s) for (s, e), t in zip(regions, song_lines)]
    asr.apply_guard(segs, reasons)
    assert all(s.kind == "skip" for s in segs)

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=6.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
        segments=segs,
    )
    monkeypatch.setattr(speakers, "load_model", lambda device="cpu": None)
    speakers.assign(job)
    assert job.speakers == {}

    class UnusedWorker:
        def synth(self, *a, **kw):
            raise AssertionError("song must not be synthesized")

    counts = dub.run(job, UnusedWorker())
    assert counts["fitted"] == 0
    out_wav = mix.render(job)
    out, _ = audio.read(out_wav, sr=SR)
    # Vocal stem was never muted: correlation with original clip must be ~1.0
    corr = float(np.corrcoef(audio.mono(out), audio.mono(inst + voc))[0, 1])
    assert corr > 0.99


def test_edge_0_3s_line(tmp_path):
    """A 0.3s line survives segment.merge, fits cleanly, and passes levels.match."""
    regions = segment.merge([(1.0, 1.3)])
    assert regions == [(1.0, 1.3)]
    segs = segment.build_segments(regions, ["待て"])
    assert segs[0].kind == "speech"

    wd = tmp_path / "short"
    wd.mkdir()
    voc = np.zeros((2 * SR, 1), "float32")
    voc[int(1.0 * SR):int(1.3 * SR)] = _tone(0.3, db=-16.0)
    audio.write(wd / "vocals.wav", voc, SR)
    audio.write(wd / "instrumental.wav", np.zeros((2 * SR, 2), "float32"), SR)
    audio.write(wd / "clip.wav", np.repeat(voc, 2, axis=1), SR)

    class ShortWorker:
        def synth(self, text, spk, out, **kw):
            audio.write(out, _tone(0.3, db=-22.0), SR)
            return {"ok": True, "out": out, "sec": 0.3, "wall": 0.01, "error": None}

    segs[0].en = "Wait!"
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=2.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
        segments=segs,
    )
    counts = dub.run(job, ShortWorker())
    assert counts["fitted"] == 1
    assert job.segments[0].status == "fitted"


def test_edge_two_lines_50ms_apart(tmp_path):
    """Two lines 50ms apart: merge() collapses short pairs, while unmerged pairs test slot & mix."""
    # Short pair < MAX_LINE is merged by segment.merge
    assert segment.merge([(1.0, 2.0), (2.05, 3.0)]) == [(1.0, 3.0)]

    # Pair > MAX_LINE stays separate: 0.5..9.0 (8.5s) and 9.05..10.0 (nonverbal)
    assert segment.merge([(0.5, 9.0), (9.05, 10.0)]) == [(0.5, 9.0), (9.05, 10.0)]
    wd = tmp_path / "close"
    wd.mkdir()
    voc = np.zeros((11 * SR, 2), "float32")
    voc[int(0.5 * SR):int(9.0 * SR)] = _tone(8.5, db=-18.0, ch=2)
    voc[int(9.05 * SR):int(10.0 * SR)] = _tone(0.95, db=-18.0, f=440.0, ch=2)
    audio.write(wd / "vocals.wav", voc, SR)
    audio.write(wd / "instrumental.wav", np.zeros((11 * SR, 2), "float32"), SR)
    audio.write(wd / "clip.wav", voc, SR)

    class ExactWorker:
        def synth(self, text, spk, out, **kw):
            audio.write(out, _tone(8.5, db=-18.0), SR)
            return {"ok": True, "out": out, "sec": 8.5, "wall": 0.01, "error": None}

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=11.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
        segments=[
            Segment(id=0, start=0.5, end=9.0, kind="speech", ja="長い台詞", en="Long line"),
            Segment(id=1, start=9.05, end=10.0, kind="nonverbal", ja="あっ"),
        ],
    )
    assert dub.slots(job)[0] == pytest.approx(8.5)
    dub.run(job, ExactWorker())
    out_wav = mix.render(job)
    out, _ = audio.read(out_wav, sr=SR)
    # Nonverbal line at 9.05-10.0 should keep its original audio (at least in its body 9.25..9.95)
    assert audio.active_level_db(out[int(9.25 * SR):int(9.95 * SR)], SR) > -25.0


def test_edge_whisper_next_to_shout(tmp_path):
    """A whisper (-36 dBFS) next to a shout (-8 dBFS) preserves relative dynamic contrast."""
    wd = tmp_path / "dyn"
    wd.mkdir()
    voc = np.zeros((4 * SR, 2), "float32")
    voc[int(0.2 * SR):int(1.2 * SR)] = _tone(1.0, db=-36.0, ch=2)
    voc[int(2.0 * SR):int(3.0 * SR)] = _tone(1.0, db=-8.0, ch=2)
    audio.write(wd / "vocals.wav", voc, SR)
    audio.write(wd / "instrumental.wav", np.zeros((4 * SR, 2), "float32"), SR)
    audio.write(wd / "clip.wav", voc, SR)

    class FlatWorker:
        def synth(self, text, spk, out, **kw):
            audio.write(out, _tone(1.0, db=-20.0), SR)
            return {"ok": True, "out": out, "sec": 1.0, "wall": 0.01, "error": None}

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="内緒だよ", en="It's a secret."),
            Segment(id=1, start=2.0, end=3.0, kind="speech", ja="逃げるな", en="Don't run!"),
        ],
    )
    counts = dub.run(job, FlatWorker())
    assert counts["fitted"] == 2
    whisper, _ = audio.read(job.segments[0].fitted_path, sr=SR)
    shout, _ = audio.read(job.segments[1].fitted_path, sr=SR)
    diff = audio.active_level_db(shout, SR) - audio.active_level_db(whisper, SR)
    assert diff == pytest.approx(28.0, abs=2.0)


def test_edge_tts_failure_mid_run(tmp_path):
    """When TTS returns ok=False on line 2 of 3, line 2 keeps original Japanese in mix.render."""
    wd = tmp_path / "midfail"
    wd.mkdir()
    voc = np.zeros((5 * SR, 2), "float32")
    voc[int(0.2 * SR):int(1.2 * SR)] = _tone(1.0, db=-16.0, f=220.0, ch=2)
    voc[int(1.8 * SR):int(2.8 * SR)] = _tone(1.0, db=-16.0, f=440.0, ch=2)
    voc[int(3.4 * SR):int(4.4 * SR)] = _tone(1.0, db=-16.0, f=660.0, ch=2)
    audio.write(wd / "vocals.wav", voc, SR)
    audio.write(wd / "instrumental.wav", np.zeros((5 * SR, 2), "float32"), SR)
    audio.write(wd / "clip.wav", voc, SR)

    class MidFailWorker:
        def __init__(self):
            self.i = 0
        def synth(self, text, spk, out, **kw):
            self.i += 1
            if self.i == 2:
                return {"ok": False, "out": out, "sec": 0.0, "wall": 0.01, "error": "CUDA OOM"}
            audio.write(out, _tone(1.0, db=-20.0, f=880.0), SR)
            return {"ok": True, "out": out, "sec": 1.0, "wall": 0.01, "error": None}

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=5.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="一", en="One"),
            Segment(id=1, start=1.8, end=2.8, kind="speech", ja="二", en="Two"),
            Segment(id=2, start=3.4, end=4.4, kind="speech", ja="三", en="Three"),
        ],
    )
    counts = dub.run(job, MidFailWorker())
    assert counts["fitted"] == 2
    assert counts["failed"] == 1
    assert job.segments[1].status == "needs_review"
    assert job.segments[1].fitted_path is None

    out_wav = mix.render(job)
    out, _ = audio.read(out_wav, sr=SR)
    # Line 1 kept original Japanese audio
    assert audio.active_level_db(out[int(1.9 * SR):int(2.7 * SR)], SR) > -25.0


def test_edge_translation_missing_id(tmp_path, monkeypatch):
    """Translation output missing an id records 'translation missing' and keeps status='new'."""
    wd = tmp_path / "missingid"
    wd.mkdir()
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="待てよ"),
            Segment(id=1, start=1.8, end=2.8, kind="speech", ja="何だ"),
        ],
    )
    monkeypatch.setattr(
        translate, "_call_claude",
        lambda prompt, model: json.dumps([{"id": 0, "en": "Hold on!"}]),
    )
    translate.translate(job, {0: 1.5, 1: 1.5})
    assert job.segments[0].en == "Hold on!"
    assert job.segments[0].status == "translated"
    assert job.segments[1].en == ""
    assert job.segments[1].status == "new"
    assert "translation missing" in job.segments[1].notes


def test_edge_japanese_emoji_and_crlf(tmp_path, monkeypatch):
    """Japanese text containing emoji or CRLF round-trips through manifest, ASR guard, and translate."""
    wd = tmp_path / "emojitest"
    wd.mkdir()
    text = "待てよ！😱\r\n入間くん💢"
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=2.0, workdir=str(wd),
        segments=[Segment(id=0, start=0.2, end=1.8, kind="speech", ja=text)],
    )
    job.save()
    loaded = Job.load(wd)
    assert loaded.segments[0].ja == text
    assert asr.hallucination_reason(text, 1.6) is None

    monkeypatch.setattr(
        translate, "_call_claude",
        lambda prompt, model: json.dumps([{"id": 0, "en": "Wait up, Iruma!"}]),
    )
    translate.translate(loaded, {0: 1.6})
    assert loaded.segments[0].en == "Wait up, Iruma!"


def test_edge_workdir_spaces_and_japanese(tmp_path):
    """Workdir path with spaces and Japanese characters works across manifest, audio I/O, and mix."""
    wd = tmp_path / "anime dub テスト 日本語"
    wd.mkdir()
    voc = _tone(2.0, db=-18.0, ch=2)
    inst = _tone(2.0, db=-28.0, f=330.0, ch=2)
    audio.write(wd / "vocals.wav", voc, SR)
    audio.write(wd / "instrumental.wav", inst, SR)
    audio.write(wd / "clip.wav", voc + inst, SR)

    class OkWorker:
        def synth(self, text, spk, out, **kw):
            audio.write(out, _tone(1.0, db=-20.0), SR)
            return {"ok": True, "out": out, "sec": 1.0, "wall": 0.01, "error": None}

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=2.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "instrumental.wav"), "vocals": str(wd / "vocals.wav")},
        segments=[Segment(id=0, start=0.2, end=1.2, kind="speech", ja="はい", en="Yeah.")],
    )
    job.save()
    loaded = Job.load(wd)
    counts = dub.run(loaded, OkWorker())
    assert counts["fitted"] == 1
    out_wav = mix.render(loaded)
    assert out_wav.exists()
    out, sr = audio.read(out_wav, sr=None)
    assert sr == SR and len(out) == 2 * SR
