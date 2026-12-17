"""Engine-free unit tests for animedub.dub using a FakeWorker."""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from animedub import audio, dub, fit, translate
from animedub.manifest import Job, Segment

SR = 48000
TTS_SR = 22050


def _noise(sec: float, sr: int, db: float = -20.0, channels: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = max(1, int(round(sec * sr)))
    x = rng.normal(0.0, 1.0, (n, 1)).astype("float32")
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    x = np.clip(x * ((10 ** (db / 20)) / rms), -0.99, 0.99).astype("float32")
    return np.repeat(x, channels, axis=1)


def _make_vocals(wd: Path, dur: float, spans: list[tuple[float, float, float]]) -> Path:
    voc = np.zeros((int(dur * SR), 2), dtype="float32")
    for i, (st, en, db) in enumerate(spans):
        a, b = int(st * SR), int(en * SR)
        voc[a:b] = _noise((b - a) / SR, SR, db=db, channels=2, seed=100 + i)
    p = wd / "vocals.wav"
    audio.write(p, voc, SR)
    return p


class FakeWorker:
    """Drop-in replacement for TTSWorker writing 22050 Hz mono noise."""

    def __init__(
        self,
        sec_per_char: float = 0.10,
        level_db: float = -20.0,
        fail_if=None,
        raise_if=None,
    ) -> None:
        self.sec_per_char = sec_per_char
        self.level_db = level_db
        self.fail_if = fail_if
        self.raise_if = raise_if
        self.calls: list[dict] = []

    def synth(
        self,
        text: str,
        spk,
        out,
        emo=None,
        emo_alpha: float = 1.0,
        duration_factor: float = 1.0,
        lang: str = "EN",
        timeout: float = 300,
    ) -> dict:
        call = {
            "text": text,
            "spk": str(spk),
            "out": str(out),
            "emo": None if emo is None else str(emo),
            "emo_alpha": emo_alpha,
            "duration_factor": duration_factor,
            "lang": lang,
            "timeout": timeout,
        }
        self.calls.append(call)
        req_id = uuid.uuid4().hex

        if self.raise_if is not None:
            exc = self.raise_if(call)
            if exc is not None:
                raise exc

        if self.fail_if is not None:
            err = self.fail_if(call)
            if err is not None:
                return {"id": req_id, "ok": False, "out": str(out), "sec": 0.0, "wall": 0.01, "error": err}

        sec = max(0.05, len(text) * self.sec_per_char * duration_factor)
        wav = _noise(sec, TTS_SR, db=self.level_db, channels=1, seed=len(self.calls))[:, 0]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), wav, TTS_SR, subtype="PCM_24")
        return {"id": req_id, "ok": True, "out": str(out), "sec": sec, "wall": 0.01, "error": None}


def test_normal_line_fitted_48k_and_level_matched(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 3.0, [(0.5, 2.0, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[Segment(id=0, start=0.5, end=2.0, kind="speech", ja="待ってよ", en="Wait up, Iruma!")],
    )
    w = FakeWorker(sec_per_char=0.10, level_db=-24.0)
    counts = dub.run(job, w)

    seg = job.segments[0]
    assert counts["fitted"] == 1
    assert seg.status == "fitted"
    assert seg.fitted_path and Path(seg.fitted_path).is_file()
    assert sf.info(seg.fitted_path).samplerate == 48000

    fitted, _ = audio.read(seg.fitted_path, sr=None)
    voc, _ = audio.read(voc_path, sr=SR, channels=1)
    orig_line = audio.slice_sec(voc, SR, seg.start, seg.end)
    assert abs(audio.active_level_db(fitted, SR) - audio.active_level_db(orig_line, SR)) <= 1.0


def test_whisper_vs_shout_levels_followed(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 4.0, [(0.2, 1.4, -35.0), (2.0, 3.2, -8.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[
            Segment(id=0, start=0.2, end=1.4, kind="speech", ja="ひそひそ", en="Keep it down"),
            Segment(id=1, start=2.0, end=3.2, kind="speech", ja="うおおお", en="Watch out!!"),
        ],
    )
    w = FakeWorker(sec_per_char=0.10, level_db=-20.0)
    counts = dub.run(job, w)
    assert counts["fitted"] == 2

    whisper, _ = audio.read(job.segments[0].fitted_path, sr=SR)
    shout, _ = audio.read(job.segments[1].fitted_path, sr=SR)
    w_db = audio.active_level_db(whisper, SR)
    s_db = audio.active_level_db(shout, SR)
    assert abs(w_db - (-35.0)) <= 1.5
    assert abs(s_db - (-8.0)) <= 1.5
    assert abs((s_db - w_db) - 27.0) <= 2.0


def test_too_long_first_take_retakes_clamped_at_min_df_with_note(tmp_path, monkeypatch):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 3.0, [(0.5, 1.5, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[Segment(id=0, start=0.5, end=1.5, kind="speech", ja="長い台詞", en="A" * 22)],
    )
    monkeypatch.setattr(translate, "shorten", lambda *a, **kw: None)
    # 2.2s first take vs max_dur 1.6s -> want/d = 0.73 -> MIN_DF (0.80); at 0.80 it would be
    # 1.76s <= 1.6*1.15, so the retake is worth making (not skipped as hopeless)
    w = FakeWorker(sec_per_char=0.10)
    dub.run(job, w)

    assert len(w.calls) >= 2
    assert w.calls[0]["duration_factor"] == pytest.approx(1.0)
    assert w.calls[1]["duration_factor"] == pytest.approx(dub.MIN_DF)
    assert f"duration_factor {dub.MIN_DF:.2f}" in job.segments[0].notes


def test_still_too_long_calls_shorten_once_then_needs_review_with_fitted_path(tmp_path, monkeypatch):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 3.0, [(0.5, 1.5, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[Segment(id=0, start=0.5, end=1.5, kind="speech", ja="長い台詞", en="A" * 40)],
    )

    shorten_calls = []

    def fake_shorten(j, seg_ids, ratio_needed, context="", glossary="", model="sonnet"):
        shorten_calls.append({"seg_ids": list(seg_ids), "ratio_needed": dict(ratio_needed)})
        for s in j.speech_segments():
            if s.id in seg_ids:
                s.en = "B" * 25  # 25 * 0.12 * 0.80 = 2.4s, still > 1.6 * 1.15 = 1.84s
                s.status = "translated"

    monkeypatch.setattr(translate, "shorten", fake_shorten)
    w = FakeWorker(sec_per_char=0.12)
    counts = dub.run(job, w)

    assert len(shorten_calls) == 1
    assert shorten_calls[0]["seg_ids"] == [0]
    assert shorten_calls[0]["ratio_needed"][0] > 1.0
    assert any(c["text"] == "B" * 25 for c in w.calls)
    assert counts["shortened"] == 1
    assert counts["needs_review"] == 1
    seg = job.segments[0]
    assert seg.status == "needs_review"
    assert seg.fitted_path and Path(seg.fitted_path).is_file()


def test_too_short_take_retakes_with_df_gt_1_within_max_df(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 5.0, [(0.5, 3.5, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=5.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[Segment(id=0, start=0.5, end=3.5, kind="speech", ja="えっとね", en="A" * 12)],
    )
    w = FakeWorker(sec_per_char=0.10)  # 1.2s < 0.6 * 3.0 = 1.8s
    dub.run(job, w)

    assert len(w.calls) == 2
    df2 = w.calls[1]["duration_factor"]
    assert 1.0 < df2 <= dub.MAX_DF
    assert f"duration_factor {df2:.2f}" in job.segments[0].notes


def test_tts_failure_and_timeout_mark_needs_review_with_no_fitted_path(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 4.0, [(0.2, 1.2, -18.0), (2.0, 3.0, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="一つ目", en="First line"),
            Segment(id=1, start=2.0, end=3.0, kind="speech", ja="二つ目", en="Second line"),
        ],
    )
    w = FakeWorker(
        fail_if=lambda c: "OOM" if c["text"] == "First line" else None,
        raise_if=lambda c: TimeoutError("worker hung") if c["text"] == "Second line" else None,
    )
    counts = dub.run(job, w)

    assert counts["failed"] == 2
    assert counts["fitted"] == 0
    for seg in job.segments:
        assert seg.status == "needs_review"
        assert seg.fitted_path is None
    assert any("tts failed: OOM" in n for n in job.segments[0].notes)
    assert any("tts failed: worker hung" in n for n in job.segments[1].notes)


def test_tts_runtime_error_marks_failed_instead_of_aborting(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 3.0, [(0.2, 1.2, -18.0), (1.6, 2.6, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="一", en="Crash line"),
            Segment(id=1, start=1.6, end=2.6, kind="speech", ja="二", en="Good line"),
        ],
    )
    w = FakeWorker(
        raise_if=lambda c: RuntimeError("worker exited (code 1)") if c["text"] == "Crash line" else None,
    )
    counts = dub.run(job, w)
    assert counts["failed"] == 1
    assert counts["fitted"] == 1
    assert job.segments[0].status == "needs_review"
    assert job.segments[0].fitted_path is None
    assert job.segments[1].status == "fitted"


def test_resumability_skips_fitted_lines_on_second_run(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 4.0, [(0.2, 1.2, -18.0), (2.0, 3.0, -18.0)])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="一", en="First line"),
            Segment(id=1, start=2.0, end=3.0, kind="speech", ja="二", en="Second line"),
        ],
    )
    w1 = FakeWorker(fail_if=lambda c: "temp error" if c["text"] == "Second line" else None)
    c1 = dub.run(job, w1)
    assert c1["fitted"] == 1 and c1["failed"] == 1

    reloaded = Job.load(wd)
    w2 = FakeWorker()
    c2 = dub.run(reloaded, w2)
    assert c2["fitted"] == 2 and c2["failed"] == 0
    assert [c["text"] for c in w2.calls] == ["Second line"]

    w3 = FakeWorker()
    c3 = dub.run(Job.load(wd), w3)
    assert c3["fitted"] == 2
    assert w3.calls == []


def test_slots_respects_next_nonskip_ignores_skip_and_bounds_last_by_clip_end(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 10.0, [])
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=10.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        segments=[
            Segment(id=0, start=0.5, end=1.5, kind="speech"),
            Segment(id=1, start=1.6, end=1.9, kind="skip"),        # must be ignored
            Segment(id=2, start=2.0, end=2.5, kind="nonverbal"),   # blocks id=0 at 2.0 - GAP
            Segment(id=3, start=2.6, end=3.6, kind="speech"),
            Segment(id=4, start=3.9, end=4.5, kind="speech"),      # plenty of room -> BORROW_LIMIT
            Segment(id=5, start=9.0, end=9.7, kind="speech"),      # bounded by 10.0 - GAP
        ],
    )
    s = dub.slots(job)
    assert s[0] == pytest.approx(2.0 - fit.GAP_BEFORE_NEXT - 0.5)
    assert s[3] == pytest.approx(3.9 - fit.GAP_BEFORE_NEXT - 2.6)
    assert s[4] == pytest.approx(0.6 + fit.BORROW_LIMIT)
    assert s[5] == pytest.approx(10.0 - fit.GAP_BEFORE_NEXT - 9.0)


def test_speaker_ref_falls_back_to_emotion_ref(tmp_path):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 5.0, [(0.2, 1.2, -18.0), (1.8, 2.8, -18.0), (3.4, 4.4, -18.0)])
    ref_s1 = wd / "speakers" / "S1.wav"
    ref_s1.parent.mkdir(parents=True)
    audio.write(ref_s1, _noise(1.0, SR, db=-18.0, channels=1), SR)

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=5.0, workdir=str(wd),
        paths={"vocals": str(voc_path)},
        speakers={
            "S0": {"name": "S0", "ref": str(wd / "speakers" / "missing.wav")},
            "S1": {"name": "S1", "ref": str(ref_s1)},
        },
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", speaker="S0", ja="一", en="Line zero!"),
            Segment(id=1, start=1.8, end=2.8, kind="speech", speaker=None, ja="二", en="Line one!!"),
            Segment(id=2, start=3.4, end=4.4, kind="speech", speaker="S1", ja="三", en="Line two!!"),
        ],
    )
    w = FakeWorker(sec_per_char=0.10)
    dub.run(job, w)

    assert len(w.calls) == 3
    assert w.calls[0]["spk"] == w.calls[0]["emo"]
    assert w.calls[1]["spk"] == w.calls[1]["emo"]
    assert w.calls[2]["spk"] == str(ref_s1)
    assert w.calls[2]["spk"] != w.calls[2]["emo"]


def test_predict_df_uses_speaker_pace_only_with_history():
    s = Segment(id=0, start=0.0, end=1.0, kind="speech", ja="あ", en="one two three four five six seven eight", speaker="S0")
    syl = translate.count_syllables(s.en)
    assert dub.predict_df(s, 1.2, {}) == 1.0                       # no history: old behaviour
    assert dub.predict_df(s, 1.2, {"S0": [3.0, 3.0]}) == 1.0        # too little history
    slow = {"S0": [syl / 3.0] * 3}                                  # this text would take 3.0 s
    assert dub.predict_df(s, 2.0, slow) == pytest.approx(max(dub.MIN_DF, 2.0 / 3.0))
    fast = {"S0": [syl / 1.0] * 3}                                  # 1.0 s: fits, no change
    assert dub.predict_df(s, 2.0, fast) == 1.0


def test_hopeless_take_skips_retake_when_it_can_be_shortened(tmp_path, monkeypatch):
    wd = tmp_path / "job"
    wd.mkdir()
    voc_path = _make_vocals(wd, 3.0, [(0.5, 1.5, -18.0)])
    job = Job(source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
              paths={"vocals": str(voc_path)},
              segments=[Segment(id=0, start=0.5, end=1.5, kind="speech", ja="長い台詞", en="A" * 30)])

    def fake_shorten(job, ids, ratios, **kw):
        for s in job.segments:
            if s.id in ids:
                s.en = "A" * 12
        return set(ids)

    monkeypatch.setattr(translate, "shorten", fake_shorten)
    w = FakeWorker(sec_per_char=0.10)   # 3.0 s: too long even at MIN_DF (2.4 > 1.84)
    dub.run(job, w)
    # take 1 (hopeless, no retake) -> shorten -> take 2 of the new text, which fits
    assert [c["text"] for c in w.calls] == ["A" * 30, "A" * 12]
    assert any("retake skipped" in n for n in job.segments[0].notes)
