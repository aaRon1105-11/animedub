"""Tests for animedub CLI (`run`, `status`, `stage`) without GPU/models/Claude."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import animedub
from animedub import asr, cli, dub, mix, separate, speakers, tts
from animedub.manifest import Job, Segment


@pytest.fixture
def mock_tools(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"C:/fake/{name}.exe")


def _install_fake_stages(monkeypatch, calls: list[tuple[str, object]]):
    def fake_prepare(job: Job):
        calls.append(("prepare", job.workdir))
        job.wd.mkdir(parents=True, exist_ok=True)
        for k, fn in (("clip", "clip.wav"), ("vocals", "vocals.wav"), ("instrumental", "instrumental.wav")):
            p = job.wd / fn
            p.write_bytes(b"RIFF")
            job.paths[k] = str(p)
        job.save()

    def fake_asr(job: Job):
        calls.append(("asr", job.workdir))
        job.segments = [
            Segment(id=0, start=0.5, end=2.0, kind="speech", ja="待ってよ！"),
            Segment(id=1, start=2.5, end=3.0, kind="nonverbal", ja="っ！"),
        ]
        job.save()

    def fake_speakers(job: Job, threshold=0.7, device="cpu"):
        calls.append(("speakers", (threshold, device)))
        ref = job.wd / "speakers" / "S0.wav"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b"RIFF")
        job.speakers = {"S0": {"name": "S0", "ref": str(ref), "lines": 2, "seconds": 2.0}}
        for s in job.segments:
            s.speaker = "S0"
        job.save()

    def fake_translate_stage(job: Job, context="", glossary="", model="sonnet"):
        calls.append(("translate", (context, glossary, model)))
        for s in job.speech_segments():
            s.en = "Hold on!"
            s.status = "translated"
        job.save()

    class FakeTTSWorker:
        def __enter__(self):
            calls.append(("tts_enter", None))
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("tts_exit", None))

    def fake_dub_run(job: Job, worker, context="", glossary="", model="sonnet"):
        calls.append(("dub", (context, glossary, model)))
        for s in job.speech_segments():
            fp = job.wd / "lines" / f"{s.id:04d}.wav"
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"RIFF")
            s.fitted_path = str(fp)
            s.status = "fitted"
        job.save()
        return {"fitted": 1, "needs_review": 0, "failed": 0, "shortened": 0}

    def fake_mix_render(job: Job):
        calls.append(("mix", job.workdir))
        p = job.wd / "dub_mix.wav"
        p.write_bytes(b"RIFF")
        job.paths["dub_mix"] = str(p)
        job.save()
        return p

    def fake_mix_mux(job: Job, out_path=None):
        calls.append(("mux", str(out_path) if out_path else None))
        p = out_path or (job.wd / "dubbed.mp4")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"MP4")
        job.paths["dubbed_video"] = str(p)
        job.save()
        return p

    monkeypatch.setattr(separate, "prepare", fake_prepare)
    monkeypatch.setattr(asr, "transcribe", fake_asr)
    monkeypatch.setattr(speakers, "assign", fake_speakers)
    monkeypatch.setattr(dub, "translate_stage", fake_translate_stage)
    monkeypatch.setattr(tts, "TTSWorker", FakeTTSWorker)
    monkeypatch.setattr(dub, "run", fake_dub_run)
    monkeypatch.setattr(mix, "render", fake_mix_render)
    monkeypatch.setattr(mix, "mux", fake_mix_mux)


def test_help_does_not_import_torch(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "run" in out and "status" in out and "stage" in out

    with pytest.raises(SystemExit) as exc2:
        cli.main(["run", "--help"])
    assert exc2.value.code == 0
    assert "--speaker-threshold" in capsys.readouterr().out


def test_run_full_pipeline_and_default_workdir(tmp_path, monkeypatch, mock_tools, capsys):
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, object]] = []
    _install_fake_stages(monkeypatch, calls)

    glossary = tmp_path / "gloss.txt"
    glossary.write_text("Iruma = イルマ", encoding="utf-8")
    video = tmp_path / "My Show! Ep 01.mp4"
    out_mp4 = tmp_path / "out" / "final.mp4"

    rc = cli.main([
        "run", str(video),
        "--start", "12",
        "--dur", "30",
        "--out", str(out_mp4),
        "--glossary", str(glossary),
        "--context", "comedy scene",
        "--model", "opus",
        "--speaker-threshold", "0.65",
    ])
    assert rc == 0

    expected_wd = (tmp_path / "work" / "My_Show_Ep_01_12_30").resolve()
    assert (expected_wd / "job.json").is_file()
    job = Job.load(expected_wd)
    assert Path(job.source).is_absolute()
    assert Path(job.workdir).is_absolute()
    assert Path(job.workdir) == expected_wd

    stage_names = [c[0] for c in calls]
    assert stage_names == [
        "prepare", "asr", "speakers", "translate",
        "tts_enter", "dub", "tts_exit", "mix", "mux",
    ]
    assert dict(calls)["speakers"] == (0.65, "cpu")
    assert dict(calls)["translate"] == ("comedy scene", "Iruma = イルマ", "opus")
    assert dict(calls)["dub"] == ("comedy scene", "Iruma = イルマ", "opus")
    assert dict(calls)["mux"] == str(out_mp4.resolve())

    out = capsys.readouterr().out
    for s in cli.STAGES:
        assert f"[{s}] " in out


def test_run_resume_skips_completed_stages(tmp_path, monkeypatch, mock_tools):
    wd = tmp_path / "job"
    wd.mkdir()
    for name in ("clip.wav", "vocals.wav", "instrumental.wav"):
        (wd / name).write_bytes(b"RIFF")
    ref = wd / "speakers" / "S0.wav"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(b"RIFF")
    video = tmp_path / "ep.mp4"

    job = Job(
        source=str(video.resolve()),
        clip_start=0.0,
        clip_dur=10.0,
        workdir=str(wd.resolve()),
        paths={
            "clip": str(wd / "clip.wav"),
            "vocals": str(wd / "vocals.wav"),
            "instrumental": str(wd / "instrumental.wav"),
        },
        speakers={"S0": {"name": "S0", "ref": str(ref), "lines": 1, "seconds": 1.0}},
        segments=[Segment(id=0, start=0.5, end=1.5, kind="speech", speaker="S0", ja="はい", en="Yeah.", status="translated")],
    )
    job.save()

    calls: list[tuple[str, object]] = []
    _install_fake_stages(monkeypatch, calls)

    rc = cli.main(["run", str(video), "--dur", "10", "--workdir", str(wd)])
    assert rc == 0
    assert [c[0] for c in calls] == ["tts_enter", "dub", "tts_exit", "mix", "mux"]


def test_run_from_resets_expected_fields(tmp_path, monkeypatch, mock_tools):
    wd = tmp_path / "job"
    wd.mkdir()
    for name in ("clip.wav", "vocals.wav", "instrumental.wav"):
        (wd / name).write_bytes(b"RIFF")
    video = tmp_path / "ep.mp4"

    def make_full_job():
        j = Job(
            source=str(video.resolve()),
            clip_start=0.0,
            clip_dur=None,
            workdir=str(wd.resolve()),
            paths={
                "clip": str(wd / "clip.wav"),
                "vocals": str(wd / "vocals.wav"),
                "instrumental": str(wd / "instrumental.wav"),
            },
            speakers={"S0": {"name": "S0", "ref": "r.wav", "lines": 1, "seconds": 1.0}},
            segments=[
                Segment(
                    id=0, start=0.2, end=1.2, kind="speech", speaker="S0",
                    ja="行くぞ", en="Let's go!", tts_path="t.wav", fitted_path="f.wav",
                    stretch=1.05, status="fitted",
                ),
                Segment(id=1, start=1.5, end=2.0, kind="nonverbal", speaker="S0", ja="っ！"),
            ],
        )
        j.save()

    # --from dub: clears fitted_path/tts_path/stretch and sets status to translated
    make_full_job()
    seen = []
    monkeypatch.setattr(tts, "TTSWorker", lambda: _DummyCtx())
    monkeypatch.setattr(dub, "run", lambda j, w, **kw: seen.append((j.segments[0].fitted_path, j.segments[0].tts_path, j.segments[0].stretch, j.segments[0].status)) or {})
    assert cli.main(["run", str(video), "--workdir", str(wd), "--from", "dub", "--to", "dub"]) == 0
    assert seen == [(None, None, None, "translated")]

    # --from translate: clears en/status on speech lines
    make_full_job()
    seen_tr = []
    monkeypatch.setattr(dub, "translate_stage", lambda j, **kw: seen_tr.append((j.segments[0].en, j.segments[0].status, j.segments[1].status)))
    assert cli.main(["run", str(video), "--workdir", str(wd), "--from", "translate", "--to", "translate"]) == 0
    assert seen_tr == [("", "new", "new")]

    # --from speakers: clears speakers and seg.speaker
    make_full_job()
    seen_spk = []
    monkeypatch.setattr(speakers, "assign", lambda j, **kw: seen_spk.append((dict(j.speakers), [s.speaker for s in j.segments])))
    assert cli.main(["run", str(video), "--workdir", str(wd), "--from", "speakers", "--to", "speakers"]) == 0
    assert seen_spk == [({}, [None, None])]

    # --from asr: clears segments
    make_full_job()
    seen_asr = []
    monkeypatch.setattr(asr, "transcribe", lambda j: seen_asr.append(list(j.segments)))
    assert cli.main(["run", str(video), "--workdir", str(wd), "--from", "asr", "--to", "asr"]) == 0
    assert seen_asr == [[]]

    # --from prepare: forces prepare even if stems exist
    make_full_job()
    prep_calls = []
    monkeypatch.setattr(separate, "prepare", lambda j: prep_calls.append(j.workdir))
    assert cli.main(["run", str(video), "--workdir", str(wd), "--from", "prepare", "--to", "prepare"]) == 0
    assert len(prep_calls) == 1


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_run_rejects_mismatched_existing_job(tmp_path, monkeypatch, mock_tools, capsys):
    wd = tmp_path / "job"
    Job(source=str((tmp_path / "other.mp4").resolve()), clip_start=0.0, clip_dur=10.0, workdir=str(wd)).save()

    rc = cli.main(["run", str(tmp_path / "ep.mp4"), "--dur", "10", "--workdir", str(wd)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "--workdir" in err

    rc2 = cli.main(["run", str(tmp_path / "other.mp4"), "--start", "5", "--dur", "10", "--workdir", str(wd)])
    assert rc2 == 1
    assert "--workdir" in capsys.readouterr().err


def test_asr_wrong_language_exits_2(tmp_path, monkeypatch, mock_tools, capsys):
    wd = tmp_path / "job"
    Job(source=str((tmp_path / "ep.mp4").resolve()), clip_start=0.0, clip_dur=5.0, workdir=str(wd)).save()

    def raise_wrong_lang(job):
        raise asr.WrongLanguageError("the vocal track does not sound Japanese")

    monkeypatch.setattr(asr, "transcribe", raise_wrong_lang)
    rc = cli.main(["stage", "asr", str(wd)])
    assert rc == 2
    cap = capsys.readouterr()
    assert "does not sound Japanese" in cap.err
    assert "Traceback" not in cap.err


def test_stage_failure_prints_job_path_and_verbose_traceback(tmp_path, monkeypatch, mock_tools, capsys):
    wd = tmp_path / "job"
    Job(source=str((tmp_path / "ep.mp4").resolve()), clip_start=0.0, clip_dur=5.0, workdir=str(wd)).save()

    def boom(job):
        raise ValueError("bad audio")

    monkeypatch.setattr(mix, "render", boom)
    rc = cli.main(["stage", "mix", str(wd)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "mix" in err and "bad audio" in err and "job.json" in err
    assert "Traceback" not in err

    rc2 = cli.main(["stage", "mix", str(wd), "--verbose"])
    assert rc2 == 1
    err2 = capsys.readouterr().err
    assert "Traceback" in err2 and "ValueError: bad audio" in err2


def test_missing_ffmpeg_or_claude_fails_clearly(tmp_path, monkeypatch, capsys):
    wd = tmp_path / "job"
    Job(source=str((tmp_path / "ep.mp4").resolve()), clip_start=0.0, clip_dur=5.0, workdir=str(wd)).save()

    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert cli.main(["stage", "mix", str(wd)]) == 1
    assert "ffmpeg" in capsys.readouterr().err

    monkeypatch.setattr(shutil, "which", lambda name: "C:/ffmpeg.exe" if name == "ffmpeg" else None)
    assert cli.main(["stage", "translate", str(wd)]) == 1
    assert "claude" in capsys.readouterr().err
    assert cli.main(["stage", "dub", str(wd)]) == 1
    assert "claude" in capsys.readouterr().err

    # Stages before translate do not require claude
    called = []
    monkeypatch.setattr(speakers, "assign", lambda j, **kw: called.append(j.workdir))
    assert cli.main(["stage", "speakers", str(wd)]) == 0
    assert called == [str(wd)]


def test_status_table_truncation_totals_and_windows_japanese(tmp_path, capsys):
    wd = tmp_path / "job"
    long_ja = "あ" * 40
    long_en = "This is a very long English translation line exceeding forty characters."
    job = Job(
        source=str((tmp_path / "ep.mp4").resolve()),
        clip_start=10.0,
        clip_dur=20.0,
        workdir=str(wd.resolve()),
        speakers={"S0": {"name": "Iruma", "ref": "S0.wav", "lines": 2, "seconds": 3.5}},
        segments=[
            Segment(id=0, start=0.5, end=2.5, kind="speech", speaker="S0", ja=long_ja, en=long_en, stretch=1.08, status="fitted", notes=["gain +2.0 dB"]),
            Segment(id=1, start=3.0, end=4.5, kind="nonverbal", speaker="S0", ja="ふふっ", status="new"),
            Segment(id=2, start=5.0, end=6.0, kind="skip", ja="♪", status="needs_review", notes=["asr: likely song"]),
        ],
    )
    job.save()

    rc = cli.main(["status", str(wd)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "start-end" in out and "stretch" in out
    assert ("あ" * 29 + "…") in out
    assert ("あ" * 31) not in out
    assert (long_en[:39] + "…") in out
    assert long_en not in out
    assert "fitted=1" in out and "needs_review=1" in out and "new=1" in out
    assert "speech=1" in out and "nonverbal=1" in out and "skip=1" in out
    assert "S0 (Iruma)=3.5s" in out

    # Also verify subprocess UTF-8 printing without PYTHONIOENCODING set
    repo = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-m", "animedub", "status", str(wd)],
        cwd=str(repo),
        capture_output=True,
    )
    assert res.returncode == 0
    decoded = res.stdout.decode("utf-8")
    assert "ふふっ" in decoded
