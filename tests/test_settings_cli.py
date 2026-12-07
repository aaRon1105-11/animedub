from __future__ import annotations

import sys
import types

from animedub import cli, separate, segment
from animedub.manifest import Job, Segment


def test_setting_flags_persist_and_absent_flags_keep_saved_values(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "fake")
    wd = tmp_path / "job"
    video = tmp_path / "ep.mp4"
    Job(source=str(video.resolve()), clip_start=0, clip_dur=None, workdir=str(wd), settings={"emo_alpha": 0.4}).save()
    monkeypatch.setattr(cli, "_run_stage", lambda *a, **kw: 0)
    assert cli.main(["run", str(video), "--workdir", str(wd), "--to", "prepare",
                     "--sep-overlap", "6", "--vad-merge-gap", "0.2", "--enable-prosody",
                     "--emo-alpha", "0.8", "--snr-fallback-db", "none"]) == 0
    job = Job.load(wd)
    assert job.settings["sep_overlap"] == 6
    assert job.settings["vad_merge_gap"] == 0.2
    assert job.settings["enable_prosody"] is True
    assert job.settings["emo_alpha"] == 0.8
    assert job.settings["snr_fallback_db"] is None
    assert cli.main(["run", str(video), "--workdir", str(wd), "--to", "prepare"]) == 0
    assert Job.load(wd).settings["emo_alpha"] == 0.8


def test_disabled_and_enabled_prosody_stage(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("shutil.which", lambda name: "fake")
    wd = tmp_path / "job"
    Job(source="ep.mp4", clip_start=0, clip_dur=1, workdir=str(wd)).save()
    assert cli.main(["stage", "prosody", str(wd)]) == 0
    assert "[prosody] skipped (disabled)" in capsys.readouterr().out
    job = Job.load(wd)
    job.settings["enable_prosody"] = True
    job.save()
    fake = types.ModuleType("animedub.prosody")
    def fake_run(j):
        j.stats = {"prosody": "ran"}
        j.save()
    fake.run = fake_run
    monkeypatch.setitem(sys.modules, "animedub.prosody", fake)
    assert cli.main(["stage", "prosody", str(wd), "--no-preflight"]) == 0
    assert Job.load(wd).stats["prosody"] == "ran"


def test_new_reset_cascades(tmp_path):
    job = Job(source="ep.mp4", clip_start=0, clip_dur=1, workdir=str(tmp_path),
              segments=[Segment(id=0, start=0, end=1, ja="directed", ja_raw="raw", prosody={"x": 1},
                                emo_vector=[1], tts_params={"x": 1}, en="English")],
              stats={"prosody": {}}, director={"profile": 1})
    cli._reset_from(job, "prosody")
    assert job.segments[0].prosody is None and "prosody" not in job.stats
    cli._reset_from(job, "director")
    assert job.director == {} and job.segments[0].ja == "raw" and job.segments[0].ja_raw is None
    cli._reset_from(job, "translate")
    assert job.segments[0].emo_vector is None
    cli._reset_from(job, "dub")
    assert job.segments[0].tts_params is None


def test_merge_custom_gap():
    regions = [(0.0, 1.0), (1.25, 1.6)]
    assert segment.merge(regions, gap=0.2) == regions
    assert segment.merge(regions, gap=0.35) == [(0.0, 1.6)]


def test_separator_signature_tracks_overlap(tmp_path):
    job = Job(source="ep.mp4", clip_start=0, clip_dur=1, workdir=str(tmp_path))
    first = separate._prep_signature(job)
    job.settings["sep_overlap"] = 7
    second = separate._prep_signature(job)
    assert first != second
