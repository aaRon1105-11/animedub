import io
import json
from types import SimpleNamespace
from pathlib import Path

from animedub import cli, mix, progress
from animedub.manifest import Job


def test_progress_disabled_is_noop():
    progress.disable()
    progress.emit("test", msg="ignored")


def test_progress_json_line_shape():
    stream = io.StringIO()
    progress.enable(stream)
    progress.emit("warn", msg="日本語")
    progress.disable()
    line = json.loads(stream.getvalue())
    assert line == {"v": 1, "ev": "warn", "msg": "日本語"}


def test_cli_json_routes_prints_to_stderr(monkeypatch, tmp_path, capsys):
    args = SimpleNamespace(
        json_progress=True, workdir=str(tmp_path), video=str(tmp_path / "input.mp4"),
        start=0.0, dur=None, from_stage=None, to_stage=None,
    )
    def fake_run(args):
        print("existing print")
        return 0
    monkeypatch.setattr(cli, "_cmd_run", fake_run)

    rc = cli.cmd_run(args)

    captured = capsys.readouterr()
    assert rc == 0
    assert "existing print" in captured.err
    events = [json.loads(line) for line in captured.out.splitlines()]
    assert events[0]["ev"] == "run_start"
    assert events[-1]["ev"] == "done"


def test_cli_done_event_emitted_on_failure(monkeypatch, tmp_path, capsys):
    args = SimpleNamespace(
        json_progress=True, workdir=str(tmp_path), video=str(tmp_path / "input.mp4"),
        start=0.0, dur=None, from_stage=None, to_stage=None,
    )
    monkeypatch.setattr(cli, "_cmd_run", lambda args: 7)

    assert cli.cmd_run(args) == 7

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1] == {
        "v": 1, "ev": "done", "rc": 7, "output": None, "workdir": str(tmp_path),
    }


def test_mux_audio_only_command_has_no_video_map(monkeypatch, tmp_path):
    import soundfile as sf

    wd = tmp_path / "job"
    wd.mkdir()
    job = Job(source=str(tmp_path / "input.wav"), clip_start=0.0, clip_dur=2.0,
              workdir=str(wd),
              paths={"dub_mix": str(wd / "dub_mix.wav"), "clip": str(wd / "clip.wav")})
    monkeypatch.setattr(mix, "_has_video_stream", lambda source: False)
    monkeypatch.setattr(sf, "info", lambda path: SimpleNamespace(duration=2.0))
    calls = []
    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(mix.subprocess, "run", fake_run)

    out = mix.mux(job)

    assert out == wd / "dubbed.m4a"
    assert "0:v:0" not in calls[0]
    assert "-map" in calls[0] and "1:a" in calls[0] and "2:a" in calls[0]
    assert job.paths["dubbed_audio"] == str(out)
