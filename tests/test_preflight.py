"""CPU-only tests for GPU/RAM preflight checks and CLI integration."""
from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from animedub import asr, cli, preflight, separate, speakers
from animedub.manifest import Job


def _fake_run_factory(
    *,
    mem_out: str = "8151, 500\n",
    apps_out: str = "",
    tasklist_out: str = "",
    nvidia_exc: Exception | None = None,
    nvidia_rc: int = 0,
):
    def fake_run(cmd, **kwargs):
        exe = cmd[0]
        if exe == "nvidia-smi":
            if nvidia_exc is not None:
                raise nvidia_exc
            if nvidia_rc != 0:
                return subprocess.CompletedProcess(cmd, nvidia_rc, stdout="", stderr="err")
            if any("memory.total" in a for a in cmd):
                return subprocess.CompletedProcess(cmd, 0, stdout=mem_out, stderr="")
            if any("compute-apps" in a for a in cmd):
                return subprocess.CompletedProcess(cmd, 0, stdout=apps_out, stderr="")
        if exe == "tasklist":
            return subprocess.CompletedProcess(cmd, 0, stdout=tasklist_out, stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    return fake_run


def test_gpu_status_parses_wddm_na_and_numeric_apps(monkeypatch):
    apps_out = (
        "1234, C:\\Program Files\\Python\\python.exe, [N/A]\n"
        "5678, C:\\App\\worker.exe, 512\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(mem_out="8151, 2000\n", apps_out=apps_out),
    )

    st = preflight.gpu_status()
    assert st == {
        "total_mb": 8151,
        "used_mb": 2000,
        "free_mb": 6151,
        "apps": [
            {"pid": 1234, "name": "C:\\Program Files\\Python\\python.exe", "used_mb": None},
            {"pid": 5678, "name": "C:\\App\\worker.exe", "used_mb": 512},
        ],
    }


def test_gpu_status_handles_missing_and_failing_nvidia_smi(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(nvidia_exc=FileNotFoundError("nvidia-smi")),
    )
    assert preflight.gpu_status() is None

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(nvidia_exc=subprocess.TimeoutExpired(["nvidia-smi"], 10)),
    )
    assert preflight.gpu_status() is None

    monkeypatch.setattr(subprocess, "run", _fake_run_factory(nvidia_rc=1))
    assert preflight.gpu_status() is None


def test_ram_status_returns_positive_mb():
    ram = preflight.ram_status()
    assert ram["total_mb"] > 0
    assert ram["available_mb"] > 0
    assert ram["available_mb"] <= ram["total_mb"]


def test_check_low_vram_names_premiere_lively_wallpaper_and_compute_pids(monkeypatch):
    tasklist_out = (
        '"System","4","Services","0","4,000 K"\n'
        '"adobe premiere pro.exe","4100","Console","1","1,200,000 K"\n'
        '"Lively.exe","4200","Console","1","300,000 K"\n'
        '"Lively.exe","4201","Console","1","150,000 K"\n'
        '"wallpaper64.exe","4300","Console","1","250,000 K"\n'
        '"notepad.exe","4400","Console","1","10,000 K"\n'
    )
    apps_out = "9001, C:\\Tools\\other.exe, [N/A]\n"
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(mem_out="8151, 5000\n", apps_out=apps_out, tasklist_out=tasklist_out),
    )
    monkeypatch.setattr(preflight, "ram_status", lambda: {"total_mb": 16384, "available_mb": 8000})

    warnings = preflight.check("dub")
    assert len(warnings) == 1
    w = warnings[0]
    assert "3151 MB free" in w
    assert "5800 MB needed" in w
    assert "adobe premiere pro.exe" in w
    assert "Lively.exe" in w
    assert "wallpaper64.exe" in w
    assert "9001" not in w                      # [N/A] compute apps are WDDM noise
    assert "notepad.exe" not in w


def test_check_stage_thresholds_and_ok_returns_empty(monkeypatch):
    tasklist_out = '"chrome.exe","101","Console","1","200,000 K"\n'
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(mem_out="8151, 4500\n", tasklist_out=tasklist_out),  # 3651 MB free
    )
    monkeypatch.setattr(preflight, "ram_status", lambda: {"total_mb": 16384, "available_mb": 6000})

    assert len(preflight.check("dub")) == 1       # needs 5800
    assert preflight.check("prepare") == []       # needs 3500
    assert preflight.check("asr") == []           # needs 3000

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(mem_out="8151, 4951\n", tasklist_out=tasklist_out),  # 3200 MB free
    )
    assert len(preflight.check("prepare")) == 1   # needs 3500
    assert preflight.check("asr") == []           # needs 3000

    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(mem_out="8151, 5500\n", tasklist_out=tasklist_out),  # 2651 MB free
    )
    assert len(preflight.check("asr")) == 1       # needs 3000


def test_check_low_ram_warns(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(mem_out="8151, 500\n"))
    monkeypatch.setattr(preflight, "ram_status", lambda: {"total_mb": 16384, "available_mb": 1100})

    warnings = preflight.check("asr")
    assert len(warnings) == 1
    assert "RAM" in warnings[0] and "1100" in warnings[0]


def test_check_missing_nvidia_smi_returns_skipped_notice(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run_factory(nvidia_exc=FileNotFoundError("nvidia-smi")),
    )
    monkeypatch.setattr(preflight, "ram_status", lambda: {"total_mb": 16384, "available_mb": 8000})

    warnings = preflight.check("dub")
    assert len(warnings) == 1
    assert "skipped" in warnings[0].lower()


def test_cli_preflight_tty_non_tty_and_no_preflight(tmp_path, monkeypatch, capsys):
    wd = tmp_path / "job"
    Job(source=str((tmp_path / "ep.mp4").resolve()), clip_start=0.0, clip_dur=5.0, workdir=str(wd)).save()

    monkeypatch.setattr(shutil, "which", lambda name: f"C:/fake/{name}.exe")
    ran: list[str] = []
    monkeypatch.setattr(separate, "prepare", lambda j: ran.append("prepare"))
    monkeypatch.setattr(asr, "transcribe", lambda j: ran.append("asr"))
    monkeypatch.setattr(speakers, "assign", lambda j, **kw: ran.append("speakers"))

    check_calls: list[str] = []

    def fake_check(stage: str) -> list[str]:
        check_calls.append(stage)
        return ["low free VRAM for prepare: 1000 MB free"]

    monkeypatch.setattr(preflight, "check", fake_check)

    # Non-TTY: prints warning to stderr and continues
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    rc = cli.main(["stage", "prepare", str(wd)])
    assert rc == 0
    assert ran == ["prepare"]
    assert "preflight: low free VRAM for prepare" in capsys.readouterr().err

    # TTY + "n": returns exit code 3 and does not run stage
    ran.clear()
    prompts: list[str] = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda p="": prompts.append(p) or "n")
    rc = cli.main(["stage", "asr", str(wd)])
    assert rc == 3
    assert ran == []
    assert prompts == ["Continue anyway? [y/N] "]
    assert "preflight: low free VRAM for prepare" in capsys.readouterr().err

    # TTY + "yes": runs stage
    monkeypatch.setattr("builtins.input", lambda p="": "yes")
    rc = cli.main(["stage", "asr", str(wd)])
    assert rc == 0
    assert ran == ["asr"]

    # --no-preflight skips preflight completely
    ran.clear()
    check_calls.clear()
    rc = cli.main(["stage", "prepare", str(wd), "--no-preflight"])
    assert rc == 0
    assert ran == ["prepare"]
    assert check_calls == []

    # Non-GPU stage does not run preflight
    ran.clear()
    rc = cli.main(["stage", "speakers", str(wd)])
    assert rc == 0
    assert ran == ["speakers"]
    assert check_calls == []

    # run --no-preflight also skips preflight
    ran.clear()
    rc = cli.main(["run", str(tmp_path / "ep.mp4"), "--dur", "5", "--workdir", str(wd), "--from", "prepare", "--to", "asr", "--no-preflight"])
    assert rc == 0
    assert ran == ["prepare", "asr"]
    assert check_calls == []

    # dub stage also checks preflight and aborts before TTSWorker on TTY decline
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda p="": "")
    rc = cli.main(["stage", "dub", str(wd)])
    assert rc == 3
    assert check_calls == ["dub"]


def test_confirm_does_not_prompt_for_info_only(monkeypatch):
    monkeypatch.setattr(preflight, "check", lambda stage: [preflight.INFO + "nvidia-smi unavailable"])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda *_: (_ for _ in ()).throw(AssertionError("prompted")))
    assert preflight.confirm("dub") is True
