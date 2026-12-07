"""Fast fake-process tests for the TTS JSON-lines protocol."""
from __future__ import annotations

import sys
import textwrap

import pytest

from animedub.tts import TTSWorker


FAKE_WORKER = r"""
import json
import sys
import time
sys.stdout.write(json.dumps({"ready": True, "load_sec": 0.01}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    time.sleep(0.2 if req["text"] == "slow" else float(req.get("delay", 0)))
    sys.stdout.write(json.dumps({
        "id": req["id"],
        "ok": True,
        "out": req["out"],
        "sec": 1.25,
        "wall": 0.02,
        "error": None,
    }) + "\n")
    sys.stdout.flush()
"""


def test_synth_round_trip(tmp_path):
    worker = tmp_path / "fake_tts_worker.py"
    worker.write_text(textwrap.dedent(FAKE_WORKER), encoding="utf-8")
    with TTSWorker(
        ready_timeout=5,
        worker_script=worker,
        python_executable=sys.executable,
    ) as client:
        result = client.synth(
            "hello",
            spk=tmp_path / "spk.wav",
            out=tmp_path / "hello.wav",
        )

    assert result["ok"] is True
    assert result["id"]
    assert result["sec"] == 1.25
    assert result["out"].endswith("hello.wav")


def test_synth_timeout(tmp_path):
    worker = tmp_path / "fake_tts_worker.py"
    worker.write_text(textwrap.dedent(FAKE_WORKER), encoding="utf-8")
    with TTSWorker(
        ready_timeout=5,
        worker_script=worker,
        python_executable=sys.executable,
    ) as client:
        with pytest.raises(TimeoutError, match="timed out"):
            client.synth(
                "slow",
                spk=tmp_path / "spk.wav",
                out=tmp_path / "slow.wav",
                timeout=0.05,
            )
