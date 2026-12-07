"""CPU-only tests for animedub.emotion and engines.emotion_worker."""
from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import pytest

from animedub import emotion


def _load_worker_module():
    worker_path = Path(__file__).resolve().parents[1] / "engines" / "emotion_worker.py"
    spec = importlib.util.spec_from_file_location("emotion_worker", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAKE_WORKER = r"""
import json
import os
import sys
from pathlib import Path

in_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
req = json.loads(in_path.read_text(encoding="utf-8"))
wavs = req["wavs"]

# Verify the caller resolves paths to absolute and sets UTF-8 + project root cwd.
assert all(os.path.isabs(w) for w in wavs), f"non-absolute path: {wavs}"
assert os.environ.get("PYTHONIOENCODING") == "utf-8"

results = []
for idx, wav in enumerate(wavs):
    name = Path(wav).name
    if "fail_file" in name:
        results.append({"wav": wav, "error": "RuntimeError: corrupt audio"})
    else:
        score = round(0.1 * (idx + 1), 3)
        results.append({
            "wav": wav,
            "probs": {
                "angry": score,
                "disgusted": 0.0,
                "fearful": 0.0,
                "happy": round(1.0 - score, 3),
                "neutral": 0.0,
                "other": 0.0,
                "sad": 0.0,
                "surprised": 0.0,
                "unknown": 0.0,
            },
            "top": "happy" if 1.0 - score >= score else "angry",
        })

out_path.write_text(
    json.dumps({"results": results, "load_sec": 0.01, "sec": 0.02, "device": "cuda"}),
    encoding="utf-8",
)
"""


def _setup_fake_worker(monkeypatch, tmp_path: Path, script: str) -> Path:
    worker = tmp_path / "fake_emotion_worker.py"
    worker.write_text(textwrap.dedent(script), encoding="utf-8")
    monkeypatch.setattr(emotion, "EMOTION_PYTHON", Path(sys.executable))
    monkeypatch.setattr(emotion, "EMOTION_WORKER", worker)
    return worker


def test_parse_label_via_importlib():
    mod = _load_worker_module()
    assert mod.parse_label("生气/angry") == "angry"
    assert mod.parse_label("厌恶/disgusted") == "disgusted"
    assert mod.parse_label("恐惧/fearful") == "fearful"
    assert mod.parse_label("开心/happy") == "happy"
    assert mod.parse_label("中立/neutral") == "neutral"
    assert mod.parse_label("其他/other") == "other"
    assert mod.parse_label("难过/sad") == "sad"
    assert mod.parse_label("吃惊/surprised") == "surprised"
    assert mod.parse_label("<unk>") == "unknown"
    assert mod.parse_label("  生气 / ANGRY ") == "angry"
    assert mod.parse_label("happy") == "happy"


def test_classify_preserves_order_and_resolves_paths(monkeypatch, tmp_path):
    _setup_fake_worker(monkeypatch, tmp_path, FAKE_WORKER)
    monkeypatch.chdir(tmp_path)

    rel_a = Path("a.wav")
    rel_b = Path("sub/b.wav")
    abs_c = tmp_path / "c.wav"

    out = emotion.classify([rel_a, rel_b, abs_c])
    assert len(out) == 3
    assert [p["angry"] for p in out] == [0.1, 0.2, 0.3]
    assert [p["happy"] for p in out] == [0.9, 0.8, 0.7]


def test_classify_failed_file_returns_none(monkeypatch, tmp_path):
    _setup_fake_worker(monkeypatch, tmp_path, FAKE_WORKER)

    out = emotion.classify([
        tmp_path / "ok1.wav",
        tmp_path / "fail_file.wav",
        tmp_path / "ok3.wav",
    ])
    assert len(out) == 3
    assert out[0] is not None and out[0]["angry"] == 0.1
    assert out[1] is None
    assert out[2] is not None and out[2]["angry"] == 0.3


def test_classify_nonzero_exit_raises_with_stderr_tail(monkeypatch, tmp_path):
    _setup_fake_worker(
        monkeypatch,
        tmp_path,
        """
        import sys
        sys.stderr.write("line 1\\nline 2\\nfatal: CUDA out of memory\\n")
        sys.stderr.flush()
        sys.exit(2)
        """,
    )

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        emotion.classify([tmp_path / "a.wav"])


def test_classify_timeout_kills_worker(monkeypatch, tmp_path):
    _setup_fake_worker(
        monkeypatch,
        tmp_path,
        """
        import sys, time
        sys.stderr.write("hang starting\\n")
        sys.stderr.flush()
        time.sleep(10)
        """,
    )

    with pytest.raises(TimeoutError, match="timed out"):
        emotion.classify([tmp_path / "a.wav"], timeout=0.2)


def test_classify_empty_input_skips_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(emotion, "EMOTION_WORKER", tmp_path / "missing_worker.py")
    assert emotion.classify([]) == []
