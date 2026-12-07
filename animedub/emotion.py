"""Client for the one-shot emotion2vec batch worker."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
EMOTION_PYTHON = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
EMOTION_WORKER = PROJECT_DIR / "engines" / "emotion_worker.py"

_STDERR_TAIL_LINES = 200


def _tail(text: str, max_lines: int = _STDERR_TAIL_LINES) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:]) if lines else ""


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill the worker AND its children. On Windows a venv's python.exe is a
    launcher that spawns the real interpreter; terminating only the launcher
    leaves the model process alive, holding VRAM and the GPU lock."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            capture_output=True,
        )
    else:
        proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def classify(wavs: list[str | Path], timeout: float = 1800) -> list[dict | None]:
    """Classify speech emotion for each wav via the isolated batch worker.

    Returns a list of probability dicts in input order (None for any file
    whose classification failed). Raises RuntimeError if the worker exits
    non-zero, or TimeoutError if it exceeds `timeout` seconds.
    """
    if not wavs:
        return []

    abs_wavs = [os.path.abspath(os.fspath(w)) for w in wavs]

    with tempfile.TemporaryDirectory(prefix="animedub-emotion-") as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "IN.json"
        out_path = tmp_dir / "OUT.json"
        in_path.write_text(
            json.dumps({"wavs": abs_wavs}, ensure_ascii=False),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.Popen(
            [str(EMOTION_PYTHON), str(EMOTION_WORKER), str(in_path), str(out_path)],
            cwd=str(PROJECT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            _, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_tree(proc)
            try:
                _, stderr_rest = proc.communicate(timeout=5)
            except (subprocess.TimeoutExpired, ValueError, OSError):
                stderr_rest = ""
            raw_err = exc.stderr
            if isinstance(raw_err, bytes):
                raw_err = raw_err.decode("utf-8", errors="replace")
            tail = _tail((raw_err or "") + (stderr_rest or ""))
            raise TimeoutError(
                f"emotion worker timed out after {timeout:g}s"
                + (f"\nstderr tail:\n{tail}" if tail else "")
            ) from exc

        if proc.returncode != 0:
            tail = _tail(stderr or "")
            raise RuntimeError(
                f"emotion worker exited with code {proc.returncode}"
                + (f"\nstderr tail:\n{tail}" if tail else "")
            )

        if not out_path.is_file():
            tail = _tail(stderr or "")
            raise RuntimeError(
                "emotion worker exited 0 without writing output JSON"
                + (f"\nstderr tail:\n{tail}" if tail else "")
            )

        payload = json.loads(out_path.read_text(encoding="utf-8"))
        results = payload.get("results")
        if not isinstance(results, list) or len(results) != len(abs_wavs):
            raise RuntimeError(
                f"emotion worker returned {len(results) if isinstance(results, list) else 'invalid'} "
                f"results for {len(abs_wavs)} inputs"
            )

        out: list[dict | None] = []
        for item in results:
            if not isinstance(item, dict) or item.get("error") or not isinstance(item.get("probs"), dict):
                out.append(None)
            else:
                out.append(item["probs"])
        return out
