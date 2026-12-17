"""Client for the long-lived IndexTTS JSON-lines worker."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import uuid
from collections import deque
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
INDEX_TTS_DIR = PROJECT_DIR / "engines" / "index-tts"
INDEX_TTS_PYTHON = INDEX_TTS_DIR / ".venv" / "Scripts" / "python.exe"
TTS_WORKER = PROJECT_DIR / "engines" / "tts_worker.py"


class TTSWorker:
    """Own a subprocess and correlate asynchronous JSON-lines responses."""

    def __init__(
        self,
        ready_timeout: float = 1800,
        worker_script: str | Path | None = None,
        python_executable: str | Path | None = None,
    ) -> None:
        self._args = dict(ready_timeout=ready_timeout, worker_script=worker_script,
                          python_executable=python_executable)
        worker = Path(worker_script) if worker_script is not None else TTS_WORKER
        python = Path(python_executable) if python_executable is not None else INDEX_TTS_PYTHON
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        self._proc = subprocess.Popen(
            [str(python), str(worker)],
            cwd=str(worker.parent if worker_script is not None else INDEX_TTS_DIR),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._stdin_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._stderr_tail: deque[str] = deque(maxlen=200)
        self._stderr_lock = threading.Lock()
        self._ready_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._closed = False

        self._reader = threading.Thread(target=self._read_stdout, name="ttworker-stdout", daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, name="ttworker-stderr", daemon=True)
        self._reader.start()
        self._stderr_reader.start()
        try:
            self.ready = self._wait_ready(ready_timeout)
        except BaseException:
            self.close()             # never leave a half-loaded worker holding the GPU lock
            raise

    def __enter__(self) -> "TTSWorker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _tail(self) -> str:
        with self._stderr_lock:
            return "".join(self._stderr_tail)

    def _read_stderr(self) -> None:
        if self._proc.stderr is None:
            return
        for chunk in iter(lambda: self._proc.stderr.readline(), ""):
            if not chunk:
                break
            with self._stderr_lock:
                self._stderr_tail.append(chunk)

    def _read_stdout(self) -> None:
        if self._proc.stdout is None:
            return
        for line in iter(self._proc.stdout.readline, ""):
            if not line:
                break
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                with self._pending_lock:
                    pending = list(self._pending.values())
                for response_queue in pending:
                    response_queue.put({
                        "ok": False, "out": None, "sec": 0.0, "wall": 0.0,
                        "error": f"worker emitted invalid JSON: {line.strip()} ({exc})",
                    })
                continue
            if "ready" in message:
                self._ready_queue.put(message)
                continue
            response_id = str(message.get("id"))
            with self._pending_lock:
                response_queue = self._pending.get(response_id)
            if response_queue is not None:
                response_queue.put(message)
        # stdout closed: the worker died. Fail fast instead of waiting out timeouts.
        dead = {"ready": False, "ok": False, "out": None, "sec": 0.0, "wall": 0.0,
                "error": f"worker exited (code {self._proc.poll()})"}
        self._ready_queue.put(dead)
        with self._pending_lock:
            pending = list(self._pending.values())
        for response_queue in pending:
            response_queue.put(dead)

    def _wait_ready(self, timeout: float) -> dict[str, Any]:
        try:
            ready = self._ready_queue.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(
                f"TTS worker did not become ready within {timeout:g}s"
                + (f"\nstderr tail:\n{self._tail()}" if self._tail() else "")
            )
        if not ready.get("ready"):
            raise RuntimeError(
                f"TTS worker failed to load: {ready.get('error', 'unknown error')}"
                + (f"\nstderr tail:\n{self._tail()}" if self._tail() else "")
            )
        if self._proc.poll() is not None:
            raise RuntimeError(
                f"TTS worker exited while loading (code {self._proc.returncode})"
                + (f"\nstderr tail:\n{self._tail()}" if self._tail() else "")
            )
        return ready

    def synth(
        self,
        text: str,
        spk: str | Path,
        out: str | Path,
        emo: str | Path | None = None,
        emo_alpha: float = 1.0,
        duration_factor: float = 1.0,
        emo_vector: list[float] | None = None,
        lang: str = "EN",
        timeout: float = 300,
        num_beams: int | None = None,
    ) -> dict[str, Any]:
        """Synthesize one line or raise TimeoutError if the worker stops responding.

        Emotion comes from `emo_vector` (8 floats, IndexTTS order) when given,
        else from the `emo` audio prompt; the worker never mixes the two. The
        response's "emo_vector" is the vector after normalisation."""
        if self._closed:
            raise RuntimeError("TTS worker is closed")
        if self._proc.poll() is not None:
            raise RuntimeError(
                f"TTS worker exited (code {self._proc.returncode})"
                + (f"\nstderr tail:\n{self._tail()}" if self._tail() else "")
            )

        request_id = uuid.uuid4().hex
        response_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._pending_lock:
            self._pending[request_id] = response_queue
        request = {
            "id": request_id,
            "text": text,
            # Resolve paths before sending: the worker chdirs into MODEL_DIR.
            "spk": os.path.abspath(os.fspath(spk)),
            "emo": None if emo is None else os.path.abspath(os.fspath(emo)),
            "emo_alpha": float(emo_alpha),
            "emo_vector": None if emo_vector is None else [float(v) for v in emo_vector],
            "duration_factor": float(duration_factor),
            "out": os.path.abspath(os.fspath(out)),
            "lang": lang,
        }
        if num_beams is not None:
            request["num_beams"] = int(num_beams)
        try:
            try:
                with self._stdin_lock:
                    if self._proc.stdin is None:
                        raise RuntimeError("TTS worker stdin is unavailable")
                    self._proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                    self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                # Windows raises generic OSError instead of BrokenPipeError on a dead pipe.
                raise RuntimeError(
                    f"TTS worker stdin closed: {exc}"
                    + (f"\nstderr tail:\n{self._tail()}" if self._tail() else "")
                )
            try:
                return response_queue.get(timeout=timeout)
            except queue.Empty:
                tail = self._tail()
                # The worker is still busy with this line and would answer every
                # later request late. Restart it so the next line starts clean.
                self._restart()
                raise TimeoutError(
                    f"TTS synthesis timed out after {timeout:g}s (worker restarted)"
                    + (f"\nstderr tail:\n{tail}" if tail else "")
                )
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._proc.poll() is None:
            try:
                with self._stdin_lock:
                    if self._proc.stdin is not None:
                        self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                        self._proc.stdin.flush()
                        self._proc.stdin.close()
                self._proc.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                if self._proc.poll() is None:
                    self._kill_tree()

    def _restart(self) -> None:
        self._kill_tree()
        for t in (self._reader, self._stderr_reader):
            t.join(timeout=10)     # old readers must finish before new queues exist
        self.__init__(**self._args)

    def _kill_tree(self) -> None:
        """Kill the worker AND its children. On Windows a venv's python.exe is a
        launcher that spawns the real interpreter; terminating only the
        launcher leaves the model process alive, holding VRAM and the GPU lock."""
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self._proc.pid)],
                           capture_output=True)
        else:
            self._proc.kill()
        try:
            self._proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
