"""Pick the best of N dubbed takes per line (post-TTS, CPU only).

dub.py makes extra takes for the most expressive lines and saves every
candidate, level-matched as it would be published, under lines/cand/. This
stage runs AFTER the TTS worker has exited, so the ECAPA speaker model never
shares the 16 GB of RAM with IndexTTS.

Each candidate is scored against the ORIGINAL Japanese line on three things:
  * pitch spread: |log2(f0 range of take / f0 range of the Japanese)|, so an
    animated line is not read flat and a calm one is not overacted;
  * energy contour: correlation of the 50-point loudness curve, so the rise
    and fall within the line follows the actor's;
  * voice: ECAPA cosine to the Japanese line, so the winner still sounds
    like that actor.
The metrics have different scales and are noisy on short clips, so the
winner is chosen by rank sum (lowest total rank wins), with the voice score
breaking ties. A take that fit its slot ("ok") always beats one that did not.

These are also the metrics `animedub compare` reports, so gains on them
from reranking are partly by construction; listen to the A/B before trusting
the numbers alone.
"""
from __future__ import annotations

import time

import shutil
from pathlib import Path

import numpy as np

from . import audio, progress, speakers
from .manifest import Job

SR = 16000


def _f0_range(x: np.ndarray) -> float | None:
    from .evaluate import f0_range_semitones
    return f0_range_semitones(x, SR)


def _energy_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    from .evaluate import energy_contour_corr
    return energy_contour_corr(a, b, SR)


def score(cands: list[np.ndarray], ja: np.ndarray, ja_vec: np.ndarray | None) -> list[dict]:
    """Metrics per candidate (16 kHz mono arrays). Missing values are None."""
    f0_ja = _f0_range(ja)
    out = []
    for x in cands:
        f0 = _f0_range(x)
        f0_err = abs(np.log2(f0 / f0_ja)) if (f0 and f0_ja and f0 > 0 and f0_ja > 0) else None
        e = _energy_corr(x, ja)
        cos = None
        if ja_vec is not None and len(x) >= int(0.1 * SR):
            cos = float(np.dot(speakers.embed(x), ja_vec))
        out.append({"f0_range_st": f0, "f0_err": f0_err, "energy_corr": e, "cos_vs_ja": cos})
    return out


def pick(metrics: list[dict], verdicts: list[str]) -> int:
    """Index of the winner: rank sum over the available metrics (lower
    f0_err, higher energy_corr, higher cos_vs_ja), ok-verdicts first,
    ties to the better voice score, then to the earlier take."""
    n = len(metrics)

    def ranks(key: str, higher_better: bool) -> np.ndarray:
        vals = [m[key] for m in metrics]
        if sum(v is not None for v in vals) < 2:
            return np.zeros(n)
        worst = -np.inf if higher_better else np.inf
        a = np.array([worst if v is None else float(v) for v in vals])
        order = np.argsort(-a if higher_better else a, kind="stable")
        r = np.empty(n)
        r[order] = np.arange(n)
        return r

    total = ranks("f0_err", False) + ranks("energy_corr", True) + ranks("cos_vs_ja", True)
    cos = [(-1.0 if m["cos_vs_ja"] is None else m["cos_vs_ja"]) for m in metrics]
    key = [(v != "ok", total[i], -cos[i], i) for i, v in enumerate(verdicts)]
    return min(range(n), key=lambda i: key[i])


def run(job: Job) -> dict:
    """Choose a winner for every line that has candidates. Idempotent: the
    winner is recomputed from the saved candidates each time."""
    todo = [s for s in job.speech_segments() if len((s.tts_params or {}).get("candidates", [])) >= 2]
    counts = {"lines": len(todo), "changed": 0}
    if not todo:
        return counts
    voc, _ = audio.read(job.path("vocals"), sr=SR, channels=1)
    voc = voc[:, 0]
    speakers.load_model("cpu")          # 20 MB ECAPA on CPU; IndexTTS is not loaded now
    t0 = time.perf_counter()
    n = len(todo)
    i = 0
    for s in todo:
        cands = [c for c in s.tts_params["candidates"] if Path(c["path"]).exists()]
        if len(cands) < 2:
            n -= 1                      # nothing to choose; keep the progress total honest
            continue
        ja = audio.slice_sec(voc, SR, s.start, s.end)
        ja_vec = speakers.embed(ja) if len(ja) >= int(0.1 * SR) else None
        xs = [audio.read(c["path"], sr=SR, channels=1)[0][:, 0] for c in cands]
        m = score(xs, ja, ja_vec)
        w = pick(m, [c["verdict"] for c in cands])
        win = cands[w]
        dest = job.wd / "lines" / f"{s.id:04d}.wav"
        counts["changed"] += int(w != 0)            # 0 = the take dub.py published
        shutil.copyfile(win["path"], dest)
        s.fitted_path = str(dest)
        s.stretch = win["stretch"]
        s.tts_path = win["tts_path"]
        s.status = "fitted" if win["verdict"] == "ok" else "needs_review"
        s.tts_params["rerank"] = {
            "winner": w,
            "metrics": [{k: (None if v is None else round(float(v), 4)) for k, v in mi.items()} for mi in m],
        }
        job.save()
        i += 1
        elapsed = time.perf_counter() - t0
        eta = elapsed * max(0, n - i) / max(1, i)
        progress.emit("line", stage="rerank", i=i, n=n, seg=s.id,
                      speaker=str(s.speaker or ""), sec_per_take=round(elapsed / max(1, i), 3),
                      takes=len(cands), elapsed_s=round(elapsed, 3), eta_s=round(eta, 3))
    return counts
