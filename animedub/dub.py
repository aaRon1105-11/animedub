"""Synthesize, time-fit and level-match every dubbed line.

This is the stage that decides whether the dub sounds like the original
performance or like a text-to-speech reading, so the policy lives here:

  * voice   = the speaker's reference clip (built by speakers.assign), so a
              character keeps one consistent timbre across the episode;
  * emotion = by default the ORIGINAL Japanese line itself, passed to
              IndexTTS as the emotion prompt, so a whisper stays a whisper and
              a shout a shout. With emo_route vector/auto (settings.py) a line
              may instead get an 8-float emotion vector (emotion2vec prior,
              refined by the translator): short lines and lines buried in
              music give the audio encoder too little clean voice to read;
  * timing  = IndexTTS's duration_factor is corrected once from the first
              take (it changes pacing naturally, unlike a time-stretch); what
              is left is handled by fit.fit within its speed caps; a line that
              still does not fit gets a shorter translation and a new take,
              instead of being chipmunked;
  * level   = levels.match against the original line (overall level + the
              rough rise and fall inside the line).

A line that cannot be dubbed acceptably is left unfitted and marked
needs_review: mix.render then keeps the actor's Japanese audio for it, which
is always better than a broken English line.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import audio, fit, levels, settings, translate
from .manifest import Job, Segment

EMO_PAD = 0.05            # seconds of context around the original line for the emotion prompt
EMO_ALPHA = 0.9           # baseline default; the live value is settings "emo_alpha"
MIN_DF, MAX_DF = 0.80, 1.25   # duration_factor limits: beyond these IndexTTS sounds rushed/dragged
SHORTEN_ROUNDS = 1        # how many times a too-long line may be re-translated
MAX_CONSECUTIVE_FAILS = 3 # this many TTS errors in a row = the engine is down, stop


def clip_seconds(job: Job) -> float:
    import soundfile as sf

    return sf.info(str(job.path("vocals"))).duration


def slots(job: Job) -> dict[int, float]:
    """Longest duration each speech line may occupy (see fit.slot_max)."""
    end = clip_seconds(job)
    live = sorted((s for s in job.segments if s.kind != "skip"), key=lambda s: s.start)
    out = {}
    for i, s in enumerate(live):
        if s.kind != "speech":
            continue
        nxt = live[i + 1].start if i + 1 < len(live) else None
        out[s.id] = fit.slot_max(s.start, s.end, nxt, end)
    return out


def translate_stage(job: Job, context: str = "", glossary: str = "", model: str = translate.DEFAULT_MODEL) -> None:
    todo = [s for s in job.speech_segments() if not s.en]
    if todo:
        translate.translate(job, slots(job), context=context, glossary=glossary, model=model)


def _emotion_ref(job: Job, s: Segment, voc: np.ndarray, sr: int) -> str:
    # Keyed by the line's bounds too: after an ASR rerun the same id can mean a different line.
    p = job.wd / "emo" / f"{s.id:04d}_{round(s.start * 1000)}_{round(s.end * 1000)}.wav"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        audio.write(p, audio.slice_sec(voc, sr, max(0.0, s.start - EMO_PAD), s.end + EMO_PAD), sr)
    return str(p)


MIN_REF_SEC = 1.0        # a speaker clip shorter than this clones poorly
MIN_REF_DB = -50.0       # ... and one this quiet is silence or bleed


def _speaker_ref(job: Job, s: Segment, emo: str) -> str:
    """The speaker's reference clip, or the line itself when there is no
    usable one (no cluster, or a bit-part speaker whose clip is too short or
    silent). Cloning from silence would give a voiceless take."""
    ref = job.speakers.get(s.speaker or "", {}).get("ref")
    if ref and Path(ref).exists():
        x, sr = audio.read(ref, channels=1)
        if len(x) / sr >= MIN_REF_SEC and audio.active_level_db(x, sr) > MIN_REF_DB:
            return ref
    return emo


def _vector_for(s: Segment) -> list[float] | None:
    """The line's emotion vector: the translator's refined one, else the
    emotion2vec prior from prosody.py, else none."""
    if s.emo_vector and len(s.emo_vector) == 8:
        return [float(v) for v in s.emo_vector]
    prior = (s.prosody or {}).get("emo_prior")
    return [float(v) for v in prior] if prior and len(prior) == 8 else None


def route(job: Job, s: Segment) -> tuple[str, str]:
    """("audio" | "vector", reason). Audio is the baseline. "vector" sends the
    emotion vector whenever there is one; "auto" keeps the audio prompt for
    lines long and clean enough for the emotion encoder and falls back to the
    vector for short ones and ones with heavy music bleed."""
    mode = settings.get(job, "emo_route")
    vec = _vector_for(s)
    if mode == "audio":
        return "audio", "route=audio"
    if vec is None:
        return "audio", "no emotion vector"
    if mode == "vector":
        return "vector", "route=vector"
    min_dur = float(settings.get(job, "min_emo_audio_dur"))
    if s.dur < min_dur:
        return "vector", f"short ({s.dur:.2f}s < {min_dur:g}s)"
    snr_min = settings.get(job, "snr_fallback_db")
    snr = (s.prosody or {}).get("vocal_snr_db")
    if snr_min is not None and snr is not None and snr < float(snr_min):
        return "vector", f"bleed (SNR {snr:.1f} < {float(snr_min):g} dB)"
    return "audio", "clean"


def _take(worker, job: Job, s: Segment, spk: str, emo: str, df: float, tag: str,
          emo_vector: list[float] | None = None) -> np.ndarray | None:
    out = job.wd / "tts" / f"{s.id:04d}_{tag}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    alpha = float(settings.get(job, "emo_alpha"))
    try:
        if emo_vector is not None:
            r = worker.synth(s.en, spk=spk, out=str(out), emo=None, emo_alpha=alpha,
                             duration_factor=df, emo_vector=emo_vector)
        else:
            r = worker.synth(s.en, spk=spk, out=str(out), emo=emo, emo_alpha=alpha, duration_factor=df)
    except (TimeoutError, RuntimeError, OSError) as e:   # one bad line must not sink the episode
        r = {"ok": False, "error": (str(e).splitlines() or [type(e).__name__])[0]}
    if not r.get("ok"):
        s.notes.append(f"tts failed: {r.get('error')}")
        return None
    s.tts_path = str(out)
    s.tts_params = {**(s.tts_params or {}), "emo_alpha": alpha, "duration_factor": round(df, 3),
                    "sent_vector": r.get("emo_vector")}
    x, _ = audio.read(out, sr=job.sr, channels=1)
    x = fit.trim_silence(x, job.sr)
    if len(x) == 0:
        # "Success" with no audible voice would mute the actor for nothing.
        s.notes.append("tts silent")
        return None
    return x


def _dub_line(worker, job: Job, s: Segment, max_dur: float, voc: np.ndarray, vsr: int,
             cand: int = 0) -> fit.FitResult | None:
    """One line: take, correct the pacing once, fit. Returns None on TTS failure.
    `cand` > 0 makes an extra best-of-N candidate (own file names; IndexTTS
    samples, so each take differs)."""
    emo = _emotion_ref(job, s, voc, vsr)
    spk = _speaker_ref(job, s, emo)
    how, why = route(job, s)
    vec = _vector_for(s) if how == "vector" else None
    s.tts_params = {"route": how, "route_reason": why}
    pre = f"c{cand}" if cand else ""
    df = 1.0
    x = _take(worker, job, s, spk, emo, df, pre + "a", vec)
    if x is None:
        return None
    d = len(x) / job.sr
    # Aim the retake at the slot (too long) or at 85% of the original (much too short).
    want = None
    if d > max_dur * fit.MAX_SPEEDUP:
        want = max_dur
    elif d < 0.6 * s.dur:
        want = 0.85 * s.dur
    if want and d > 0:
        df = float(np.clip(df * want / d, MIN_DF, MAX_DF))
        if abs(df - 1.0) >= 0.03:
            y = _take(worker, job, s, spk, emo, df, f"{pre}b{df:.2f}", vec)
            if y is not None and len(y):
                x = y
                s.notes.append(f"duration_factor {df:.2f}")
    return fit.fit(x, job.sr, target=s.dur, max_dur=max_dur)


def _finish(job: Job, s: Segment, r: fit.FitResult, ref_line: np.ndarray, path: Path | None = None) -> None:
    if len(r.audio) == 0:                      # never publish an empty line: keep the Japanese
        s.status, s.fitted_path = "needs_review", None
        return
    out, g = levels.match(r.audio, ref_line, job.sr)
    p = path or job.wd / "lines" / f"{s.id:04d}.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    audio.write(p, out, job.sr)
    s.fitted_path, s.stretch = str(p), round(r.stretch, 3)
    s.notes.append(f"gain {g:+.1f} dB")
    if r.verdict == "ok":
        s.status = "fitted"
    else:
        s.status = "needs_review"
        s.notes.append(f"fit: {r.verdict} ({r.natural_dur:.2f}s for {s.dur:.2f}s line)")


def expressive_ids(job: Job) -> set[int]:
    """The rerank_top_pct most expressive speech lines: rank by the sum of the
    z-scores of f0 range and |level vs speaker median| (prosody.py). These are
    the lines where a flat take hurts most, so they get best-of-N takes."""
    n = int(settings.get(job, "rerank_n"))
    pct = float(settings.get(job, "rerank_top_pct"))
    if n <= 1 or pct <= 0:
        return set()
    rows = [(s.id, (s.prosody or {}).get("f0_range_st"), (s.prosody or {}).get("db_delta"))
            for s in job.speech_segments() if s.en.strip()]
    if not rows:
        return set()

    def z(vals):
        a = np.array([np.nan if v is None else float(v) for v in vals])
        ok = np.isfinite(a)
        if ok.sum() < 2 or np.nanstd(a) < 1e-9:
            return np.zeros(len(a))
        return np.where(ok, (a - np.nanmean(a)) / np.nanstd(a), 0.0)

    score = z([r[1] for r in rows]) + z([None if r[2] is None else abs(r[2]) for r in rows])
    k = max(1, int(round(pct * len(rows))))
    order = np.argsort(-score, kind="stable")[:k]
    return {rows[i][0] for i in order}


def _extra_candidates(worker, job: Job, s: Segment, first: fit.FitResult, max_dur: float,
                      voc: np.ndarray, vsr: int, n: int) -> None:
    """Make takes 2..n of an already finished line and save every candidate
    (level-matched, as it would be published) for rerank.py. The published
    line stays candidate 0 until rerank picks another, so skipping the
    rerank stage still gives a complete dub."""
    ref_line = audio.slice_sec(voc, vsr, s.start, s.end)
    cdir = job.wd / "lines" / "cand"
    keep_status, keep_path, keep_stretch = s.status, s.fitted_path, s.stretch
    keep_tts, keep_params, keep_notes = s.tts_path, dict(s.tts_params or {}), list(s.notes)
    cands = []
    p0 = cdir / f"{s.id:04d}_0.wav"
    _finish(job, s, first, ref_line, p0)
    cands.append({"path": str(p0), "verdict": first.verdict, "stretch": round(first.stretch, 3),
                  "tts_path": keep_tts, "tts_params": keep_params})
    for k in range(1, n):
        r = _dub_line(worker, job, s, max_dur, voc, vsr, cand=k)
        if r is None or len(r.audio) == 0:
            continue
        pk = cdir / f"{s.id:04d}_{k}.wav"
        _finish(job, s, r, ref_line, pk)
        cands.append({"path": str(pk), "verdict": r.verdict, "stretch": round(r.stretch, 3),
                      "tts_path": s.tts_path, "tts_params": dict(s.tts_params or {})})
    s.status, s.fitted_path, s.stretch = keep_status, keep_path, keep_stretch
    s.tts_path, s.notes = keep_tts, keep_notes
    s.tts_params = {**keep_params, "candidates": cands}


def run(job: Job, worker, context: str = "", glossary: str = "", model: str = translate.DEFAULT_MODEL) -> dict:
    """Dub every translated speech line. Resumable: fitted lines are skipped."""
    voc, vsr = audio.read(job.path("vocals"), sr=job.sr, channels=1)
    room = slots(job)
    counts = {"fitted": 0, "needs_review": 0, "failed": 0, "shortened": 0, "candidates": 0}
    rerank = expressive_ids(job)
    n_takes = int(settings.get(job, "rerank_n"))

    def finish(s: Segment, r: fit.FitResult) -> None:
        _finish(job, s, r, audio.slice_sec(voc, vsr, s.start, s.end))
        if s.id in rerank and s.fitted_path:
            _extra_candidates(worker, job, s, r, room[s.id], voc, vsr, n_takes)
            counts["candidates"] += len((s.tts_params or {}).get("candidates", []))

    def todo():
        return [s for s in job.speech_segments()
                if s.en.strip() and not (s.fitted_path and Path(s.fitted_path).exists())]

    fails_in_row = 0
    pending: list[Segment] = todo()
    for round_ in range(SHORTEN_ROUNDS + 1):
        held: dict[int, fit.FitResult] = {}       # too-long takes waiting for a shorter text
        for s in pending:
            r = _dub_line(worker, job, s, room[s.id], voc, vsr)
            if r is None:
                s.status, s.fitted_path = "needs_review", None
                counts["failed"] += 1
                job.save()
                fails_in_row += 1
                if fails_in_row >= MAX_CONSECUTIVE_FAILS:
                    raise RuntimeError(f"TTS failed on {fails_in_row} lines in a row; last: {s.notes[-1]}. "
                                       "Finished lines are saved; rerun to resume.")
                continue
            fails_in_row = 0
            if r.verdict == "too_long" and round_ < SHORTEN_ROUNDS:
                held[s.id] = r                     # ask for a shorter line, retake next round
                continue
            finish(s, r)
            job.save()
        if not held:
            break
        by_id = {x.id: x for x in job.segments}
        before = {i: (by_id[i].en, by_id[i].tts_path) for i in held}
        ratios = {i: r.natural_dur / (room[i] * fit.MAX_SPEEDUP) for i, r in held.items()}
        translate.shorten(job, list(held), ratios, context=context, glossary=glossary, model=model)
        pending = []
        for i, r in held.items():
            s = by_id[i]
            if s.en.strip() and s.en != before[i][0]:
                pending.append(s)
            else:
                # Nothing new to say: retaking the same text would give the same
                # result, so publish the best take we have (as needs_review).
                s.en, s.tts_path = before[i]
                s.notes.append("shorten: no new text")
                finish(s, r)
        counts["shortened"] += len(pending)
        job.save()

    for s in job.speech_segments():
        if s.status == "fitted":
            counts["fitted"] += 1
        elif s.status == "needs_review" and s.fitted_path:
            counts["needs_review"] += 1
    return counts
