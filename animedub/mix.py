"""Final mix: original music/SFX + kept original vocals + dubbed lines.

The original vocal stem is NOT thrown away. It is muted only where a dubbed
line replaces Japanese speech, so everything else the actors did (gasps,
screams, laughs, breaths, songs, background chatter we chose not to dub)
stays the actor's own performance. A speech line whose dub failed keeps its
Japanese audio rather than leaving a hole.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import audio
from .manifest import Job

MUTE_PRE = 0.05      # start muting this long before the segment start
MUTE_POST = 0.12     # and keep muting this long after its end (catches word tails)
FADE = 0.02


def keep_mask(n: int, sr: int, spans: list[tuple[float, float]]) -> np.ndarray:
    """Gain curve: 1 = keep original vocal, 0 = muted (replaced by dub)."""
    mask = np.ones(n, dtype="float32")
    for s, e in spans:
        a = max(0, int((s - MUTE_PRE) * sr))
        b = min(n, int((e + MUTE_POST) * sr))
        mask[a:b] = 0.0
    # Smooth the hard edges into short linear fades (no clicks). Edge-pad so
    # the very start/end of the clip is not faded towards zero.
    f = max(1, int(FADE * sr))
    padded = np.pad(mask, (f // 2, f - 1 - f // 2), mode="edge")
    kernel = np.ones(f, dtype="float32") / f
    return np.clip(np.convolve(padded, kernel, mode="valid"), 0.0, 1.0).astype("float32")


def _fade_out(x: np.ndarray, sr: int, sec: float = 0.03) -> np.ndarray:
    k = min(len(x), int(sec * sr))
    if k:
        x = x.copy()
        x[-k:] *= np.linspace(1.0, 0.0, k, dtype="float32")[:, None]
    return x


def render(job: Job) -> Path:
    sr = job.sr
    inst, _ = audio.read(job.path("instrumental"), sr=sr, channels=2)
    voc, _ = audio.read(job.path("vocals"), sr=sr, channels=2)
    n = min(len(inst), len(voc))
    inst, voc = inst[:n], voc[:n]

    dubbed = [s for s in job.speech_segments() if s.fitted_path and Path(s.fitted_path).exists()]
    starts = sorted(s.start for s in job.segments if s.kind != "skip")

    placed: list[tuple[float, float, np.ndarray]] = []
    for s in dubbed:
        line, _ = audio.read(s.fitted_path, sr=sr, channels=2)
        # Never let a line run into the next line (of any kind): cut + fade.
        nxt = next((t for t in starts if t > s.start + 1e-3), None)
        if nxt is not None and s.start + len(line) / sr > nxt:
            line = _fade_out(line[: max(0, int((nxt - s.start) * sr))], sr)
            s.notes.append("cut at next line")
        placed.append((s.start, s.start + len(line) / sr, line))

    # Mute the original voice under the whole dubbed line, including any
    # time it borrowed past the original line's end.
    mask = keep_mask(n, sr, [(st, max(en, s.end)) for (st, en, _), s in zip(placed, dubbed)])
    out = inst + voc * mask[:, None]
    for st, _, line in placed:
        a = int(st * sr)
        b = min(n, a + len(line))
        if b > a:
            out[a:b] += line[: b - a]

    out = _match_program_loudness(out, job, sr)
    dst = job.wd / "dub_mix.wav"
    audio.write(dst, out, sr)
    job.paths["dub_mix"] = str(dst)
    job.save()
    return dst


def _match_program_loudness(out: np.ndarray, job: Job, sr: int) -> np.ndarray:
    """Bring the whole mix to the original clip's integrated loudness, then
    catch peaks with a limiter at -1 dBFS."""
    import pedalboard
    import pyloudnorm

    orig, _ = audio.read(job.path("clip"), sr=sr, channels=2)
    if min(len(orig), len(out)) >= sr // 2:          # meter needs >= 0.4 s
        meter = pyloudnorm.Meter(sr)
        target = meter.integrated_loudness(orig)
        current = meter.integrated_loudness(out)
        if np.isfinite(target) and np.isfinite(current):
            out = audio.gain_db(out, float(np.clip(target - current, -12, 12)))
    lim = pedalboard.Pedalboard([pedalboard.Limiter(threshold_db=-1.0, release_ms=100)])
    return np.ascontiguousarray(lim(np.ascontiguousarray(out.T), sr).T)


def mux(job: Job, out_path: Path | None = None) -> Path:
    """Write a video with the English dub as track 1 and the original
    Japanese audio as track 2. The source file is only read."""
    out_path = out_path or job.wd / "dubbed.mp4"
    head = ["ffmpeg", "-y", "-ss", f"{job.clip_start:.3f}"]
    if job.clip_dur is not None:
        head += ["-t", f"{job.clip_dur:.3f}"]
    head += ["-i", job.source, "-i", str(job.path("dub_mix")), "-i", str(job.path("clip")),
             "-map", "0:v:0", "-map", "1:a", "-map", "2:a"]
    tail = ["-c:a", "aac", "-b:a", "192k", "-shortest",
            "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=English (AI dub)",
            "-metadata:s:a:1", "language=jpn", "-metadata:s:a:1", "title=Japanese (original)",
            "-disposition:a:0", "default", "-disposition:a:1", "0", str(out_path)]
    gpu = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21"]
    cpu = ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    res = subprocess.run(head + gpu + tail, capture_output=True)
    if res.returncode != 0:                      # no NVENC available: fall back to CPU
        subprocess.run(head + cpu + tail, check=True, capture_output=True)
    job.paths["dubbed_video"] = str(out_path)
    job.save()
    return out_path
