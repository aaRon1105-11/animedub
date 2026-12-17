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
MUTE_POST = 0.06     # and after its end (VAD already pads speech by 40 ms)
FADE = 0.02
KEEP_GAP = 0.01      # a mute never reaches closer than this to a line we keep
TRUE_PEAK_DB = -1.0


def keep_mask(n: int, sr: int, spans: list[tuple[float, float]]) -> np.ndarray:
    """Gain curve: 1 = keep original vocal, 0 = muted (replaced by dub)."""
    mask = np.ones(n, dtype="float32")
    if n <= 0:
        return mask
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
            if "cut at next line" not in s.notes:
                s.notes.append("cut at next line")
        placed.append((s.start, s.start + len(line) / sr, line))

    # Mute the original voice under the whole dubbed line, including any
    # time it borrowed past the original line's end, but never into a line
    # whose original audio we keep (a gasp, a skipped line, a failed dub).
    dubbed_ids = {s.id for s in dubbed}
    kept = sorted((k.start, k.end) for k in job.segments if k.id not in dubbed_ids)
    spans = []
    for (st, en, _), s in zip(placed, dubbed):
        a, b = st - MUTE_PRE, max(en, s.end) + MUTE_POST
        for ks, ke in kept:
            if ke <= st and ke + KEEP_GAP > a:
                a = ke + KEEP_GAP
            if ks >= s.start and ks - KEEP_GAP < b:
                b = ks - KEEP_GAP
        spans.append((a + MUTE_PRE, max(a + MUTE_PRE, b - MUTE_POST)))
    mask = keep_mask(n, sr, spans)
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
    """Bring the whole mix to the original clip's integrated loudness and keep
    true peaks under TRUE_PEAK_DB. Limiting lowers loudness a little, so the
    gain is re-measured after each limiter pass (two passes are enough)."""
    import pyloudnorm

    orig, _ = audio.read(job.path("clip"), sr=sr, channels=2)
    if min(len(orig), len(out)) < sr // 2:            # meter needs >= 0.4 s
        return limit(out, sr)
    meter = pyloudnorm.Meter(sr)
    target = meter.integrated_loudness(orig)
    src, total, res = out, 0.0, limit(out, sr)
    for _ in range(3):
        current = meter.integrated_loudness(res)
        if not (np.isfinite(target) and np.isfinite(current)) or abs(target - current) < 0.1:
            break
        total = float(np.clip(total + target - current, -12, 12))
        res = limit(audio.gain_db(src, total), sr)
    return res


LIMIT_ATTACK = 0.005      # look-ahead: gain is fully down when the peak arrives
LIMIT_HOLD = 0.050        # stay down this long after a peak (no pumping on bursts)
LIMIT_RELEASE = 0.080     # then ramp back up over this long


def _tp_envelope(x: np.ndarray, sr: int, chunk_sec: float = 10.0) -> np.ndarray:
    """Per-sample true-peak envelope: max |x| over channels and the 4
    oversampled points around each sample, computed in chunks to bound memory."""
    n, pad = int(chunk_sec * sr), 64
    env = np.empty(len(x), "float32")
    for i in range(0, len(x), n):
        a, b = max(0, i - pad), min(len(x), i + n + pad)
        up = np.max(np.abs(audio.resample(x[a:b], sr, sr * 4)), axis=1)
        k = min(len(x), i + n) - i
        off = (i - a) * 4
        seg = up[off: off + 4 * k]
        seg = np.pad(seg, (0, 4 * k - len(seg)), mode="edge")
        env[i:i + k] = np.maximum(seg.reshape(k, 4).max(axis=1), np.max(np.abs(x[i:i + k]), axis=1))
    return env


def true_peak(x: np.ndarray, sr: int) -> float:
    """4x-oversampled peak (linear)."""
    if len(x) == 0:
        return 0.0
    y = x[:, None] if x.ndim == 1 else x
    return float(_tp_envelope(y, sr).max())


def limit(x: np.ndarray, sr: int, ceiling_db: float = TRUE_PEAK_DB) -> np.ndarray:
    """Transparent look-ahead true-peak limiter: gain is only ever reduced,
    and only around peaks above the ceiling, so a mix with no peaks passes
    through bit-for-bit (no make-up gain, unlike pedalboard/JUCE's Limiter,
    which raised a dub mix by ~5 LU).

    The gain each sample needs is min(1, ceiling / true-peak envelope). It is
    spread by a running minimum over [n - hold, n + attack] and smoothed by a
    trailing moving average of `attack` samples; that average at a peak only
    covers samples whose minimum window contains the peak, so the peak is
    always fully limited. A slower release average on top only lowers gain
    further. Smoothing the gain can create new inter-sample overshoot of a
    few hundredths of a dB, so the result is re-checked (up to 3 passes)."""
    x = np.asarray(x, dtype="float32")
    if len(x) == 0:
        return x
    mono = x.ndim == 1
    y = x[:, None] if mono else x
    ceil = 10 ** ((ceiling_db - 0.05) / 20)
    att = max(1, int(LIMIT_ATTACK * sr))
    hold = int(LIMIT_HOLD * sr)
    rel = max(att, int(LIMIT_RELEASE * sr))

    def spread_smooth(g, look, back):
        # min over [n - back, n + look - 1], then mean over [n - look + 1, n]
        return _trailing_mean(_window_min(g, back, look - 1), look)

    for _ in range(3):
        env = _tp_envelope(y, sr)
        if env.max() <= 10 ** (ceiling_db / 20):
            break
        need = np.minimum(1.0, ceil / np.maximum(env, 1e-9)).astype("float32")
        g = np.minimum(spread_smooth(need, att, hold), spread_smooth(need, rel, hold))
        y = (y * g[:, None]).astype("float32")
    else:
        tp = true_peak(y, sr)                  # last resort, never seen in practice
        if tp > 10 ** (ceiling_db / 20):
            y = (y * (10 ** (ceiling_db / 20) / tp * 0.999)).astype("float32")
    return y[:, 0] if mono else y


def _window_min(g: np.ndarray, back: int, ahead: int) -> np.ndarray:
    """out[n] = min(g[n - back : n + ahead + 1]) (edges clamped)."""
    from scipy.ndimage import minimum_filter1d

    size = back + ahead + 1
    # minimum_filter1d centres the window at size // 2 + origin.
    origin = (size // 2) - back
    return minimum_filter1d(g, size=size, origin=origin, mode="nearest")


def _trailing_mean(g: np.ndarray, n: int) -> np.ndarray:
    """out[i] = mean(g[i - n + 1 : i + 1]), with g[<0] taken as g[0]."""
    c = np.concatenate([np.full(n, g[0], dtype="float64"), g.astype("float64")]).cumsum()
    return ((c[n:] - c[:-n]) / n).astype("float32")


def _has_video_stream(source: str) -> bool:
    """Probe for a video stream without assuming the input is a container."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=index", "-of", "csv=p=0", source]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 and bool((getattr(res, "stdout", "") or "").strip())


def mux(job: Job, out_path: Path | None = None) -> Path:
    """Write dubbed output with the English dub as track 1 and Japanese as track 2."""
    import soundfile as sf

    dur = job.clip_dur if job.clip_dur is not None else sf.info(str(job.path("clip"))).duration
    audio_tail = ["-c:a", "aac", "-b:a", "192k",
                  "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=English (AI dub)",
                  "-metadata:s:a:1", "language=jpn", "-metadata:s:a:1", "title=Japanese (original)",
                  "-disposition:a:0", "default", "-disposition:a:1", "0"]

    if not _has_video_stream(job.source):
        out_path = out_path or job.wd / "dubbed.m4a"
        head = ["ffmpeg", "-y", "-ss", f"{job.clip_start:.3f}",
                "-i", job.source, "-i", str(job.path("dub_mix")), "-i", str(job.path("clip")),
                "-map", "1:a", "-map", "2:a",
                "-map_chapters", "-1", "-map_metadata", "-1",
                "-t", f"{dur:.3f}"]
        subprocess.run(head + audio_tail + [str(out_path)], check=True, capture_output=True)
        job.paths["dubbed_video"] = str(out_path)
        job.paths["dubbed_audio"] = str(out_path)
        job.save()
        return out_path

    out_path = out_path or job.wd / "dubbed.mp4"
    head = ["ffmpeg", "-y", "-ss", f"{job.clip_start:.3f}",
            "-i", job.source, "-i", str(job.path("dub_mix")), "-i", str(job.path("clip")),
            "-map", "0:v:0", "-map", "1:a", "-map", "2:a",
            "-map_chapters", "-1", "-map_metadata", "-1",
            "-t", f"{dur:.3f}"]
    gpu = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21"]
    cpu = ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    res = subprocess.run(head + gpu + audio_tail + [str(out_path)], capture_output=True)
    if res.returncode != 0:
        subprocess.run(head + cpu + audio_tail + [str(out_path)], check=True, capture_output=True)
    job.paths["dubbed_video"] = str(out_path)
    job.save()
    return out_path
