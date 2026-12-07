"""Evaluate an AnimeDub job against an official English dub of the same episode.

Separates the reference audio window and our dub mix with the same Roformer
model so background preservation, timing, loudness, speaker timbre, prosody,
and translation quality can be measured side by side and checked by ear in an
A/B MP4.
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlation_lags, correlate

from . import asr, audio, segment, separate, speakers
from .gpulock import gpu_lock
from .manifest import Job

ALIGN_SR = 8000
ALIGN_MAX_LAG_S = 2.0
ALIGN_THRESHOLD_MS = 40.0
PROSODY_SR = 16000
F0_MIN_HZ = 70.0
F0_MAX_HZ = 600.0
ENERGY_HOP_S = 0.020
ENERGY_POINTS = 50
IOU_STEP_S = 0.010


def find_lag(
    job_inst: np.ndarray,
    ref_inst: np.ndarray,
    sr: int = ALIGN_SR,
    max_lag_s: float = ALIGN_MAX_LAG_S,
) -> tuple[float, float]:
    """Return (lag_ms, peak_norm_corr) aligning ref_inst onto job_inst.

    Positive lag_ms means ref_inst happens later than job_inst, so shifting
    ref_inst earlier by lag_ms aligns the two timelines.
    """
    j = audio.mono(np.asarray(job_inst, dtype=np.float64))
    r = audio.mono(np.asarray(ref_inst, dtype=np.float64))
    if len(j) == 0 or len(r) == 0:
        return 0.0, 0.0
    if float(np.sum(j ** 2)) <= 1e-18 or float(np.sum(r ** 2)) <= 1e-18:
        return 0.0, 0.0

    corr = correlate(r, j, mode="full", method="fft")
    lags = correlation_lags(len(r), len(j), mode="full")
    max_samples = int(round(max_lag_s * sr))
    keep = np.abs(lags) <= max_samples
    if not np.any(keep):
        return 0.0, 0.0

    lags_k = lags[keep]
    corr_k = corr[keep]

    cs_r = np.concatenate([[0.0], np.cumsum(r ** 2)])
    cs_j = np.concatenate([[0.0], np.cumsum(j ** 2)])
    r_start = np.maximum(0, lags_k)
    j_start = np.maximum(0, -lags_k)
    ov_len = np.minimum(len(r) - r_start, len(j) - j_start)
    e_r = cs_r[r_start + ov_len] - cs_r[r_start]
    e_j = cs_j[j_start + ov_len] - cs_j[j_start]
    denom = np.sqrt(np.maximum(e_r * e_j, 0.0))
    norm_corr = np.where((ov_len > 0) & (denom > 1e-12), corr_k / np.maximum(denom, 1e-12), 0.0)

    best = int(np.argmax(norm_corr))
    lag_ms = float(lags_k[best] * 1000.0 / sr)
    if abs(lag_ms) < 1e-9:
        lag_ms = 0.0
    return lag_ms, float(norm_corr[best])


def shift_audio(x: np.ndarray, sr: int, lag_ms: float) -> np.ndarray:
    """Shift `x` earlier by `lag_ms` (positive removes head, negative prepends silence)."""
    k = int(round(lag_ms / 1000.0 * sr))
    if k == 0 or len(x) == 0:
        return x
    if abs(k) >= len(x):
        return np.zeros_like(x)
    pad_shape = (abs(k),) + x.shape[1:]
    zeros = np.zeros(pad_shape, dtype=x.dtype)
    if k > 0:
        return np.concatenate([x[k:], zeros], axis=0)
    return np.concatenate([zeros, x[: len(x) - abs(k)]], axis=0)


def snr_db(
    ref: np.ndarray,
    est: np.ndarray,
    spans: list[tuple[float, float]] | None = None,
    sr: int = 48000,
) -> float | None:
    """Signal-to-noise ratio in dB: 10*log10(sum(ref^2) / sum((ref - est)^2))."""
    n = min(len(ref), len(est))
    if n == 0:
        return None
    r = np.asarray(ref[:n], dtype=np.float64).reshape(n, -1)
    e = np.asarray(est[:n], dtype=np.float64).reshape(n, -1)
    if spans is not None:
        mask = np.zeros(n, dtype=bool)
        for s, end in spans:
            a = max(0, int(round(s * sr)))
            b = min(n, int(round(end * sr)))
            if b > a:
                mask[a:b] = True
        if not np.any(mask):
            return None
        r = r[mask]
        e = e[mask]
    sig = float(np.sum(r ** 2))
    if sig <= 1e-18:
        return None
    err = float(np.sum((r - e) ** 2))
    if err <= 1e-18:
        return 120.0
    return float(10.0 * np.log10(sig / err))


def match_lines(
    our_spans: list[tuple[float, float]],
    ref_spans: list[tuple[float, float]],
) -> list[int | None]:
    """Match each span in `our_spans` to the `ref_spans` index with largest overlap."""
    matches: list[int | None] = []
    for os_, oe in our_spans:
        best_idx: int | None = None
        best_ov = 0.0
        for j, (rs, re_) in enumerate(ref_spans):
            ov = min(oe, re_) - max(os_, rs)
            if ov > best_ov:
                best_ov = ov
                best_idx = j
        matches.append(best_idx)
    return matches


def _rasterize(spans: list[tuple[float, float]], n: int, step: float) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for s, e in spans:
        if e <= s:
            continue
        a = max(0, int(round(s / step)))
        b = min(n, int(round(e / step)))
        if b > a:
            mask[a:b] = True
    return mask


def span_iou(
    spans_a: list[tuple[float, float]],
    spans_b: list[tuple[float, float]],
    duration: float,
    step: float = IOU_STEP_S,
) -> float:
    """Intersection over Union of two span lists over [0, duration] at `step` s bins."""
    n = max(1, int(round(max(duration, step) / step)))
    ma = _rasterize(spans_a, n, step)
    mb = _rasterize(spans_b, n, step)
    union = int(np.sum(ma | mb))
    if union == 0:
        return 1.0
    return float(np.sum(ma & mb) / union)


def pearson_r(xs: list[float | None], ys: list[float | None]) -> float | None:
    """Pearson correlation over paired finite non-None values."""
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)
    ]
    if len(pairs) < 2:
        return None
    a = np.array([p[0] for p in pairs], dtype=np.float64)
    b = np.array([p[1] for p in pairs], dtype=np.float64)
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def f0_range_semitones(
    x16k_mono: np.ndarray,
    sr: int = PROSODY_SR,
    fmin: float = F0_MIN_HZ,
    fmax: float = F0_MAX_HZ,
) -> float | None:
    """Voiced f0 spread (p95 - p5) in semitones using librosa.pyin."""
    import librosa

    y = audio.mono(np.asarray(x16k_mono, dtype=np.float32))
    if len(y) < 512:
        return None
    if len(y) < 2048:
        y = np.pad(y, (0, 2048 - len(y)))
    f0, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
    valid = f0[np.isfinite(f0) & (f0 > 0)]
    if len(valid) < 2:
        return None
    st = 12.0 * np.log2(valid)
    return float(np.percentile(st, 95) - np.percentile(st, 5))


def energy_contour_corr(
    x_a: np.ndarray,
    x_b: np.ndarray,
    sr: int = PROSODY_SR,
    hop_sec: float = ENERGY_HOP_S,
    n_points: int = ENERGY_POINTS,
) -> float | None:
    """Pearson correlation between two lines' 20 ms dB energy contours resampled to 50 points."""
    db_a = audio.frame_rms_db(x_a, sr, win=hop_sec)
    db_b = audio.frame_rms_db(x_b, sr, win=hop_sec)
    if len(db_a) < 2 or len(db_b) < 2:
        return None
    ta = np.interp(np.linspace(0.0, 1.0, n_points), np.linspace(0.0, 1.0, len(db_a)), db_a)
    tb = np.interp(np.linspace(0.0, 1.0, n_points), np.linspace(0.0, 1.0, len(db_b)), db_b)
    sa, sb = float(np.std(ta)), float(np.std(tb))
    if sa < 1e-12 or sb < 1e-12:
        return None
    return float(np.corrcoef(ta, tb)[0, 1])


def _char_ngrams(text: str, n: int) -> Counter[str]:
    s = re.sub(r"\s+", "", text)
    if len(s) < n:
        return Counter()
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF++-lite: character n-grams 1..max_n, F_beta with beta=2 on a 0-100 scale."""
    return corpus_chrf([hyp], [ref], max_n=max_n, beta=beta)


def corpus_chrf(hyps: list[str], refs: list[str], max_n: int = 6, beta: float = 2.0) -> float:
    """Corpus-level chrF (character n-grams 1..max_n, beta=2, 0-100 scale)."""
    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_n + 1):
        ov_total = 0
        hyp_total = 0
        ref_total = 0
        for h, r in zip(hyps, refs):
            hg = _char_ngrams(h, n)
            rg = _char_ngrams(r, n)
            ov_total += sum((hg & rg).values())
            hyp_total += sum(hg.values())
            ref_total += sum(rg.values())
        if hyp_total == 0 and ref_total == 0:
            continue
        precisions.append(ov_total / hyp_total if hyp_total > 0 else 0.0)
        recalls.append(ov_total / ref_total if ref_total > 0 else 0.0)
    if not precisions:
        return 100.0 if all(not re.sub(r"\s+", "", h) and not re.sub(r"\s+", "", r) for h, r in zip(hyps, refs)) else 0.0
    p = float(np.mean(precisions))
    r = float(np.mean(recalls))
    if p + r <= 0.0:
        return 0.0
    b2 = beta * beta
    return float(100.0 * (1.0 + b2) * p * r / (b2 * p + r))


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def _ensure_stems(job: Job, ref_video: Path, ref_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Extract and separate the reference window and dub_mix.wav, caching under `ref_dir`."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_clip = ref_dir / "clip.wav"
    ref_vocals = ref_dir / "vocals.wav"
    ref_inst = ref_dir / "instrumental.wav"
    our_inst = ref_dir / "our_inst.wav"

    ref_meta = {
        "source": str(ref_video.resolve()),
        "clip_start": job.clip_start,
        "clip_dur": job.clip_dur,
    }
    ref_meta_path = ref_dir / "prep.json"
    if _load_json(ref_meta_path) != ref_meta:
        for p in (ref_clip, ref_vocals, ref_inst):
            p.unlink(missing_ok=True)
    if not ref_clip.exists():
        ref_job = Job(source=str(ref_video.resolve()), clip_start=job.clip_start,
                      clip_dur=job.clip_dur, workdir=str(ref_dir))
        separate.extract_clip(ref_job, ref_clip)

    dub_mix_path = job.path("dub_mix")
    st = dub_mix_path.stat()
    our_meta = {
        "dub_mix": str(dub_mix_path.resolve()),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }
    our_meta_path = ref_dir / "our_prep.json"
    if _load_json(our_meta_path) != our_meta:
        our_inst.unlink(missing_ok=True)

    need_ref = not (ref_vocals.exists() and ref_inst.exists())
    need_our = not our_inst.exists()
    if need_ref or need_our:
        import torch
        from audio_separator.separator import Separator

        with gpu_lock("evaluate-sep"):
            sep = Separator(
                model_file_dir=str(separate.MODELS / "separator"),
                output_dir=str(ref_dir),
                output_format="WAV",
                log_level=30,
                use_autocast=True,
                mdxc_params=separate.MDXC_PARAMS,
            )
            try:
                sep.load_model(separate.SEPARATOR_MODEL)
                if need_ref:
                    files = sep.separate(str(ref_clip))
                    if not (
                        separate._stem(files, "Vocals", ref_dir, ref_vocals)
                        and separate._stem(files, "Instrumental", ref_dir, ref_inst)
                    ):
                        raise RuntimeError(f"separator produced no reference stems in {ref_dir}: {files}")
                    ref_meta_path.write_text(json.dumps(ref_meta, ensure_ascii=False, indent=2), encoding="utf-8")
                if need_our:
                    files = sep.separate(str(dub_mix_path))
                    tmp_voc = ref_dir / "our_vocals_tmp.wav"
                    if not separate._stem(files, "Instrumental", ref_dir, our_inst):
                        raise RuntimeError(f"separator produced no dub_mix instrumental in {ref_dir}: {files}")
                    separate._stem(files, "Vocals", ref_dir, tmp_voc)
                    tmp_voc.unlink(missing_ok=True)
                    our_meta_path.write_text(json.dumps(our_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            finally:
                del sep
                gc.collect()
                torch.cuda.empty_cache()
    else:
        if not ref_meta_path.exists():
            ref_meta_path.write_text(json.dumps(ref_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if not our_meta_path.exists():
            our_meta_path.write_text(json.dumps(our_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return ref_clip, ref_vocals, ref_inst, our_inst


def transcribe_en(x16k_mono: np.ndarray, spans: list[tuple[float, float]]) -> list[str]:
    """Transcribe each (start, end) span from 16 kHz mono audio with openai/whisper-small."""
    if not spans:
        return []
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    x16 = audio.mono(x16k_mono)
    out_texts: list[str] = []
    with gpu_lock("evaluate-whisper"):
        proc = WhisperProcessor.from_pretrained(asr.LANG_MODEL)
        model = WhisperForConditionalGeneration.from_pretrained(
            asr.LANG_MODEL, dtype=torch.float16
        ).to("cuda")
        try:
            for s, e in spans:
                clip = audio.slice_sec(x16, 16000, s, min(e, s + 29.5))
                if len(clip) == 0:
                    out_texts.append("")
                    continue
                inp = proc(clip, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
                with torch.no_grad():
                    ids = model.generate(
                        inp.input_features.to("cuda", torch.float16),
                        attention_mask=inp.attention_mask.to("cuda"),
                        language="en",
                        task="transcribe",
                    )
                text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
                out_texts.append(text)
        finally:
            del model, proc
            gc.collect()
            torch.cuda.empty_cache()
    return out_texts


def mux_ab(job: Job, ref_clip_path: Path, out_path: Path) -> Path:
    """Write ab.mp4 with tracks: 1 AnimeDub (ours), 2 Official English dub, 3 Japanese original."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dur = job.clip_dur if job.clip_dur is not None else sf.info(str(job.path("clip"))).duration
    head = [
        "ffmpeg", "-y", "-ss", f"{job.clip_start:.3f}",
        "-i", job.source,
        "-i", str(job.path("dub_mix")),
        "-i", str(ref_clip_path),
        "-i", str(job.path("clip")),
        "-map", "0:v:0", "-map", "1:a", "-map", "2:a", "-map", "3:a",
        "-map_chapters", "-1", "-map_metadata", "-1",
        "-t", f"{dur:.3f}",
    ]
    tail = [
        "-c:a", "aac", "-b:a", "192k",
        "-metadata:s:a:0", "language=eng", "-metadata:s:a:0", "title=AnimeDub (ours)",
        "-metadata:s:a:1", "language=eng", "-metadata:s:a:1", "title=Official English dub",
        "-metadata:s:a:2", "language=jpn", "-metadata:s:a:2", "title=Japanese original",
        "-disposition:a:0", "default", "-disposition:a:1", "0", "-disposition:a:2", "0",
        str(out_path),
    ]
    gpu = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21"]
    cpu = ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
    res = subprocess.run(head + gpu + tail, capture_output=True)
    if res.returncode != 0:
        subprocess.run(head + cpu + tail, check=True, capture_output=True)
    return out_path


def _clean_num(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), ndigits)


def _mean_opt(vals: list[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(xs)) if xs else None


def _fmt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _md_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def _build_markdown(report: dict) -> str:
    meta = report["meta"]
    s = report["summary"]
    al = s["alignment"]
    bg = s["background"]
    tm = s["timing"]
    ld = s["loudness"]
    vc = s["voice"]
    pr = s["prosody"]
    tr = s["translation"]

    lines: list[str] = [
        "# AnimeDub Evaluation Report",
        "",
        f"- **Job workdir:** `{meta['workdir']}`",
        f"- **Reference video:** `{meta['reference_video']}`",
        f"- **Window:** start `{meta['clip_start']:.3f}s`, duration `{meta['clip_dur']:.3f}s`",
        f"- **Lines:** {tm['dubbed_lines']} dubbed, {tm['matched_lines']} matched to {tm['ref_lines']} reference VAD lines ({tm['unmatched_lines']} unmatched)",
        "",
        "## Summary",
        "",
        "| Metric | Value | Meaning |",
        "| --- | --- | --- |",
        f"| Alignment lag | {_fmt(al['lag_ms'], '+.1f', ' ms')} (r = {_fmt(al['peak_corr'], '.3f')}) | Time offset of reference vs job instrumental; shifted={al['shifted']} (threshold ±40 ms). |",
        f"| Background SNR (ours vs orig inst) | {_fmt(bg['our_snr_db'], '.2f', ' dB')} | How cleanly the original music/SFX survives under our dubbed lines (higher = less bleed/damage). |",
        f"| Background SNR (official vs orig inst) | {_fmt(bg['ref_snr_db'], '.2f', ' dB')} | Official dub's own instrumental SNR baseline over the same dubbed spans. |",
        f"| Background SNR, whole clip (ours / official) | {_fmt(bg.get('our_snr_db_whole'), '.2f', ' dB')} / {_fmt(bg.get('ref_snr_db_whole'), '.2f', ' dB')} | The same over the whole clip, including the stretches between lines. |",
        f"| Timing: median / p90 \\|onset diff\\| | {_fmt(tm['onset_abs_median_ms'], '.1f', ' ms')} / {_fmt(tm['onset_abs_p90_ms'], '.1f', ' ms')} | How closely our line starts align with the official English dub line starts. |",
        f"| Timing: median duration ratio | {_fmt(tm['dur_ratio_ref_median'], '.3f')} vs ref / {_fmt(tm['dur_ratio_ja_median'], '.3f')} vs JA | Ratio of our fitted line length to the official dub and original Japanese lengths (1.0 = exact match). |",
        f"| Timing: voiced-time IoU (10 ms) | {_fmt(tm['iou_ours_vs_ref'], '.3f')} vs ref / {_fmt(tm['iou_ours_vs_ja'], '.3f')} vs JA | Fraction of total voiced timeline shared between our placed lines and the official dub / Japanese. |",
        f"| Program loudness (LUFS) | Orig {_fmt(ld['orig_lufs'], '.2f')}, Ours {_fmt(ld['our_lufs'], '.2f')} ({_fmt(ld['our_diff_lufs'], '+.2f')}), Ref {_fmt(ld['ref_lufs'], '.2f')} ({_fmt(ld['ref_diff_lufs'], '+.2f')}) | Overall integrated loudness of each full mix and its shift relative to the Japanese original. |",
        f"| Line loudness MAE & correlation | {_fmt(ld['mae_db_vs_ja'], '.2f', ' dB')} vs JA (r = {_fmt(ld['pearson_r_vs_ja'], '.3f')}), {_fmt(ld['mae_db_vs_ref'], '.2f', ' dB')} vs ref | Active-level error across lines; high Pearson r shows quiet whispers stay quiet and shouts stay loud. |",
        f"| Voice similarity (ECAPA cosine) | {_fmt(vc['mean_cos_vs_ja'], '.3f')} vs JA / {_fmt(vc['mean_cos_vs_ref'], '.3f')} vs ref | Average speaker-embedding cosine similarity to the Japanese actor (cloning fidelity) and official dub actor. |",
        f"| Prosody: f0 range corr / energy corr | f0 r = {_fmt(pr['f0_range_corr_vs_ja'], '.3f')} / energy r = {_fmt(pr['energy_contour_corr_mean'], '.3f')} | Correlation of pitch spread (semitones) and 50-point dynamic energy contour between our lines and Japanese. |",
        f"| Translation: chrF / word ratio | {_fmt(tr['corpus_chrf'], '.2f')} (mean {_fmt(tr['mean_line_chrf'], '.2f')}) / {_fmt(tr['word_count_ratio'], '.3f')}x | Character n-gram similarity (0-100) to the Whisper-transcribed official dub, and our word count divided by theirs. |",
        "",
        "## Voice Similarity by Speaker",
        "",
        "| Speaker | Matched lines | Mean cos (ours vs JA) | Mean cos (ours vs ref) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for sid, info in sorted(vc["per_speaker"].items()):
        lines.append(
            f"| {sid} | {info['lines']} | {_fmt(info['mean_cos_vs_ja'], '.3f')} | {_fmt(info['mean_cos_vs_ref'], '.3f')} |"
        )
    if not vc["per_speaker"]:
        lines.append("| (none) | 0 | N/A | N/A |")

    lines += [
        "",
        "## Per-Line Metrics",
        "",
        "| ID | Spk | Our Span (s) | Ref Span (s) | Onset (ms) | Dur/Ref | Dur/JA | Ours dB | JA dB | Ref dB | Cos JA | Cos Ref | f0 Range (st) Our/JA/Ref | Energy r | chrF | Words Our/Ref |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for row in report["lines"]:
        if not row["matched"]:
            continue
        f0_str = f"{_fmt(row['our_f0_range_st'], '.1f')} / {_fmt(row['ja_f0_range_st'], '.1f')} / {_fmt(row['ref_f0_range_st'], '.1f')}"
        w_str = f"{row['our_words']} / {row['ref_words']}"
        lines.append(
            f"| {row['id']} | {row['speaker'] or '-'} | {row['our_start']:.2f}-{row['our_end']:.2f} | "
            f"{row['ref_start']:.2f}-{row['ref_end']:.2f} | {_fmt(row['onset_diff_ms'], '+.0f')} | "
            f"{_fmt(row['dur_ratio_ref'], '.2f')} | {_fmt(row['dur_ratio_ja'], '.2f')} | "
            f"{_fmt(row['our_db'], '.1f')} | {_fmt(row['ja_db'], '.1f')} | {_fmt(row['ref_db'], '.1f')} | "
            f"{_fmt(row['cos_vs_ja'], '.3f')} | {_fmt(row['cos_vs_ref'], '.3f')} | "
            f"{f0_str} | {_fmt(row['energy_contour_corr'], '.3f')} | {_fmt(row['chrf'], '.1f')} | {w_str} |"
        )

    lines += [
        "",
        "## Translation Comparison",
        "",
        "| ID | Spk | Japanese | AnimeDub (ours) | Official English (Whisper) | chrF | Word Ratio |",
        "| ---: | --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in report["lines"]:
        if not row["matched"]:
            continue
        lines.append(
            f"| {row['id']} | {row['speaker'] or '-'} | {_md_cell(row['ja'])} | "
            f"{_md_cell(row['our_en'])} | {_md_cell(row['ref_en'])} | "
            f"{_fmt(row['chrf'], '.1f')} | {_fmt(row['word_ratio'], '.2f')} |"
        )

    unmatched = [r for r in report["lines"] if not r["matched"]]
    if unmatched:
        lines += [
            "",
            "## Unmatched Dubbed Lines",
            "",
            "| ID | Spk | Our Span (s) | Japanese | AnimeDub (ours) |",
            "| ---: | --- | --- | --- | --- |",
        ]
        for row in unmatched:
            lines.append(
                f"| {row['id']} | {row['speaker'] or '-'} | {row['our_start']:.2f}-{row['our_end']:.2f} | "
                f"{_md_cell(row['ja'])} | {_md_cell(row['our_en'])} |"
            )

    lines.append("")
    return "\n".join(lines)


def compare(job_dir: str | Path, ref_video: str | Path, out_dir: str | Path | None = None) -> dict:
    """Run full 7-step comparison of a finished AnimeDub job against an official dub video."""
    import pyloudnorm

    job = Job.load(job_dir)
    ref_video_path = Path(ref_video).resolve()
    out = Path(out_dir).resolve() if out_dir else (job.wd / "eval")
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = out / "ref"

    sr = job.sr
    ref_clip_path, ref_vocals_path, ref_inst_path, our_inst_path = _ensure_stems(job, ref_video_path, ref_dir)

    # 0. Alignment (mono @ 8 kHz, +/- 2 s)
    job_inst_8k, _ = audio.read(job.path("instrumental"), sr=ALIGN_SR, channels=1)
    ref_inst_8k, _ = audio.read(ref_inst_path, sr=ALIGN_SR, channels=1)
    lag_ms, peak_corr = find_lag(job_inst_8k, ref_inst_8k, sr=ALIGN_SR, max_lag_s=ALIGN_MAX_LAG_S)
    shifted = abs(lag_ms) > ALIGN_THRESHOLD_MS

    ref_clip_sr, _ = audio.read(ref_clip_path, sr=sr, channels=2)
    ref_vocals_sr, _ = audio.read(ref_vocals_path, sr=sr, channels=1)
    ref_inst_sr, _ = audio.read(ref_inst_path, sr=sr, channels=2)

    if shifted:
        ref_clip_sr = shift_audio(ref_clip_sr, sr, lag_ms)
        ref_vocals_sr = shift_audio(ref_vocals_sr, sr, lag_ms)
        ref_inst_sr = shift_audio(ref_inst_sr, sr, lag_ms)
        aligned_ref_clip = ref_dir / "clip_aligned.wav"
        aligned_ref_vocals = ref_dir / "vocals_aligned.wav"
        audio.write(aligned_ref_clip, ref_clip_sr, sr)
        audio.write(aligned_ref_vocals, ref_vocals_sr, sr)
        vad_vocals_path = aligned_ref_vocals
        ab_ref_clip_path = aligned_ref_clip
    else:
        vad_vocals_path = ref_vocals_path
        ab_ref_clip_path = ref_clip_path

    # Load job audio at sr
    orig_clip_sr, _ = audio.read(job.path("clip"), sr=sr, channels=2)
    dub_mix_sr, _ = audio.read(job.path("dub_mix"), sr=sr, channels=2)
    job_inst_sr, _ = audio.read(job.path("instrumental"), sr=sr, channels=2)
    our_inst_sr, _ = audio.read(our_inst_path, sr=sr, channels=2)
    job_vocals_sr, _ = audio.read(job.path("vocals"), sr=sr, channels=1)

    clip_dur = float(job.clip_dur) if job.clip_dur is not None else len(orig_clip_sr) / sr

    # Dubbed speech lines (fitted_path set and existing)
    dubbed = [s for s in job.speech_segments() if s.fitted_path and Path(s.fitted_path).exists()]
    our_audios_sr: list[np.ndarray] = []
    our_spans: list[tuple[float, float]] = []
    ja_spans: list[tuple[float, float]] = []
    dubbed_mute_spans: list[tuple[float, float]] = []
    for s in dubbed:
        line_arr, _ = audio.read(s.fitted_path, sr=sr, channels=1)
        our_audios_sr.append(line_arr)
        dur_line = len(line_arr) / sr
        our_spans.append((s.start, s.start + dur_line))
        ja_spans.append((s.start, s.end))
        dubbed_mute_spans.append((s.start, max(s.end, s.start + dur_line)))

    # 1. Background preservation (restricted to dubbed line spans)
    our_snr = snr_db(job_inst_sr, our_inst_sr, spans=dubbed_mute_spans, sr=sr)
    ref_snr = snr_db(job_inst_sr, ref_inst_sr, spans=dubbed_mute_spans, sr=sr)
    our_snr_all = snr_db(job_inst_sr, our_inst_sr, sr=sr)
    ref_snr_all = snr_db(job_inst_sr, ref_inst_sr, sr=sr)

    # 2. Timing
    ref_regions = segment.merge(segment.vad_regions(str(vad_vocals_path)))
    matches = match_lines(our_spans, ref_regions)

    # 3. Loudness (program LUFS)
    meter = pyloudnorm.Meter(sr)
    orig_lufs = float(meter.integrated_loudness(orig_clip_sr)) if len(orig_clip_sr) >= sr // 2 else float("nan")
    our_lufs = float(meter.integrated_loudness(dub_mix_sr)) if len(dub_mix_sr) >= sr // 2 else float("nan")
    ref_lufs = float(meter.integrated_loudness(ref_clip_sr)) if len(ref_clip_sr) >= sr // 2 else float("nan")

    # 4. Voice (ECAPA on CPU)
    speakers.load_model("cpu")
    min_ecapa_samples = int(0.1 * speakers.EMBED_SR)

    # Prepare 16 kHz vocals for ECAPA, prosody, and Whisper
    job_vocals_16k = audio.resample(job_vocals_sr, sr, speakers.EMBED_SR)[:, 0]
    ref_vocals_16k = audio.resample(ref_vocals_sr, sr, speakers.EMBED_SR)[:, 0]

    # 6. Translation (Whisper-small on matched reference spans)
    matched_indices = [i for i, m in enumerate(matches) if m is not None]
    matched_ref_spans = [ref_regions[matches[i]] for i in matched_indices]  # type: ignore[index]
    ref_en_list = transcribe_en(ref_vocals_16k, matched_ref_spans)
    ref_en_by_idx = {i: txt for i, txt in zip(matched_indices, ref_en_list)}

    line_rows: list[dict] = []
    for idx, s in enumerate(dubbed):
        os_, oe = our_spans[idx]
        our_dur = oe - os_
        ja_dur = s.dur
        m_idx = matches[idx]
        if m_idx is None:
            line_rows.append({
                "id": s.id,
                "speaker": s.speaker,
                "matched": False,
                "our_start": round(os_, 3),
                "our_end": round(oe, 3),
                "our_dur": round(our_dur, 3),
                "ja_start": round(s.start, 3),
                "ja_end": round(s.end, 3),
                "ja_dur": round(ja_dur, 3),
                "ja": s.ja,
                "our_en": s.en,
            })
            continue

        rs, re_ = ref_regions[m_idx]
        ref_dur = re_ - rs
        onset_diff_ms = (os_ - rs) * 1000.0
        dur_ratio_ref = our_dur / ref_dur if ref_dur > 0 else None
        dur_ratio_ja = our_dur / ja_dur if ja_dur > 0 else None

        our_line_sr = our_audios_sr[idx][:, 0]
        ja_line_sr = audio.slice_sec(job_vocals_sr, sr, s.start, s.end)[:, 0]
        ref_line_sr = audio.slice_sec(ref_vocals_sr, sr, rs, re_)[:, 0]

        our_db = audio.active_level_db(our_line_sr, sr) if len(our_line_sr) else -120.0
        ja_db = audio.active_level_db(ja_line_sr, sr) if len(ja_line_sr) else -120.0
        ref_db = audio.active_level_db(ref_line_sr, sr) if len(ref_line_sr) else -120.0

        our_16k = audio.resample(our_line_sr[:, None], sr, speakers.EMBED_SR)[:, 0]
        ja_16k = audio.slice_sec(job_vocals_16k, speakers.EMBED_SR, s.start, s.end)
        ref_16k = audio.slice_sec(ref_vocals_16k, speakers.EMBED_SR, rs, re_)

        cos_ja: float | None = None
        cos_ref: float | None = None
        if len(our_16k) >= min_ecapa_samples:
            v_our = speakers.embed(our_16k)
            if len(ja_16k) >= min_ecapa_samples:
                v_ja = speakers.embed(ja_16k)
                cos_ja = float(np.dot(v_our, v_ja))
            if len(ref_16k) >= min_ecapa_samples:
                v_ref = speakers.embed(ref_16k)
                cos_ref = float(np.dot(v_our, v_ref))

        our_f0 = f0_range_semitones(our_16k, PROSODY_SR)
        ja_f0 = f0_range_semitones(ja_16k, PROSODY_SR)
        ref_f0 = f0_range_semitones(ref_16k, PROSODY_SR)
        e_corr = energy_contour_corr(our_16k, ja_16k, PROSODY_SR)

        ref_en = ref_en_by_idx[idx]
        line_chrf = chrf(s.en, ref_en)
        our_words = len(s.en.split())
        ref_words = len(ref_en.split())
        word_ratio = (our_words / ref_words) if ref_words > 0 else None

        line_rows.append({
            "id": s.id,
            "speaker": s.speaker,
            "matched": True,
            "ref_idx": m_idx,
            "our_start": round(os_, 3),
            "our_end": round(oe, 3),
            "our_dur": round(our_dur, 3),
            "ja_start": round(s.start, 3),
            "ja_end": round(s.end, 3),
            "ja_dur": round(ja_dur, 3),
            "ref_start": round(rs, 3),
            "ref_end": round(re_, 3),
            "ref_dur": round(ref_dur, 3),
            "onset_diff_ms": _clean_num(onset_diff_ms, 2),
            "dur_ratio_ref": _clean_num(dur_ratio_ref, 4),
            "dur_ratio_ja": _clean_num(dur_ratio_ja, 4),
            "our_db": _clean_num(our_db, 2),
            "ja_db": _clean_num(ja_db, 2),
            "ref_db": _clean_num(ref_db, 2),
            "cos_vs_ja": _clean_num(cos_ja, 4),
            "cos_vs_ref": _clean_num(cos_ref, 4),
            "our_f0_range_st": _clean_num(our_f0, 2),
            "ja_f0_range_st": _clean_num(ja_f0, 2),
            "ref_f0_range_st": _clean_num(ref_f0, 2),
            "energy_contour_corr": _clean_num(e_corr, 4),
            "ja": s.ja,
            "our_en": s.en,
            "ref_en": ref_en,
            "chrf": _clean_num(line_chrf, 2),
            "our_words": our_words,
            "ref_words": ref_words,
            "word_ratio": _clean_num(word_ratio, 3),
        })

    matched_rows = [r for r in line_rows if r["matched"]]
    abs_onsets = [abs(r["onset_diff_ms"]) for r in matched_rows if r["onset_diff_ms"] is not None]
    dr_refs = [r["dur_ratio_ref"] for r in matched_rows if r["dur_ratio_ref"] is not None]
    dr_jas = [r["dur_ratio_ja"] for r in matched_rows if r["dur_ratio_ja"] is not None]

    # Loudness summary over valid voiced lines
    valid_db_ja = [(r["our_db"], r["ja_db"]) for r in matched_rows if r["our_db"] > -90 and r["ja_db"] > -90]
    valid_db_ref = [(r["our_db"], r["ref_db"]) for r in matched_rows if r["our_db"] > -90 and r["ref_db"] > -90]
    mae_ja = float(np.mean([abs(a - b) for a, b in valid_db_ja])) if valid_db_ja else None
    mae_ref = float(np.mean([abs(a - b) for a, b in valid_db_ref])) if valid_db_ref else None
    loudness_r = pearson_r([a for a, _ in valid_db_ja], [b for _, b in valid_db_ja])

    # Voice per-speaker summary
    per_speaker: dict[str, dict] = {}
    spk_groups: dict[str, list[dict]] = {}
    for r in matched_rows:
        sid = r["speaker"] or "unknown"
        spk_groups.setdefault(sid, []).append(r)
    for sid, rows_s in sorted(spk_groups.items()):
        per_speaker[sid] = {
            "lines": len(rows_s),
            "mean_cos_vs_ja": _clean_num(_mean_opt([r["cos_vs_ja"] for r in rows_s]), 4),
            "mean_cos_vs_ref": _clean_num(_mean_opt([r["cos_vs_ref"] for r in rows_s]), 4),
        }

    # Prosody summary
    f0_corr = pearson_r(
        [r["our_f0_range_st"] for r in matched_rows],
        [r["ja_f0_range_st"] for r in matched_rows],
    )
    e_corr_mean = _mean_opt([r["energy_contour_corr"] for r in matched_rows])

    # Translation summary
    if matched_rows:
        hyps = [r["our_en"] for r in matched_rows]
        refs = [r["ref_en"] for r in matched_rows]
        c_chrf = corpus_chrf(hyps, refs)
        m_chrf = _mean_opt([r["chrf"] for r in matched_rows])
        tot_our_w = sum(r["our_words"] for r in matched_rows)
        tot_ref_w = sum(r["ref_words"] for r in matched_rows)
        w_ratio = (tot_our_w / tot_ref_w) if tot_ref_w > 0 else None
    else:
        c_chrf = None
        m_chrf = None
        tot_our_w = 0
        tot_ref_w = 0
        w_ratio = None

    our_diff_lufs = (our_lufs - orig_lufs) if np.isfinite(our_lufs) and np.isfinite(orig_lufs) else None
    ref_diff_lufs = (ref_lufs - orig_lufs) if np.isfinite(ref_lufs) and np.isfinite(orig_lufs) else None

    ab_mp4_path = out / "ab.mp4"
    mux_ab(job, ab_ref_clip_path, ab_mp4_path)

    report_md_path = out / "report.md"
    report_json_path = out / "report.json"

    report = {
        "meta": {
            "workdir": str(job.wd),
            "source_video": job.source,
            "reference_video": str(ref_video_path),
            "clip_start": job.clip_start,
            "clip_dur": clip_dur,
            "sr": sr,
        },
        "summary": {
            "alignment": {
                "lag_ms": _clean_num(lag_ms, 2),
                "peak_corr": _clean_num(peak_corr, 4),
                "shifted": shifted,
            },
            "background": {
                "our_snr_db": _clean_num(our_snr, 3),
                "ref_snr_db": _clean_num(ref_snr, 3),
                "our_snr_db_whole": _clean_num(our_snr_all, 3),
                "ref_snr_db_whole": _clean_num(ref_snr_all, 3),
            },
            "timing": {
                "dubbed_lines": len(dubbed),
                "ref_lines": len(ref_regions),
                "matched_lines": len(matched_rows),
                "unmatched_lines": len(dubbed) - len(matched_rows),
                "onset_abs_median_ms": _clean_num(float(np.median(abs_onsets)) if abs_onsets else None, 2),
                "onset_abs_p90_ms": _clean_num(float(np.percentile(abs_onsets, 90)) if abs_onsets else None, 2),
                "dur_ratio_ref_median": _clean_num(float(np.median(dr_refs)) if dr_refs else None, 4),
                "dur_ratio_ja_median": _clean_num(float(np.median(dr_jas)) if dr_jas else None, 4),
                "iou_ours_vs_ref": _clean_num(span_iou(our_spans, ref_regions, clip_dur), 4),
                "iou_ours_vs_ja": _clean_num(span_iou(our_spans, ja_spans, clip_dur), 4),
            },
            "loudness": {
                "orig_lufs": _clean_num(orig_lufs, 3),
                "our_lufs": _clean_num(our_lufs, 3),
                "ref_lufs": _clean_num(ref_lufs, 3),
                "our_diff_lufs": _clean_num(our_diff_lufs, 3),
                "ref_diff_lufs": _clean_num(ref_diff_lufs, 3),
                "mae_db_vs_ja": _clean_num(mae_ja, 3),
                "mae_db_vs_ref": _clean_num(mae_ref, 3),
                "pearson_r_vs_ja": _clean_num(loudness_r, 4),
            },
            "voice": {
                "mean_cos_vs_ja": _clean_num(_mean_opt([r["cos_vs_ja"] for r in matched_rows]), 4),
                "mean_cos_vs_ref": _clean_num(_mean_opt([r["cos_vs_ref"] for r in matched_rows]), 4),
                "per_speaker": per_speaker,
            },
            "prosody": {
                "f0_range_corr_vs_ja": _clean_num(f0_corr, 4),
                "energy_contour_corr_mean": _clean_num(e_corr_mean, 4),
            },
            "translation": {
                "corpus_chrf": _clean_num(c_chrf, 2),
                "mean_line_chrf": _clean_num(m_chrf, 2),
                "our_words": tot_our_w,
                "ref_words": tot_ref_w,
                "word_count_ratio": _clean_num(w_ratio, 4),
            },
        },
        "lines": line_rows,
        "outputs": {
            "report_md": str(report_md_path),
            "report_json": str(report_json_path),
            "ab_mp4": str(ab_mp4_path),
            "ref_dir": str(ref_dir),
        },
    }

    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md_path.write_text(_build_markdown(report), encoding="utf-8")
    return report
