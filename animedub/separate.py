"""Stage 1: cut the chosen clip out of the episode and split it into stems.

The vocal stem is what every later stage works on (VAD, ASR, level reference)
and the instrumental stem is what the English dub is mixed on top of, so the
original music and SFX survive untouched. The source video is only ever read.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
from pathlib import Path

from .gpulock import gpu_lock
from .manifest import Job
from . import settings

MODELS = Path(os.environ.get("ANIMEDUB_MODELS", Path.home() / ".cache" / "animedub-models"))
SEPARATOR_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
SR = 48000
# The model's own default runs every chunk 8 times (num_overlap 8): ~1.1x real
# time on an RTX 5060 Laptop. Overlap 4 + autocast measured on a 90 s clip:
# 101.8 s -> 42.7 s, output 70 dB SNR against the default (identical to the ear).
# Overlap 2 was 21.7 s but only 33.8 dB SNR, so it is not the default.
MDXC_PARAMS = {"segment_size": 256, "override_model_segment_size": False,
               "batch_size": None, "overlap": 4, "pitch_shift": 0}


def _prep_signature(job: Job) -> dict:
    """Include separation parameters so resumed jobs never reuse mismatched stems."""
    return {"source": job.source, "clip_start": job.clip_start, "clip_dur": job.clip_dur,
            "overlap": settings.get(job, "sep_overlap")}


def extract_clip(job: Job, dest: Path) -> None:
    """Accurate cut of the first audio stream at 48 kHz stereo PCM.

    `-ss` goes before `-i` (fast seek); re-encoding to PCM keeps it
    sample-accurate, so the clip timeline matches the source timeline.
    """
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           "-ss", f"{job.clip_start:.3f}", "-i", job.source]
    if job.clip_dur is not None:
        cmd += ["-t", f"{job.clip_dur:.3f}"]
    cmd += ["-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s16le", str(dest)]
    subprocess.run(cmd, check=True)


def _stem(files: list[str], name: str, wd: Path, out: Path) -> bool:
    """Move the stem the separator wrote under its own name to `out`.

    Names depend on the model ("clip_(Vocals)_model_bs_roformer_ep_317_sdr_12.wav")
    and the model id may be truncated, so match on the stem tag, not the whole name.
    The library returns paths relative to output_dir, hence the join.
    With `files` empty, look in the workdir for stems a crashed run left behind.
    """
    tag = f"({name})"
    found = [Path(f) if Path(f).is_absolute() else wd / f for f in files] or \
        sorted(wd.glob(f"*{tag}*.wav"))
    for p in found:
        if tag in p.name and p.exists():
            p.replace(out)
            return True
    return False


def prepare(job: Job) -> None:
    """Produce clip.wav, vocals.wav and instrumental.wav in the job workdir."""
    wd = job.wd
    wd.mkdir(parents=True, exist_ok=True)
    clip, vocals, inst = wd / "clip.wav", wd / "vocals.wav", wd / "instrumental.wav"
    job.paths.update(clip=str(clip), vocals=str(vocals), instrumental=str(inst))

    overlap = settings.get(job, "sep_overlap")
    meta = _prep_signature(job)
    prep_path = wd / "prep.json"
    try:
        prev = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else None
    except (OSError, json.JSONDecodeError):
        prev = None
    if prev is not None and "overlap" not in prev:
        prev = {**prev, "overlap": MDXC_PARAMS["overlap"]}   # stems made before the flag existed
    if prev != meta:
        # Source or clip window changed (or no prep record yet): remove stale stems only.
        for p in (clip, vocals, inst):
            p.unlink(missing_ok=True)

    if not clip.exists():
        extract_clip(job, clip)
    for name, out in (("Vocals", vocals), ("Instrumental", inst)):
        if not out.exists():
            _stem([], name, wd, out)               # adopt stems from a crashed run
    if vocals.exists() and inst.exists():          # resumable: separation already done
        prep_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        job.save()
        return

    import torch
    from audio_separator.separator import Separator

    with gpu_lock("separate"):
        sep = Separator(model_file_dir=str(MODELS / "separator"), output_dir=str(wd),
                        output_format="WAV", log_level=30,
                        use_autocast=True, mdxc_params={**MDXC_PARAMS, "overlap": overlap})
        try:
            sep.load_model(SEPARATOR_MODEL)
            files = sep.separate(str(clip))
        finally:
            del sep
            gc.collect()
            torch.cuda.empty_cache()
    if not (_stem(files, "Vocals", wd, vocals) and _stem(files, "Instrumental", wd, inst)):
        raise RuntimeError(f"separator produced no stems in {wd}: {files}")
    prep_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    job.save()
