"""Stage 2: transcribe each vocal line with anime-whisper, drop fake lines.

Whisper was not trained on singing: given an opening song or a noisy line it
enters a decoding loop ("フゥフゥフゥ…", or English lyrics heard as katakana).
Such lines are flagged and marked `skip` so the original Japanese audio stays
in the mix instead of a nonsense dub. Lines that survive are classified by
`segment.classify` (speech gets dubbed, screams keep their original audio).
"""
from __future__ import annotations

import gc
import os
import re

import numpy as np

from . import audio, music, segment, settings
from .gpulock import gpu_lock
from .manifest import Job, Segment

ASR_MODEL = "litagin/anime-whisper"
MAX_TOKENS_PER_SEC = 14      # a line cannot need more tokens than it has audio
TOKEN_PAD = 10               # room for punctuation / leading tokens
MAX_TOKENS_CAP = 440         # Whisper's generation budget; never exceed it
MAX_CPS = 14.0               # Japanese speech tops out well under this
KATAKANA_SHARE = 0.7         # English lyrics come back as mostly katakana
KATAKANA_MIN = 12
REPEAT_MIN = 5               # same 1-4 char unit this many times in a row

_PUNCT = re.compile(r"[\s。、，,.!！?？…‥〜~♪「」『』（）()\-―—・]+")
_KATAKANA = re.compile(r"[\u30a0-\u30ff\u31f0-\u31ff]")

_PIPE = None

# anime-whisper only knows Japanese and will happily "transcribe" an English
# dub into katakana nonsense (seen on a test file that turned out to carry
# English-dub audio). A general Whisper checks the language first.
LANG_MODEL = "openai/whisper-small"
LANG_SAMPLES = 8             # longest lines to vote with
MIN_JA_SHARE = 0.5


class WrongLanguageError(RuntimeError):
    pass


def detect_languages(x16: np.ndarray, regions: list[tuple[float, float]]) -> dict[str, int]:
    """Vote over the longest lines: {"ja": 6, "en": 2}. Call inside gpu_lock."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(LANG_MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(LANG_MODEL, dtype=torch.float16).to("cuda")
    votes: dict[str, int] = {}
    try:
        longest = sorted(regions, key=lambda r: r[0] - r[1])[:LANG_SAMPLES]
        for s, e in longest:
            clip = audio.slice_sec(x16, 16000, s, min(e, s + 29.0))[:, 0]   # Whisper window is 30 s
            feats = proc(clip, sampling_rate=16000, return_tensors="pt").input_features
            with torch.no_grad():
                tok = model.detect_language(feats.to("cuda", torch.float16))
            lang = proc.tokenizer.decode(tok[0]).strip("<|>")
            votes[lang] = votes.get(lang, 0) + 1
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return votes


def load_asr():
    """Cached anime-whisper pipeline (fp16 on GPU). Call inside gpu_lock."""
    global _PIPE
    if _PIPE is None:
        import torch
        from transformers import pipeline
        _PIPE = pipeline("automatic-speech-recognition", model=ASR_MODEL,
                         device="cuda", dtype=torch.float16)
    return _PIPE


def unload_asr() -> None:
    global _PIPE
    if _PIPE is not None:
        del _PIPE
        _PIPE = None
        gc.collect()
        import torch
        torch.cuda.empty_cache()


def hallucination_reason(text: str, dur: float, hit_bound: bool = False) -> str | None:
    """Why this line is probably not dubbing material, or None if it looks fine."""
    t = _PUNCT.sub("", text)
    if not t:
        return None
    for n in range(1, 5):
        for i in range(len(t) - n * REPEAT_MIN + 1):
            if t.startswith(t[i:i + n] * REPEAT_MIN, i):
                return "repeated loop"
    if dur > 0 and len(t) / dur > MAX_CPS:
        return "faster than speech"
    if hit_bound:
        return "hit token limit"
    kata = len(_KATAKANA.findall(t))
    if len(t) >= KATAKANA_MIN and kata / len(t) > KATAKANA_SHARE:
        return "katakana run (song?)"
    return None


def apply_guard(segs: list[Segment], reasons: list[str | None]) -> None:
    """Mark flagged lines skip, and whole runs of them (songs) skip as well."""
    for s, reason in zip(segs, reasons):
        if reason:
            s.kind = "skip"
            s.notes.append(f"asr: {reason}")
    for i in range(len(segs) - 3):
        if sum(r is not None for r in reasons[i:i + 4]) >= 3:
            for s in segs[i:i + 4]:
                s.kind = "skip"
                if "asr: likely song" not in s.notes:
                    s.notes.append("asr: likely song")


def transcribe(job: Job) -> None:
    """Fill job.segments with timed, classified Japanese lines.

    Always overwrites job.segments (and any prior translations or edits) so
    re-running ASR produces a clean transcript from the vocal stem.
    """
    regions = segment.merge(segment.vad_regions(job.paths["vocals"]), gap=settings.get(job, "vad_merge_gap"))
    x, sr = audio.read(job.paths["vocals"], sr=16000, channels=1)

    texts: list[str] = []
    reasons: list[str | None] = []
    with gpu_lock("asr"):
        if regions and not os.environ.get("ANIMEDUB_SKIP_LANG_CHECK"):
            votes = detect_languages(x, regions)
            if votes.get("ja", 0) / sum(votes.values()) < MIN_JA_SHARE:
                raise WrongLanguageError(
                    f"the vocal track does not sound Japanese (language votes {votes}). "
                    "Is this an English-dub release? Use a file with the original Japanese "
                    "audio, or set ANIMEDUB_SKIP_LANG_CHECK=1 to transcribe anyway.")
        asr = load_asr()
        try:
            for s, e in regions:
                dur = e - s
                bound = min(MAX_TOKENS_CAP, int(MAX_TOKENS_PER_SEC * dur) + TOKEN_PAD)
                clip = audio.slice_sec(x, sr, s, e)[:, 0]
                out = asr({"raw": clip, "sampling_rate": sr},
                          generate_kwargs={"language": "Japanese",
                                           "no_repeat_ngram_size": 0,
                                           "repetition_penalty": 1.0,
                                           "max_new_tokens": bound})
                text = out["text"].strip()
                # Exclude Whisper's 3 special tokens so short lines aren't falsely flagged.
                ntok = len(asr.tokenizer(text, add_special_tokens=False)["input_ids"])
                texts.append(text)
                reasons.append(hallucination_reason(text, dur, ntok >= bound - 2))
        finally:
            unload_asr()

    segs = segment.build_segments(regions, texts)
    apply_guard(segs, reasons)
    # Cleanly transcribed lyrics pass the text guard; the stems still give them away.
    music.mark_songs(segs, music.song_spans(job.paths["vocals"], job.paths["instrumental"]))
    job.segments = segs
    job.save()
