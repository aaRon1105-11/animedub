"""Cut the vocal stem into lines and decide which ones get dubbed.

Line timing comes from voice-activity detection on the separated vocal stem,
not from Whisper timestamps (more reliable, and each line is transcribed on
its own, which is what anime-whisper expects).

Classification:
  speech    -> translated and re-voiced
  nonverbal -> gasps, screams, laughs, short interjections: the ORIGINAL
               Japanese audio is kept (it is language-neutral and no TTS can
               match the actor's real scream).
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

from . import audio
from .manifest import Segment

MERGE_GAP = 0.35      # join VAD regions closer than this
MAX_LINE = 9.0        # never merge into a line longer than this
MIN_LINE = 0.25

# Characters that, on their own, make up interjections / non-verbal sounds:
# あ え う お ん は ひ ふ へ ほ ぐ く ... small kana, long-vowel and sokuon marks.
_NV_CHARS = set("あえうおんはひふへほぐくわっぁぃぅぇぉゃゅょーアエウオンハヒフヘホグクワッァィゥェォャュョー")
_PUNCT = re.compile(r"[\s。、，,.!！?？…‥〜~♪「」『』（）()\-―—・]+")
_EMOJI_CATS = {"So", "Sk", "Cs"}
_EMOJI_CHARS = {"\ufe0e", "\ufe0f", "\u200d"}


def _strip_emoji(text: str) -> str:
    # Emoji, pictographs and joiners/selectors are not spoken words.
    return "".join(
        ch for ch in text
        if ch not in _EMOJI_CHARS and unicodedata.category(ch) not in _EMOJI_CATS
    )


def vad_regions(vocals_path: str) -> list[tuple[float, float]]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    x, sr = audio.read(vocals_path, sr=16000, channels=1)
    model = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(x[:, 0].copy()), model, sampling_rate=16000,
                               threshold=0.45, min_speech_duration_ms=120,
                               min_silence_duration_ms=200, speech_pad_ms=40,
                               max_speech_duration_s=MAX_LINE,   # Whisper takes <= 30 s; long runs split at pauses
                               return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def merge(regions: list[tuple[float, float]], gap: float = MERGE_GAP) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in regions:
        if out and s - out[-1][1] < gap and e - out[-1][0] <= MAX_LINE:
            # Contained regions must not shrink the enclosing span's end.
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= MIN_LINE]


def classify(ja: str) -> str:
    t = _strip_emoji(_PUNCT.sub("", ja))
    if not t:
        return "nonverbal"
    if len(t) <= 4 and set(t) <= _NV_CHARS:
        return "nonverbal"
    # laughter / panting written out: "はははは", "ハァハァ", "ふふっ"
    if re.fullmatch(r"[あアうウくクぐグ]?(?:[はハふフへヘひヒほホぁァ][ぁァっッーはハ]?){2,}", t):
        return "nonverbal"
    return "speech"


def build_segments(regions: list[tuple[float, float]], texts: list[str]) -> list[Segment]:
    segs = []
    # strict=True surfaces region/transcript mismatches instead of silently dropping lines.
    for i, ((s, e), ja) in enumerate(zip(regions, texts, strict=True)):
        ja = ja.strip()
        segs.append(Segment(id=i, start=round(s, 3), end=round(e, 3), ja=ja, kind=classify(ja)))
    return segs


def has_voice(x: np.ndarray, sr: int, floor_db: float = -50.0) -> bool:
    return audio.active_level_db(x, sr) > floor_db
