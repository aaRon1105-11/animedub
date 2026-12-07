"""Per-job options for the emotion pipeline, stored in job.json `settings`.

Every option defaults to the behaviour of commit 38f028d, so a job run with
no flags is the A/B baseline. A CLI flag that is given is written into the
job (and so survives a resume); one that is not given keeps the saved value.
"""
from __future__ import annotations

DEFAULTS: dict = {
    "sep_overlap": 4,            # BS-RoFormer chunk overlap (8 = model default, slower)
    "vad_merge_gap": 0.35,       # join VAD regions closer than this (s)
    "enable_prosody": False,     # run prosody.py (emotion2vec + acoustic stats)
    "enable_director": False,    # run director.py (episode-level Claude pass)
    "emo_alpha": 0.9,            # IndexTTS emo_alpha (scales audio prompt OR vector)
    "emo_route": "audio",        # audio | vector | auto  (see dub.py)
    "min_emo_audio_dur": 1.2,    # auto route: shorter lines use the vector
    "snr_fallback_db": None,     # auto route: lines with vocal SNR below this use the vector
    "rerank_n": 1,               # takes per selected line (1 = off)
    "rerank_top_pct": 0.30,      # share of most expressive lines that get N takes
}


def get(job, key: str):
    return job.settings.get(key, DEFAULTS[key])


def apply(job, overrides: dict) -> None:
    """Write explicitly given options into the job. None = not given (keep the
    saved value); the string "none" stores an explicit None (e.g. to switch
    snr_fallback_db off again)."""
    for k, v in overrides.items():
        if k not in DEFAULTS:
            raise KeyError(f"unknown setting {k!r}")
        if isinstance(v, str) and v.lower() == "none":
            job.settings[k] = None
        elif v is not None:
            job.settings[k] = v
