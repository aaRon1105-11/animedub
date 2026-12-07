"""Job manifest: the single JSON file that records every stage's output.

Every stage reads the manifest, does its work, writes files into the job's
work directory and saves the manifest again, so any stage can be re-run on
its own and a human can edit lines (text, speaker, kind) between stages.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

MANIFEST_NAME = "job.json"


@dataclass
class Segment:
    id: int
    start: float                 # seconds, in the clip's timeline
    end: float
    kind: str = "speech"         # speech | nonverbal | skip
    speaker: str | None = None
    ja: str = ""
    en: str = ""
    syllable_budget: int | None = None
    tts_path: str | None = None      # raw TTS output
    fitted_path: str | None = None   # trimmed, time-fitted, level-matched line
    stretch: float | None = None     # speed factor applied (>1 = faster)
    status: str = "new"              # new | translated | synthesized | fitted | needs_review
    notes: list[str] = field(default_factory=list)
    # --- emotion pipeline (all optional; absent in jobs made before 2026-12-07) ---
    ja_raw: str | None = None        # ASR text before director asr_fixes were applied
    prosody: dict | None = None      # prosody.py: how the Japanese line was said
    emo_vector: list[float] | None = None  # 8 floats [happy, angry, sad, afraid,
                                     # disgusted, melancholic, surprised, calm]; set by translate
    tts_params: dict | None = None   # what dub.py actually sent to IndexTTS for the kept take

    @property
    def dur(self) -> float:
        return self.end - self.start


@dataclass
class Job:
    source: str                  # original video file (never modified)
    clip_start: float            # seconds into the source
    clip_dur: float | None       # None = to the end
    workdir: str
    sr: int = 48000
    target_lang: str = "en"
    paths: dict[str, str] = field(default_factory=dict)
    speakers: dict[str, dict] = field(default_factory=dict)  # id -> {"name", "ref"}
    segments: list[Segment] = field(default_factory=list)
    settings: dict = field(default_factory=dict)   # per-job options, see settings.py
    stats: dict = field(default_factory=dict)      # episode-level measurements (prosody.py)
    director: dict = field(default_factory=dict)   # director.py output (profiles, notes, fixes)

    def __post_init__(self) -> None:
        # Keep everything JSON-serialisable and resolve workdir/paths up front
        # so subprocess workers that chdir (e.g. IndexTTS) still find files.
        self.source = str(self.source)
        self.workdir = os.path.abspath(os.fspath(self.workdir))
        self.paths = {k: os.path.abspath(os.fspath(v)) for k, v in self.paths.items()}

    @property
    def wd(self) -> Path:
        return Path(self.workdir)

    def path(self, key: str) -> Path:
        return Path(self.paths[key])

    def save(self) -> None:
        self.wd.mkdir(parents=True, exist_ok=True)
        tmp = self.wd / (MANIFEST_NAME + ".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.wd / MANIFEST_NAME)

    @classmethod
    def load(cls, workdir: str | Path) -> "Job":
        data = json.loads((Path(workdir) / MANIFEST_NAME).read_text(encoding="utf-8"))
        # Ignore keys this version does not know, so a newer job.json still loads.
        seg_keys = set(Segment.__dataclass_fields__)
        segs = [Segment(**{k: v for k, v in s.items() if k in seg_keys}) for s in data.pop("segments", [])]
        job_keys = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in job_keys}, segments=segs)

    def speech_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "speech"]
