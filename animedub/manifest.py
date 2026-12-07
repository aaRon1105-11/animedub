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
        segs = [Segment(**s) for s in data.pop("segments", [])]
        return cls(**data, segments=segs)

    def speech_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "speech"]
