"""Command-line interface for running, resuming and inspecting AnimeDub jobs."""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from .manifest import Job

STAGES = ("prepare", "asr", "speakers", "translate", "dub", "mix", "mux")


def _configure_utf8() -> None:
    """Windows consoles default to cp1252; reconfigure so Japanese prints cleanly."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _slug(stem: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return s or "clip"


def _default_workdir(video: str, start: float, dur: float | None) -> Path:
    stem = _slug(Path(video).stem)
    s = f"{start:g}"
    d = f"{dur:g}" if dur is not None else "end"
    return (Path("work") / f"{stem}_{s}_{d}").resolve()


def _require_tool(name: str, reason: str = "") -> str | None:
    if shutil.which(name):
        return None
    msg = f"error: {name!r} not found on PATH"
    if reason:
        msg += f" ({reason})"
    return msg


def _read_glossary(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"glossary file not found: {p}")
    return p.read_text(encoding="utf-8")


def _job_matches(job: Job, video_abs: str, start: float, dur: float | None) -> bool:
    if Path(job.source).resolve() != Path(video_abs).resolve():
        return False
    if abs(job.clip_start - start) > 1e-6:
        return False
    if (job.clip_dur is None) != (dur is None):
        return False
    if job.clip_dur is not None and dur is not None and abs(job.clip_dur - dur) > 1e-6:
        return False
    return True


def _reset_from(job: Job, stage: str) -> None:
    """Clear state owned by `stage` so --from forces re-running from that point."""
    if stage == "prepare":
        # separate.prepare reuses stems whose prep.json matches; delete them to force a redo.
        for name in ("clip.wav", "vocals.wav", "instrumental.wav", "prep.json"):
            (job.wd / name).unlink(missing_ok=True)
    elif stage == "asr":
        job.segments = []
    elif stage == "speakers":
        job.speakers = {}
        for s in job.segments:
            s.speaker = None
    elif stage == "translate":
        for s in job.speech_segments():
            s.en = ""
            s.status = "new"
    elif stage == "dub":
        for s in job.speech_segments():
            s.fitted_path = None
            s.tts_path = None
            s.stretch = None
            s.status = "translated" if s.en else "new"


def _should_skip(job: Job, stage: str, forced_stage: str | None, asr_ran: bool = False) -> bool:
    if stage == forced_stage:
        return False
    if stage == "prepare":
        v, i = job.paths.get("vocals"), job.paths.get("instrumental")
        return bool(v and i and Path(v).exists() and Path(i).exists())
    if stage == "asr":
        return bool(job.segments)
    if stage == "speakers":
        if asr_ran:
            return False
        return bool(job.speakers)
    if stage == "translate":
        return all(bool(s.en) for s in job.speech_segments())
    return False


def _run_stage(
    name: str,
    job: Job,
    *,
    context: str = "",
    glossary: str = "",
    model: str = "sonnet",
    out_path: Path | None = None,
    speaker_threshold: float | None = None,
    verbose: bool = False,
    no_preflight: bool = False,
) -> int:
    if name in ("translate", "dub"):
        if err := _require_tool("claude", "required for translate/dub"):
            print(err, file=sys.stderr)
            return 1

    t0 = time.perf_counter()
    try:
        if name == "prepare":
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    return 3
            from . import separate
            separate.prepare(job)
        elif name == "asr":
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    return 3
            from . import asr
            try:
                asr.transcribe(job)
            except asr.WrongLanguageError as exc:
                print(str(exc), file=sys.stderr)
                return 2
        elif name == "speakers":
            from . import speakers
            if speaker_threshold is None:
                speakers.assign(job, device="cpu")
            else:
                speakers.assign(job, threshold=speaker_threshold, device="cpu")
        elif name == "translate":
            from . import dub
            dub.translate_stage(job, context=context, glossary=glossary, model=model)
        elif name == "dub":
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    return 3
            from . import dub, tts
            with tts.TTSWorker() as w:
                counts = dub.run(job, w, context=context, glossary=glossary, model=model)
            dt = time.perf_counter() - t0
            print(f"[{name}] {dt:.1f} s")
            print(f"  {counts}")
            return 0
        elif name == "mix":
            from . import mix
            mix.render(job)
        elif name == "mux":
            from . import mix
            mix.mux(job, out_path)
        else:
            print(f"error: unknown stage {name!r}", file=sys.stderr)
            return 1
    except Exception as exc:
        print(
            f"[{name}] failed: {type(exc).__name__}: {exc}\njob: {job.wd / 'job.json'}",
            file=sys.stderr,
        )
        if verbose:
            traceback.print_exc()
        return 1

    dt = time.perf_counter() - t0
    print(f"[{name}] {dt:.1f} s")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if err := _require_tool("ffmpeg", "required for audio extraction and muxing"):
        print(err, file=sys.stderr)
        return 1

    from_idx = STAGES.index(args.from_stage) if args.from_stage else 0
    to_idx = STAGES.index(args.to_stage) if args.to_stage else len(STAGES) - 1
    if from_idx > to_idx:
        print(f"error: --from {args.from_stage} is after --to {args.to_stage}", file=sys.stderr)
        return 1

    try:
        glossary = _read_glossary(args.glossary)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    video_abs = str(Path(args.video).resolve())
    wd = Path(args.workdir).resolve() if args.workdir else _default_workdir(args.video, args.start, args.dur)
    out_path = Path(args.out).resolve() if args.out else None

    manifest = wd / "job.json"
    if manifest.exists():
        job = Job.load(wd)
        if not _job_matches(job, video_abs, args.start, args.dur):
            print(
                f"error: existing job.json in {wd} is for {job.source} "
                f"(start={job.clip_start:g}, dur={job.clip_dur}), not {video_abs} "
                f"(start={args.start:g}, dur={args.dur}); pick another --workdir",
                file=sys.stderr,
            )
            return 1
        job.source = video_abs
        job.workdir = str(wd)
        if args.from_stage:
            # Cascade: redoing a stage invalidates everything built on it
            # (new English text must not keep the old dubbed audio).
            for st in STAGES[STAGES.index(args.from_stage):]:
                _reset_from(job, st)
            job.save()
    else:
        job = Job(source=video_abs, clip_start=args.start, clip_dur=args.dur, workdir=str(wd))

    asr_ran = False
    for stage in STAGES[from_idx : to_idx + 1]:
        if _should_skip(job, stage, args.from_stage, asr_ran=asr_ran):
            continue
        rc = _run_stage(
            stage,
            job,
            context=args.context,
            glossary=glossary,
            model=args.model,
            out_path=out_path,
            speaker_threshold=args.speaker_threshold,
            verbose=getattr(args, "verbose", False),
            no_preflight=getattr(args, "no_preflight", False),
        )
        if rc != 0:
            return rc
        if stage == "asr":
            asr_ran = True
    return 0


def cmd_stage(args: argparse.Namespace) -> int:
    if err := _require_tool("ffmpeg", "required for audio extraction and muxing"):
        print(err, file=sys.stderr)
        return 1

    wd = Path(args.workdir).resolve()
    if not (wd / "job.json").is_file():
        print(f"error: job.json not found in {wd}", file=sys.stderr)
        return 1

    try:
        glossary = _read_glossary(args.glossary)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    job = Job.load(wd)
    out_path = Path(args.out).resolve() if args.out else None
    return _run_stage(
        args.name,
        job,
        context=args.context,
        glossary=glossary,
        model=args.model,
        out_path=out_path,
        speaker_threshold=args.speaker_threshold,
        verbose=getattr(args, "verbose", False),
        no_preflight=getattr(args, "no_preflight", False),
    )


def _trunc(text: str, limit: int) -> str:
    s = " ".join(text.splitlines()).strip()
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "\u2026"


def cmd_status(args: argparse.Namespace) -> int:
    if not args.workdir:
        work_root = Path("work")
        jobs = sorted(work_root.glob("*/job.json")) if work_root.is_dir() else []
        if not jobs:
            print("No jobs found in work/. Usage: animedub status WORKDIR")
            return 0
        for mf in jobs:
            try:
                j = Job.load(mf.parent)
                print(f"{mf.parent}: {len(j.segments)} segments ({j.source})")
            except Exception as exc:
                print(f"{mf.parent}: unreadable ({exc})")
        return 0

    wd = Path(args.workdir).resolve()
    if not (wd / "job.json").is_file():
        print(f"error: job.json not found in {wd}", file=sys.stderr)
        return 1

    job = Job.load(wd)
    dur_str = f"{job.clip_dur:g}s" if job.clip_dur is not None else "end"
    print(f"Job: {wd}")
    print(f"Source: {job.source} (start={job.clip_start:g}s, dur={dur_str})")

    headers = ("id", "start-end", "kind", "speaker", "status", "stretch", "ja", "en", "notes")
    rows: list[tuple[str, ...]] = []
    for s in job.segments:
        rows.append((
            str(s.id),
            f"{s.start:.2f}-{s.end:.2f}",
            s.kind,
            s.speaker or "-",
            s.status,
            f"{s.stretch:.2f}" if s.stretch is not None else "-",
            _trunc(s.ja, 30),
            _trunc(s.en, 40),
            "; ".join(s.notes),
        ))

    widths = [len(h) for h in headers]
    for r in rows:
        for i, val in enumerate(r):
            widths[i] = max(widths[i], len(val))

    def _fmt(vals: tuple[str, ...]) -> str:
        parts = [vals[0].rjust(widths[0])]
        for i in range(1, len(vals)):
            parts.append(vals[i].ljust(widths[i]))
        return "  ".join(parts).rstrip()

    if rows:
        print()
        print(_fmt(headers))
        print(_fmt(tuple("-" * w for w in widths)))
        for r in rows:
            print(_fmt(r))
    else:
        print("\n(no segments)")

    by_status = Counter(s.status for s in job.segments)
    by_kind = Counter(s.kind for s in job.segments)
    print()
    print("Status totals: " + (", ".join(f"{k}={v}" for k, v in sorted(by_status.items())) or "none"))
    print("Kind totals:   " + (", ".join(f"{k}={v}" for k, v in sorted(by_kind.items())) or "none"))

    spk_secs: dict[str, float] = {}
    for s in job.segments:
        if s.speaker:
            spk_secs[s.speaker] = spk_secs.get(s.speaker, 0.0) + s.dur
    all_spks = list(dict.fromkeys([*job.speakers.keys(), *spk_secs.keys()]))
    if all_spks:
        parts = []
        for sid in all_spks:
            info = job.speakers.get(sid, {})
            sec = info.get("seconds", spk_secs.get(sid, 0.0))
            name = info.get("name")
            label = f"{sid} ({name})" if name and name != sid else sid
            parts.append(f"{label}={float(sec):.1f}s")
        print("Speakers:      " + ", ".join(parts))
    else:
        print("Speakers:      none")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    if err := _require_tool("ffmpeg", "required for audio extraction and muxing"):
        print(err, file=sys.stderr)
        return 1

    wd = Path(args.workdir).resolve()
    if not (wd / "job.json").is_file():
        print(f"error: job.json not found in {wd}", file=sys.stderr)
        return 1

    from . import evaluate

    out_dir = Path(args.out).resolve() if args.out else None
    try:
        report = evaluate.compare(wd, Path(args.reference).resolve(), out_dir)
    except Exception as exc:
        print(f"[compare] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(args, "verbose", False):
            traceback.print_exc()
        return 1

    print(f"Report: {report['outputs']['report_md']}")
    print(f"JSON:   {report['outputs']['report_json']}")
    print(f"Video:  {report['outputs']['ab_mp4']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="animedub", description="Performance-preserving anime dubbing pipeline")
    parser.add_argument("--verbose", action="store_true", help="Print full tracebacks on stage failure")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run or resume the dubbing pipeline on a video")
    p_run.add_argument("video", help="Input video file")
    p_run.add_argument("--start", type=float, default=0.0, help="Clip start in seconds (default: 0)")
    p_run.add_argument("--dur", type=float, default=None, help="Clip duration in seconds (default: to end)")
    p_run.add_argument("--workdir", default=None, help="Working directory (default: work/<slug>_<start>_<dur|end>)")
    p_run.add_argument("--out", default=None, help="Output MP4 path for mux stage")
    p_run.add_argument("--glossary", default=None, help="Path to glossary file")
    p_run.add_argument("--context", default="", help="Series/scene context for translation")
    p_run.add_argument("--model", default="sonnet", help="Claude model for translation (default: sonnet)")
    p_run.add_argument("--from", dest="from_stage", choices=STAGES, default=None, help="Force re-running from stage")
    p_run.add_argument("--to", dest="to_stage", choices=STAGES, default=None, help="Stop after stage")
    p_run.add_argument("--speaker-threshold", type=float, default=None, help="Speaker clustering cosine threshold")
    p_run.add_argument("--no-preflight", action="store_true", help="Skip GPU/RAM preflight checks")
    p_run.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Print full tracebacks")
    p_run.set_defaults(func=cmd_run)

    p_status = sub.add_parser("status", help="Show segment table and summary for a job")
    p_status.add_argument("workdir", nargs="?", default=None, help="Job workdir containing job.json")
    p_status.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS)
    p_status.set_defaults(func=cmd_status)

    p_stage = sub.add_parser("stage", help="Run a single pipeline stage on an existing job")
    p_stage.add_argument("name", choices=STAGES, help="Stage name to run")
    p_stage.add_argument("workdir", help="Existing job workdir containing job.json")
    p_stage.add_argument("--out", default=None, help="Output MP4 path for mux stage")
    p_stage.add_argument("--glossary", default=None, help="Path to glossary file")
    p_stage.add_argument("--context", default="", help="Series/scene context for translation")
    p_stage.add_argument("--model", default="sonnet", help="Claude model for translation (default: sonnet)")
    p_stage.add_argument("--speaker-threshold", type=float, default=None, help="Speaker clustering cosine threshold")
    p_stage.add_argument("--no-preflight", action="store_true", help="Skip GPU/RAM preflight checks")
    p_stage.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Print full tracebacks")
    p_stage.set_defaults(func=cmd_stage)

    p_compare = sub.add_parser("compare", help="Evaluate a dubbed job against an official reference video")
    p_compare.add_argument("workdir", help="Finished job workdir containing job.json")
    p_compare.add_argument("reference", help="Official reference dub video file")
    p_compare.add_argument("--out", default=None, help="Output directory (default: WORKDIR/eval)")
    p_compare.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Print full tracebacks")
    p_compare.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
