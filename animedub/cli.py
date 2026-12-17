"""Command-line interface for running, resuming and inspecting AnimeDub jobs."""
from __future__ import annotations

import argparse
import json
import importlib
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from . import progress

from .manifest import Job

STAGES = ("prepare", "asr", "speakers", "prosody", "director", "translate", "dub", "rerank", "mix", "mux")
STAGE_GROUPS = {
    "prepare": "separate",
    "asr": "translate", "director": "translate", "translate": "translate",
    "speakers": "speakers", "prosody": "speakers",
    "dub": "voice", "rerank": "best_take", "mix": "mix", "mux": "mix",
}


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
    elif stage == "prosody":
        for s in job.segments:
            s.prosody = None
        job.stats.pop("prosody", None)
    elif stage == "director":
        job.director = {}
        for s in job.segments:
            if s.ja_raw is not None:
                s.ja = s.ja_raw
                s.ja_raw = None
    elif stage == "translate":
        for s in job.speech_segments():
            s.en = ""
            s.status = "new"
            s.emo_vector = None
    elif stage == "dub":
        for s in job.speech_segments():
            s.fitted_path = None
            s.tts_path = None
            s.stretch = None
            s.tts_params = None
            s.status = "translated" if s.en else "new"


def _should_skip(job: Job, stage: str, forced_stage: str | None, asr_ran: bool = False) -> bool:
    if stage == forced_stage:
        return False
    if stage == "prepare":
        v, i = job.paths.get("vocals"), job.paths.get("instrumental")
        if not (v and i and Path(v).exists() and Path(i).exists()):
            return False
        # Stems made with other separation settings (e.g. a new --sep-overlap) are redone.
        from .separate import _prep_signature
        try:
            saved = json.loads((job.wd / "prep.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True                     # stems from before prep.json existed: keep them
        want = _prep_signature(job)
        return all(saved.get(k, 4 if k == "overlap" else None) == want[k] for k in want)
    if stage == "asr":
        return bool(job.segments)
    if stage == "speakers":
        if asr_ran:
            return False
        return bool(job.speakers)
    if stage == "translate":
        return all(bool(s.en) for s in job.speech_segments())
    if stage == "prosody":
        return all(isinstance(s.prosody, dict) for s in job.speech_segments())
    if stage == "director":
        return bool(job.director)
    return False


def _setting_overrides(args: argparse.Namespace) -> dict:
    values = {key: getattr(args, flag, None) for flag, key in (
        ("sep_overlap", "sep_overlap"), ("vad_merge_gap", "vad_merge_gap"),
        ("enable_prosody", "enable_prosody"), ("enable_director", "enable_director"),
        ("emo_alpha", "emo_alpha"), ("emo_route", "emo_route"),
        ("min_emo_audio_dur", "min_emo_audio_dur"), ("snr_fallback_db", "snr_fallback_db"),
        ("rerank_n", "rerank_n"), ("rerank_top_pct", "rerank_top_pct"),
    )}
    if values["snr_fallback_db"] is not None and values["snr_fallback_db"].lower() != "none":
        values["snr_fallback_db"] = float(values["snr_fallback_db"])
    return values


def _apply_args(job: Job, args: argparse.Namespace) -> None:
    from . import settings
    settings.apply(job, _setting_overrides(args))
    job.save()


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
    series_state: Path | None = None,
) -> int:
    if name in ("translate", "dub"):
        if err := _require_tool("claude", "required for translate/dub"):
            print(err, file=sys.stderr)
            progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                          sec=None, counts=None)
            progress.emit("error", stage=name, msg=err)
            return 1

    t0 = time.perf_counter()
    try:
        if name == "prepare":
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                                  sec=round(time.perf_counter() - t0, 3), counts=None)
                    progress.emit("error", stage=name, msg="preflight cancelled")
                    return 3
            from . import separate
            separate.prepare(job)
        elif name == "asr":
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                                  sec=round(time.perf_counter() - t0, 3), counts=None)
                    progress.emit("error", stage=name, msg="preflight cancelled")
                    return 3
            from . import asr
            try:
                asr.transcribe(job)
            except asr.WrongLanguageError as exc:
                print(str(exc), file=sys.stderr)
                progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                              sec=round(time.perf_counter() - t0, 3), counts=None)
                progress.emit("error", stage=name, msg=str(exc))
                return 2
        elif name == "speakers":
            from . import speakers
            if speaker_threshold is None:
                speakers.assign(job, device="cpu")
            else:
                speakers.assign(job, threshold=speaker_threshold, device="cpu")
        elif name == "prosody":
            if not job.settings.get("enable_prosody", False):
                print("[prosody] skipped (disabled)")
                progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="skip",
                              sec=None, counts=None)
                return 0
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                                  sec=round(time.perf_counter() - t0, 3), counts=None)
                    progress.emit("error", stage=name, msg="preflight cancelled")
                    return 3
            prosody = importlib.import_module("animedub.prosody")
            prosody.run(job)
        elif name == "director":
            if not job.settings.get("enable_director", False):
                print("[director] skipped (disabled)")
                progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="skip",
                              sec=None, counts=None)
                return 0
            director = importlib.import_module("animedub.director")
            director.run(job, context=context, glossary=glossary, model=model, series_state=series_state)
        elif name == "translate":
            from . import dub
            dub.translate_stage(job, context=context, glossary=glossary, model=model)
        elif name == "dub":
            if not no_preflight:
                from . import preflight
                if not preflight.confirm(name):
                    progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                                  sec=round(time.perf_counter() - t0, 3), counts=None)
                    progress.emit("error", stage=name, msg="preflight cancelled")
                    return 3
            from . import dub, tts
            with tts.TTSWorker() as w:
                counts = dub.run(job, w, context=context, glossary=glossary, model=model)
            dt = time.perf_counter() - t0
            print(f"[{name}] {dt:.1f} s")
            print(f"  {counts}")
            progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="done",
                          sec=round(dt, 3), counts=counts)
            return 0
        elif name == "rerank":
            from . import settings
            if settings.get(job, "rerank_n") <= 1:
                print("[rerank] skipped (disabled)")
                progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="skip",
                              sec=None, counts=None)
                return 0
            rerank = importlib.import_module("animedub.rerank")
            counts = rerank.run(job)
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
        dt = time.perf_counter() - t0
        progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="error",
                      sec=round(dt, 3), counts=None)
        progress.emit("error", stage=name, msg=f"{type(exc).__name__}: {exc}")
        if verbose:
            traceback.print_exc()
        return 1

    dt = time.perf_counter() - t0
    print(f"[{name}] {dt:.1f} s")
    progress.emit("stage", stage=name, group=STAGE_GROUPS[name], state="done",
                  sec=round(dt, 3), counts=(counts if name in ("dub", "rerank") and "counts" in locals() else None))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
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

    _apply_args(job, args)
    job._series_state = Path(args.series_state) if args.series_state else None

    asr_ran = False
    for stage in STAGES[from_idx : to_idx + 1]:
        if _should_skip(job, stage, args.from_stage, asr_ran=asr_ran):
            progress.emit("stage", stage=stage, group=STAGE_GROUPS[stage], state="skip",
                          sec=None, counts=None)
            continue
        progress.emit("stage", stage=stage, group=STAGE_GROUPS[stage], state="start",
                      sec=None, counts=None)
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
            series_state=Path(args.series_state) if args.series_state else None,
        )
        if rc != 0:
            return rc
        if stage == "asr":
            asr_ran = True
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    rc = 1
    original_stdout = sys.stdout
    workdir = (Path(args.workdir).resolve() if args.workdir
               else _default_workdir(args.video, args.start, args.dur))
    if getattr(args, "json_progress", False):
        if hasattr(original_stdout, "reconfigure"):
            original_stdout.reconfigure(encoding="utf-8", errors="replace")
        progress.enable(original_stdout)
        sys.stdout = sys.stderr
        from_idx = STAGES.index(args.from_stage) if args.from_stage else 0
        to_idx = STAGES.index(args.to_stage) if args.to_stage else len(STAGES) - 1
        progress.emit("run_start", workdir=str(workdir), video=str(Path(args.video).resolve()),
                      stages=list(STAGES[from_idx:to_idx + 1]))
    try:
        rc = _cmd_run(args)
        if rc != 0 and getattr(args, "json_progress", False):
            progress.emit("error", stage=None, msg=f"run failed with rc={rc}")
        return rc
    except Exception as exc:
        if getattr(args, "json_progress", False):
            progress.emit("error", stage=None, msg=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if getattr(args, "json_progress", False):
            manifest = workdir / "job.json"
            output = None
            if manifest.is_file():
                try:
                    job = Job.load(workdir)
                    output = job.paths.get("dubbed_video")
                except Exception:
                    output = None
            progress.emit("done", rc=rc, output=output, workdir=str(workdir))
            sys.stdout = original_stdout
            progress.disable()


def _cmd_stage(args: argparse.Namespace) -> int:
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
    _apply_args(job, args)
    job._series_state = Path(args.series_state) if args.series_state else None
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
        series_state=Path(args.series_state) if args.series_state else None,
    )


def cmd_stage(args: argparse.Namespace) -> int:
    original_stdout = sys.stdout
    if getattr(args, "json_progress", False):
        if hasattr(original_stdout, "reconfigure"):
            original_stdout.reconfigure(encoding="utf-8", errors="replace")
        progress.enable(original_stdout)
        sys.stdout = sys.stderr
    try:
        return _cmd_stage(args)
    finally:
        if getattr(args, "json_progress", False):
            sys.stdout = original_stdout
            progress.disable()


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
                print(f"  Settings: {_nondefault_settings(j)}")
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
    print("Settings: " + _nondefault_settings(job))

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


def _nondefault_settings(job: Job) -> str:
    from . import settings
    custom = {k: v for k, v in job.settings.items() if k in settings.DEFAULTS and v != settings.DEFAULTS[k]}
    return ", ".join(f"{k}={v}" for k, v in sorted(custom.items())) or "defaults"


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
    _add_emotion_flags(p_run)
    p_run.add_argument("--no-preflight", action="store_true", help="Skip GPU/RAM preflight checks")
    p_run.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Print full tracebacks")
    p_run.add_argument("--json-progress", action="store_true", help="Emit JSON progress events to stdout")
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
    _add_emotion_flags(p_stage)
    p_stage.add_argument("--no-preflight", action="store_true", help="Skip GPU/RAM preflight checks")
    p_stage.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Print full tracebacks")
    p_stage.add_argument("--json-progress", action="store_true", help="Emit JSON progress events to stdout")
    p_stage.set_defaults(func=cmd_stage)

    p_compare = sub.add_parser("compare", help="Evaluate a dubbed job against an official reference video")
    p_compare.add_argument("workdir", help="Finished job workdir containing job.json")
    p_compare.add_argument("reference", help="Official reference dub video file")
    p_compare.add_argument("--out", default=None, help="Output directory (default: WORKDIR/eval)")
    p_compare.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Print full tracebacks")
    p_compare.set_defaults(func=cmd_compare)

    return parser


def _add_emotion_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sep-overlap", type=int, default=None)
    parser.add_argument("--vad-merge-gap", type=float, default=None)
    parser.add_argument("--enable-prosody", default=None, action="store_const", const=True)
    parser.add_argument("--enable-director", default=None, action="store_const", const=True)
    parser.add_argument("--emo-alpha", type=float, default=None)
    parser.add_argument("--emo-route", choices=("audio", "vector", "auto"), default=None)
    parser.add_argument("--min-emo-audio-dur", type=float, default=None)
    parser.add_argument("--snr-fallback-db", default=None)
    parser.add_argument("--rerank-n", type=int, default=None)
    parser.add_argument("--rerank-top-pct", type=float, default=None)
    parser.add_argument("--series-state", type=Path, default=None)


def main(argv: list[str] | None = None) -> int:
    _configure_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
