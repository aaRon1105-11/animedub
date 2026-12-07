"""Copy the Witch Hat baseline job into a fresh A/B workdir.

Keeps the stems, speaker refs, segments and translations, clears every dub
output, and writes the given settings. Usage:
  python scripts/ab/make_variant.py NAME [--from-variant OTHER] [key=value ...]
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (scripts/ab/..)
sys.path.insert(0, str(ROOT))
from animedub.manifest import Job  # noqa: E402

BASE = ROOT / "work" / "witchhat03_653_120"


def main() -> None:
    args = sys.argv[1:]
    name = args.pop(0)
    src = BASE
    if args and args[0] == "--from-variant":
        args.pop(0)
        src = ROOT / "work" / "ab" / args.pop(0)
    dst = ROOT / "work" / "ab" / name
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    dst.mkdir(parents=True)
    for f in ("clip.wav", "vocals.wav", "instrumental.wav", "prep.json"):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    shutil.copytree(src / "speakers", dst / "speakers")
    job = Job.load(src)
    job.workdir = str(dst)
    job.paths = {k: str(dst / Path(v).name) for k, v in job.paths.items()}
    for sid, sp in job.speakers.items():
        if sp.get("ref"):
            sp["ref"] = str(dst / "speakers" / Path(sp["ref"]).name)
    for s in job.speech_segments():
        s.fitted_path = s.tts_path = None
        s.stretch = None
        s.tts_params = None
        s.status = "translated" if s.en else "new"
        s.notes = [n for n in s.notes if not n.startswith(("gain", "duration_factor", "fit:", "tts", "shorten"))]
    for kv in args:
        k, v = kv.split("=", 1)
        job.settings[k] = json.loads(v)
    job.__post_init__()
    job.save()
    print(f"{dst}  settings={job.settings}")


if __name__ == "__main__":
    main()
