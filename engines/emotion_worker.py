"""One-shot batch emotion2vec worker."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
MODEL_ID = "emotion2vec/emotion2vec_plus_large"
EMOTIONS = (
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
)


def parse_label(label: str) -> str:
    """Keep the lowercase English part of a bilingual funasr label."""
    part = str(label).rsplit("/", 1)[-1].strip().lower()
    if part in ("<unk>", "unk"):
        return "unknown"
    return part


def _model_cache_dir() -> Path:
    base = Path(os.environ.get("ANIMEDUB_MODELS", Path.home() / ".cache" / "animedub-models"))
    return base / "emotion2vec"


def _classify_one(model: Any, wav: str) -> dict[str, Any]:
    path = Path(wav)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {wav}")

    res = model.generate(str(path), granularity="utterance", extract_embedding=False)
    if not res or not isinstance(res, list) or not isinstance(res[0], dict):
        raise RuntimeError(f"unexpected model.generate output: {res!r}")

    item = res[0]
    labels = item.get("labels") or []
    scores = item.get("scores") or []
    if not labels or len(labels) != len(scores):
        raise RuntimeError(f"missing labels/scores in output: {item!r}")

    probs = {name: 0.0 for name in EMOTIONS}
    for raw_label, raw_score in zip(labels, scores):
        key = parse_label(raw_label)
        if key in probs:
            probs[key] = float(raw_score)
        else:
            probs[key] = float(raw_score)
    top = max(probs, key=probs.__getitem__)
    return {"wav": wav, "probs": probs, "top": top}


def main(argv: list[str] | None = None) -> int:
    sys.stdout = sys.stderr
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: emotion_worker.py IN.json OUT.json", file=sys.stderr)
        return 2

    in_path, out_path = Path(args[0]), Path(args[1])
    try:
        req = json.loads(in_path.read_text(encoding="utf-8"))
        wavs = [str(w) for w in req.get("wavs", [])]
    except Exception as exc:
        print(f"failed to read {in_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    cache_dir = _model_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
    os.environ["MODELSCOPE_CACHE"] = str(cache_dir)

    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))

    from animedub.gpulock import gpu_lock

    with gpu_lock("emotion"):
        load_start = time.perf_counter()
        model = None
        torch_mod = None
        try:
            import torch as torch_mod
            from funasr import AutoModel

            model = AutoModel(
                model=MODEL_ID,
                hub="hf",
                device="cuda",
                disable_update=True,
                disable_pbar=True,
            )
            load_sec = round(time.perf_counter() - load_start, 3)
        except Exception as exc:
            print(f"failed to load {MODEL_ID}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

        try:
            infer_start = time.perf_counter()
            results: list[dict[str, Any]] = []
            for wav in wavs:
                try:
                    results.append(_classify_one(model, wav))
                except Exception as exc:
                    results.append({"wav": wav, "error": f"{type(exc).__name__}: {exc}"})
            infer_sec = round(time.perf_counter() - infer_start, 3)

            payload = {
                "results": results,
                "load_sec": load_sec,
                "sec": infer_sec,
                "device": "cuda",
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"emotion_worker: n={len(wavs)} load_sec={load_sec} sec={infer_sec}",
                file=sys.stderr,
            )
        finally:
            try:
                del model
            except (UnboundLocalError, NameError):
                pass
            gc.collect()
            if torch_mod is not None:
                try:
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()
                except Exception:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
