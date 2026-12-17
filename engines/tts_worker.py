"""Long-lived IndexTTS 2.5 JSON-lines worker."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
INDEX_TTS_DIR = PROJECT / "engines" / "index-tts"
MODEL_DIR = Path(os.environ.get("ANIMEDUB_MODELS", Path.home() / ".cache" / "animedub-models")) / "indextts"
CFG_PATH = MODEL_DIR / "config.yaml"
CACHE_MIN_FREE_BYTES = int(float(os.environ.get("ANIMEDUB_TTS_MIN_FREE_GB", "1.0")) * 2**30)


def _protocol_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def main() -> int:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(INDEX_TTS_DIR))
    os.chdir(MODEL_DIR)
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["HF_HUB_CACHE"] = str(MODEL_DIR / "hf_cache")
    os.environ["TRANSFORMERS_CACHE"] = str(MODEL_DIR / "hf_cache")
    os.environ["HF_HOME"] = str(MODEL_DIR / "hf_cache")

    from animedub.gpulock import gpu_lock

    with gpu_lock("tts"):
        load_start = time.perf_counter()
        try:
            import torch

            from indextts.infer_v2_5 import IndexTTS2

            bf16 = True
            try:
                tts = IndexTTS2(
                    str(CFG_PATH),
                    str(MODEL_DIR),
                    use_bf16=True,
                    device=None,
                    use_cuda_kernel=None,
                    use_deepspeed=False,
                    use_accel=False,
                    use_torch_compile=False,
                    use_qwen_emo=False,
                )
            except Exception as exc:
                print(f">> BF16 initialization failed; retrying FP32: {exc!r}", file=sys.stderr)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                bf16 = False
                tts = IndexTTS2(
                    str(CFG_PATH),
                    str(MODEL_DIR),
                    use_bf16=False,
                    device=None,
                    use_cuda_kernel=None,
                    use_deepspeed=False,
                    use_accel=False,
                    use_torch_compile=False,
                    use_qwen_emo=False,
                )

            real_stdout.write(_protocol_json({
                "ready": True,
                "load_sec": round(time.perf_counter() - load_start, 3),
                "bf16": bf16,
            }) + "\n")
            real_stdout.flush()

            for line in sys.stdin:
                if not line.strip():
                    continue
                try:
                    req = json.loads(line)
                except Exception as exc:
                    real_stdout.write(_protocol_json({
                        "id": None, "ok": False, "out": None, "sec": 0.0,
                        "wall": 0.0, "error": f"invalid JSON: {exc}",
                    }) + "\n")
                    real_stdout.flush()
                    continue

                if req.get("cmd") == "quit":
                    break
                request_start = time.perf_counter()
                request_id = req.get("id")
                out = str(req["out"])
                text = str(req.get("text") or "")
                if not any(ch.isalnum() for ch in text):
                    # IndexTTS hallucinates ~1.5 s of speech on empty/punctuation-only text.
                    real_stdout.write(_protocol_json({
                        "id": request_id, "ok": False, "out": out, "sec": 0.0,
                        "wall": round(time.perf_counter() - request_start, 3),
                        "error": "empty text",
                    }) + "\n")
                    real_stdout.flush()
                    continue
                try:
                    Path(out).parent.mkdir(parents=True, exist_ok=True)
                    # Emotion source: an 8-float vector OR an audio prompt, never both
                    # (infer_v2_5 drops the audio prompt whenever a vector is given).
                    # emo_alpha scales either one exactly once: the audio prompt via
                    # merge_emovec, the vector by x*alpha before mixing. The vector's
                    # sum must stay <= 1 or (1 - sum) subtracts the speaker's own
                    # emotion, so it goes through the library's normalize_emo_vec
                    # (per-emotion bias + sum capped at 0.8), which infer() itself
                    # never calls.
                    # Optional generation override (IndexTTS default num_beams=3).
                    gen = {}
                    if req.get("num_beams") is not None:
                        gen["num_beams"] = max(1, int(req["num_beams"]))
                    emo_vec = req.get("emo_vector")
                    emo_audio = req.get("emo")
                    if emo_vec is not None:
                        emo_vec = [min(1.0, max(0.0, float(v))) for v in emo_vec]
                        if len(emo_vec) != 8:
                            raise ValueError(f"emo_vector needs 8 floats, got {len(emo_vec)}")
                        if req.get("emo_normalize", True):
                            emo_vec = tts.normalize_emo_vec(emo_vec, apply_bias=True)
                        emo_audio = None
                    result = tts.infer(
                        req["spk"],
                        text,
                        out,
                        req.get("lang", "EN"),
                        emo_audio_prompt=emo_audio,
                        emo_alpha=float(req.get("emo_alpha", 1.0)),
                        emo_vector=emo_vec,
                        use_emo_text=False,
                        emo_text=None,
                        use_random=False,
                        interval_silence=200,
                        verbose=False,
                        max_text_tokens_per_segment=120,
                        stream_return=False,
                        more_segment_before=0,
                        duration_factor=float(req.get("duration_factor", 1.0)),
                        text_normalization=True,
                        **gen,
                    )
                    if result is None:
                        raise RuntimeError("IndexTTS infer returned no result")
                    if not Path(out).is_file():
                        raise RuntimeError("IndexTTS did not create the requested output")

                    import soundfile as sf
                    info = sf.info(out)
                    sec = float(info.duration)
                    # Releasing the CUDA cache after every line makes the next line
                    # re-allocate it, so keep it while the card has headroom. Once
                    # free VRAM gets low (other apps count too), release it: on
                    # Windows a full card silently spills into shared system
                    # memory and every take gets 10-20x slower.
                    if torch.cuda.is_available():
                        free_b, _ = torch.cuda.mem_get_info()
                        if free_b < CACHE_MIN_FREE_BYTES:
                            gc.collect()
                            torch.cuda.empty_cache()
                    response = {
                        "id": request_id, "ok": True, "out": out, "sec": sec,
                        "wall": round(time.perf_counter() - request_start, 3),
                        "error": None,
                        "emo_vector": None if emo_vec is None else [round(float(v), 4) for v in emo_vec],
                    }
                except Exception as exc:
                    gc.collect()
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    response = {
                        "id": request_id, "ok": False, "out": out,
                        "sec": 0.0,
                        "wall": round(time.perf_counter() - request_start, 3),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                real_stdout.write(_protocol_json(response) + "\n")
                real_stdout.flush()
        except Exception as exc:
            real_stdout.write(_protocol_json({
                "ready": False,
                "load_sec": round(time.perf_counter() - load_start, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }) + "\n")
            real_stdout.flush()
            return 1
        finally:
            try:
                del tts
            except (UnboundLocalError, NameError):
                pass
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
