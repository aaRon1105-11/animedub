"""Failing tests proving real bugs found in code review (all fast, CPU-only)."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from animedub import audio, dub, fit, levels, mix, segment, separate, speakers, translate
from animedub.manifest import Job, Segment
from animedub.tts import TTSWorker

SR = 48000
REPO = Path(__file__).resolve().parents[2]


def _tone(sec: float, db: float = -20.0, f: float = 220.0, ch: int = 1) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    x = (10 ** (db / 20)) * np.sqrt(2) * np.sin(2 * np.pi * f * t)
    return np.repeat(x[:, None], ch, axis=1).astype("float32")


def test_cli_entrypoint_missing():
    """BRIEF documents `python -m animedub run|status|stage ...`, but __main__.py does not exist."""
    res = subprocess.run(
        [sys.executable, "-m", "animedub", "status"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_audio_slice_sec_negative_end():
    """animedub/audio.py:49 -- negative `end` indexes from the end of array instead of returning empty."""
    x = np.ones((SR, 1), dtype="float32")
    y = audio.slice_sec(x, SR, -1.0, -0.5)
    assert len(y) == 0


def test_audio_frame_rms_drops_trailing_burst_and_trim_erases_it():
    """animedub/audio.py:57-60 & fit.py:35-43 -- trailing <win samples are discarded, erasing short bursts."""
    x = np.zeros((int(0.015 * SR), 1), dtype="float32")
    x[int(0.010 * SR):] = 0.9
    trimmed = fit.trim_silence(x, SR)
    assert len(trimmed) > 0


def test_fit_stretch_1d_shape_inconsistency():
    """animedub/fit.py:55-61 -- factor==1.0 returns 1-D (N,), factor!=1.0 returns 2-D (M, 1)."""
    x = np.ones(SR // 10, dtype="float32")
    y_noop = fit.stretch(x, SR, 1.0)
    y_fast = fit.stretch(x, SR, 1.1)
    assert y_noop.ndim == y_fast.ndim


def test_fit_zero_target_zero_division():
    """animedub/fit.py:73-74 -- zero-length segment (target=0, max_dur=0) raises ZeroDivisionError."""
    r = fit.fit(_tone(0.5), SR, target=0.0, max_dur=0.0)
    assert r.verdict in ("ok", "too_long", "too_short")


def test_levels_match_loudness_drift_on_uneven_dynamics():
    """animedub/levels.py:42-49 -- unweighted mean subtraction + clamp causes >3 dB loudness drift."""
    ref = np.concatenate([_tone(0.5, -40), _tone(0.5, -10), _tone(0.5, -10), _tone(0.5, -10)])
    dub_line = _tone(2.0, -15)
    out, _ = levels.match(dub_line, ref, SR)
    assert abs(audio.active_level_db(out, SR) - audio.active_level_db(ref, SR)) <= 1.5


def test_mix_keep_mask_empty_audio_crashes():
    """animedub/mix.py:34 -- np.pad(..., mode='edge') raises ValueError when n == 0."""
    m = mix.keep_mask(0, SR, [])
    assert len(m) == 0


def test_mix_keep_mask_mutes_adjacent_line_50ms_apart():
    """animedub/mix.py:27-30 -- MUTE_POST=0.12 mutes into the next undubbed line 50 ms later."""
    m = mix.keep_mask(5 * SR, SR, [(1.0, 2.0)])
    # A nonverbal gasp / failed line at 2.05s should not have its onset muted.
    assert m[int(2.08 * SR)] > 0.9


def test_mix_limiter_leaks_initial_transient_and_true_peak():
    """animedub/mix.py:98-99 -- pedalboard.Limiter leaks sample-0 transients above -1 dBFS and true peaks > -1 dBTP."""
    t = np.arange(SR * 2) / SR
    sig = (0.99 * np.sin(2 * np.pi * 11999.0 * t + 0.1))[:, None].astype("float32")
    sig = np.repeat(sig, 2, axis=1)
    y = mix.limit(sig, SR)   # lead: originally tested pedalboard.Limiter directly
    sample_peak_db = 20 * np.log10(np.max(np.abs(y)))
    true_peak_db = 20 * np.log10(np.max(np.abs(audio.resample(y[SR:], SR, SR * 4))))
    assert sample_peak_db <= -1.0 + 1e-3
    assert true_peak_db <= -1.0 + 1e-3


def test_mix_render_rerunning_duplicates_notes(tmp_path):
    """animedub/mix.py:64 -- re-running mix.render appends 'cut at next line' again."""
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "clip.wav", np.zeros((4 * SR, 2), "float32"), SR)
    audio.write(wd / "inst.wav", np.zeros((4 * SR, 2), "float32"), SR)
    audio.write(wd / "voc.wav", np.zeros((4 * SR, 2), "float32"), SR)
    fitted = wd / "lines" / "0000.wav"
    audio.write(fitted, _tone(2.0, ch=2), SR)

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "instrumental": str(wd / "inst.wav"), "vocals": str(wd / "voc.wav")},
        segments=[
            Segment(id=0, start=0.5, end=1.5, kind="speech", en="Hi", fitted_path=str(fitted), status="fitted"),
            Segment(id=1, start=1.8, end=2.5, kind="nonverbal"),
        ],
    )
    mix.render(job)
    mix.render(job)
    assert job.segments[0].notes.count("cut at next line") == 1


def test_dub_silent_tts_output_mutes_original_japanese(tmp_path):
    """animedub/dub.py:112,152 & mix.py:54 -- silent TTS writes 0-sample fitted_path, muting original Japanese."""
    wd = tmp_path / "job"
    wd.mkdir()
    voc = np.zeros((3 * SR, 2), "float32")
    # Put audible original Japanese voice in [0.5, 1.5]
    voc[int(0.5 * SR):int(1.5 * SR)] = _tone(1.0, db=-12.0, ch=2)
    audio.write(wd / "vocals.wav", voc, SR)
    audio.write(wd / "inst.wav", np.zeros((3 * SR, 2), "float32"), SR)
    audio.write(wd / "clip.wav", voc, SR)

    class SilentWorker:
        def synth(self, text, spk, out, **kw):
            audio.write(out, np.zeros((SR // 2, 1), "float32"), SR)
            return {"ok": True, "out": out, "sec": 0.5, "wall": 0.01, "error": None}

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "vocals": str(wd / "vocals.wav"), "instrumental": str(wd / "inst.wav")},
        segments=[Segment(id=0, start=0.5, end=1.5, kind="speech", ja="待て", en="Wait")],
    )
    dub.run(job, SilentWorker())
    mix_path = mix.render(job)
    out, _ = audio.read(mix_path, sr=SR)
    # Original Japanese voice should still be present rather than muted to silence.
    assert audio.active_level_db(out[int(0.6 * SR):int(1.4 * SR)], SR) > -30.0


def test_dub_worker_crash_aborts_run_instead_of_marking_failed(tmp_path):
    """animedub/dub.py:80 -- _take catches TimeoutError but not RuntimeError when worker dies mid-run."""
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "vocals.wav", _tone(3.0), SR)

    class CrashingWorker:
        def __init__(self):
            self.n = 0
        def synth(self, text, spk, out, **kw):
            self.n += 1
            if self.n == 1:
                raise RuntimeError("TTS worker exited (code -11)")
            audio.write(out, _tone(0.8), SR)
            return {"ok": True, "out": out, "sec": 0.8, "wall": 0.01, "error": None}

    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"vocals": str(wd / "vocals.wav")},
        segments=[
            Segment(id=0, start=0.2, end=1.0, kind="speech", en="One"),
            Segment(id=1, start=1.5, end=2.3, kind="speech", en="Two"),
        ],
    )
    counts = dub.run(job, CrashingWorker())
    assert counts["failed"] == 1


def test_dub_translate_stage_overwrites_existing_translations(tmp_path, monkeypatch):
    """animedub/dub.py:56-59 & translate.py:89 -- retrying one missing translation overwrites already-translated lines."""
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "vocals.wav", _tone(4.0), SR)
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd),
        paths={"vocals": str(wd / "vocals.wav")},
        segments=[
            Segment(id=0, start=0.2, end=1.2, kind="speech", ja="待てよ", en="Hold on! (edited)", status="fitted"),
            Segment(id=1, start=1.8, end=2.8, kind="speech", ja="何だ", en="", status="new"),
        ],
    )
    monkeypatch.setattr(
        translate, "_call_claude",
        lambda prompt, model: json.dumps([{"id": 0, "en": "Wait up!"}, {"id": 1, "en": "What is it?"}]),
    )
    dub.translate_stage(job)
    assert job.segments[0].en == "Hold on! (edited)"
    assert job.segments[0].status == "fitted"


def test_dub_shorten_missing_id_wastes_retake_and_overcounts(tmp_path, monkeypatch):
    """animedub/dub.py:148-157 -- if shorten() drops an id, round 1 re-synthesizes identical text & overcounts."""
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "vocals.wav", _tone(3.0), SR)
    calls = []

    class LongWorker:
        def synth(self, text, spk, out, **kw):
            calls.append((text, kw.get("duration_factor")))
            audio.write(out, _tone(2.5), SR)
            return {"ok": True, "out": out, "sec": 2.5, "wall": 0.01, "error": None}

    monkeypatch.setattr(translate, "_call_claude", lambda prompt, model: json.dumps([{"id": 999, "en": "Other"}]))
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=3.0, workdir=str(wd),
        paths={"vocals": str(wd / "vocals.wav")},
        segments=[Segment(id=0, start=0.5, end=1.5, kind="speech", ja="長い台詞", en="Very long English sentence here")],
    )
    counts = dub.run(job, LongWorker())
    assert counts["shortened"] == 0
    # 2.5 s for a ~1 s slot cannot fit even at MIN_DF, so the retake is skipped in
    # favour of shortening; unchanged text then must not be re-synthesized either.
    assert len(calls) == 1


def test_translate_parse_lines_null_and_empty():
    """animedub/translate.py:75-76 -- null `en` becomes literal 'None', and empty array [] is accepted silently."""
    parsed = translate._parse_lines('[{"id": 0, "en": null}]')
    assert parsed[0] == ""
    with pytest.raises(ValueError):
        translate._parse_lines("[]")


def test_tts_worker_relative_path_breaks_after_chdir(tmp_path, monkeypatch):
    """animedub/tts.py:166-170 & engines/tts_worker.py:29 -- worker chdirs so relative paths fail."""
    worker_dir = tmp_path / "model_dir"
    caller_dir = tmp_path / "caller_dir"
    worker_dir.mkdir()
    caller_dir.mkdir()
    (caller_dir / "spk.wav").write_bytes(b"RIFF")

    fake_worker = tmp_path / "fake_chdir_worker.py"
    fake_worker.write_text(textwrap.dedent(f"""
        import json, os, sys
        from pathlib import Path
        os.chdir({str(worker_dir)!r})
        sys.stdout.write(json.dumps({{"ready": True}}) + "\\n")
        sys.stdout.flush()
        for line in sys.stdin:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            ok = Path(req["spk"]).is_file()
            sys.stdout.write(json.dumps({{"id": req["id"], "ok": ok, "out": req["out"], "sec": 0.5, "wall": 0.01, "error": None if ok else "spk not found"}}) + "\\n")
            sys.stdout.flush()
    """), encoding="utf-8")

    monkeypatch.chdir(caller_dir)
    with TTSWorker(ready_timeout=5, worker_script=fake_worker, python_executable=sys.executable) as w:
        res = w.synth("hi", spk=Path("spk.wav"), out=Path("out.wav"))
    assert res["ok"] is True, res["error"]


def test_segment_merge_contained_region_shrinks():
    """animedub/segment.py:48-49 -- merging a contained region shrinks the previous region's end."""
    assert segment.merge([(0.0, 5.0), (1.0, 2.0)]) == [(0.0, 5.0)]


def test_segment_build_segments_length_mismatch_raises():
    """animedub/segment.py:69 -- mismatched regions/texts silently truncates instead of raising."""
    with pytest.raises(ValueError):
        segment.build_segments([(0.0, 1.0), (2.0, 3.0)], ["はい"])


def test_segment_classify_nonverbal_with_emoji():
    """animedub/segment.py:29,55-64 -- emoji is not stripped by _PUNCT, turning nonverbal/empty into speech."""
    assert segment.classify("あっ😀") == "nonverbal"

def test_separate_prepare_resume_ignores_changed_window(tmp_path):
    """animedub/separate.py:67-74 -- resume checks only file existence, ignoring changed clip_start/clip_dur."""
    src = tmp_path / "ep.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
         "-c:a", "aac", str(src)],
        check=True,
    )
    wd = tmp_path / "job"
    wd.mkdir()
    job1 = Job(source=str(src), clip_start=0.0, clip_dur=1.0, workdir=str(wd))
    separate.extract_clip(job1, wd / "clip.wav")
    audio.write(wd / "vocals.wav", np.zeros((SR, 2), "float32"), SR)
    audio.write(wd / "instrumental.wav", np.zeros((SR, 2), "float32"), SR)

    job2 = Job(source=str(src), clip_start=0.0, clip_dur=2.5, workdir=str(wd))
    separate.prepare(job2)
    clip_data, _ = audio.read(wd / "clip.wav", sr=None)
    assert abs(len(clip_data) / SR - 2.5) < 0.05


def test_speakers_assign_zero_duration_segment_crashes(tmp_path):
    """animedub/speakers.py:170 -- zero-duration or past-EOF segment passes 0 samples to ECAPA and crashes."""
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "vocals.wav", _tone(2.0), SR)
    job = Job(
        source="ep.mp4", clip_start=0.0, clip_dur=2.0, workdir=str(wd),
        paths={"vocals": str(wd / "vocals.wav")},
        segments=[
            Segment(id=0, start=0.2, end=1.4, kind="speech"),
            Segment(id=1, start=2.5, end=3.0, kind="speech"),
        ],
    )
    speakers.assign(job)
    assert job.segments[1].speaker is not None


def test_mix_mux_strips_chapters_and_matches_duration(tmp_path):
    """animedub/mix.py:106-114 -- mux omits -map_chapters -1 so chapter tracks span source length."""
    src = tmp_path / "src.mp4"
    meta = tmp_path / "meta.txt"
    meta.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=5000\ntitle=FullEp\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=320x240:r=24000/1001:d=5",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=5",
         "-i", str(meta), "-map_metadata", "2", "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-c:a", "aac", str(src)],
        check=True,
    )
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "clip.wav", np.zeros((2 * SR, 2), "float32"), SR)
    audio.write(wd / "dub_mix.wav", np.zeros((2 * SR, 2), "float32"), SR)
    job = Job(
        source=str(src), clip_start=1.0, clip_dur=2.0, workdir=str(wd),
        paths={"clip": str(wd / "clip.wav"), "dub_mix": str(wd / "dub_mix.wav")},
    )
    out = mix.mux(job)
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type,duration", "-of", "json", str(out)],
        text=True,
    ))
    data_streams = [s for s in probe["streams"] if s["codec_type"] == "data"]
    assert data_streams == [], f"Unexpected data/chapter stream embedded: {data_streams}"
