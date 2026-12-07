"""Fast CPU unit tests for animedub.evaluate metric functions and CLI hook."""
from __future__ import annotations

import shutil

import numpy as np
import pytest

from animedub import cli, evaluate
from animedub.manifest import Job


def test_find_lag_recovers_120ms_shift_and_shift_audio_aligns():
    sr = 8000
    rng = np.random.default_rng(42)
    job_inst = rng.normal(0.0, 0.2, int(3.0 * sr)).astype("float32")
    shift_samples = int(round(0.120 * sr))
    ref_inst = np.concatenate([np.zeros(shift_samples, "float32"), job_inst[:-shift_samples]])

    lag_ms, corr = evaluate.find_lag(job_inst, ref_inst, sr=sr, max_lag_s=2.0)
    assert lag_ms == pytest.approx(120.0, abs=0.5)
    assert corr > 0.99

    aligned = evaluate.shift_audio(ref_inst, sr, lag_ms)
    lag_after, corr_after = evaluate.find_lag(job_inst, aligned, sr=sr, max_lag_s=2.0)
    assert abs(lag_after) < 1.0
    assert corr_after > 0.97

    # Also test negative lag (reference occurs earlier than job)
    ref_early = np.concatenate([job_inst[shift_samples:], np.zeros(shift_samples, "float32")])
    neg_lag_ms, neg_corr = evaluate.find_lag(job_inst, ref_early, sr=sr, max_lag_s=2.0)
    assert neg_lag_ms == pytest.approx(-120.0, abs=0.5)
    assert neg_corr > 0.99


def test_snr_db_identical_and_noise_and_spans():
    sr = 48000
    t = np.arange(sr) / sr
    sig = (0.3 * np.sin(2 * np.pi * 220.0 * t))[:, None].astype("float32")

    assert evaluate.snr_db(sig, sig, sr=sr) > 100.0

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, float(np.std(sig)), sig.shape).astype("float32")
    noise_snr = evaluate.snr_db(sig, sig + noise, sr=sr)
    assert noise_snr is not None
    assert -1.5 < noise_snr < 1.5

    # Span restriction ignores huge error outside the span
    bad_est = sig.copy()
    bad_est[int(0.6 * sr):] = 0.0
    assert evaluate.snr_db(sig, bad_est, spans=[(0.0, 0.5)], sr=sr) > 100.0
    assert evaluate.snr_db(sig, bad_est, spans=[(0.6, 1.0)], sr=sr) == pytest.approx(0.0, abs=0.2)


def test_span_iou_identical_disjoint_and_partial():
    spans = [(0.5, 1.5), (3.0, 4.2)]
    assert evaluate.span_iou(spans, spans, duration=5.0) == pytest.approx(1.0)
    assert evaluate.span_iou([(0.0, 1.0)], [(2.0, 3.0)], duration=4.0) == pytest.approx(0.0)
    assert evaluate.span_iou([(0.0, 2.0)], [(1.0, 3.0)], duration=4.0) == pytest.approx(1.0 / 3.0, abs=0.02)
    assert evaluate.span_iou([], [], duration=2.0) == pytest.approx(1.0)


def test_chrf_identical_and_unrelated():
    s = "We have to draw the magic circle before the ink dries!"
    assert evaluate.chrf(s, s) == pytest.approx(100.0)
    assert evaluate.chrf("No", "No") == pytest.approx(100.0)
    assert evaluate.chrf(s, "zzzz xxxx qqqq 12345") < 5.0
    assert evaluate.corpus_chrf([s, "Hold on!"], [s, "Hold on!"]) == pytest.approx(100.0)


def test_match_lines_by_largest_overlap():
    ours = [
        (0.5, 1.5),   # overlaps ref 0 by 0.8 s, ref 1 by 0.1 s -> 0
        (2.0, 3.0),   # no overlap -> None
        (4.0, 6.0),   # overlaps ref 2 (3.5-4.3 -> 0.3 s) and ref 3 (4.5-6.2 -> 1.5 s) -> 3
    ]
    refs = [
        (0.7, 1.6),   # 0
        (1.4, 1.8),   # 1
        (3.5, 4.3),   # 2
        (4.5, 6.2),   # 3
    ]
    assert evaluate.match_lines(ours, refs) == [0, None, 3]


def test_prosody_helpers_on_synthetic_signals():
    sr = 16000
    t = np.arange(sr) / sr
    # Frequency sweep from 150 Hz to 300 Hz (~12 semitones)
    freq = 150.0 * (2.0 ** t)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    sweep = (0.3 * np.sin(phase)).astype("float32")
    f0_rng = evaluate.f0_range_semitones(sweep, sr=sr)
    assert f0_rng is not None and 8.0 < f0_rng < 13.5

    # Two signals with matching rising envelope should have high energy contour correlation
    env = np.linspace(0.05, 0.8, sr).astype("float32")
    a = env * np.sin(2 * np.pi * 220 * t).astype("float32")
    b = env * np.sin(2 * np.pi * 330 * t).astype("float32")
    r = evaluate.energy_contour_corr(a, b, sr=sr)
    assert r is not None and r > 0.95


def test_cli_compare_wiring(tmp_path, monkeypatch, capsys):
    wd = tmp_path / "job"
    Job(source="ep.mp4", clip_start=0.0, clip_dur=10.0, workdir=str(wd)).save()
    ref = tmp_path / "ref.mp4"
    ref.write_bytes(b"MP4")
    out = tmp_path / "eval_out"

    seen = {}

    def fake_compare(job_dir, ref_video, out_dir=None):
        seen["args"] = (job_dir, ref_video, out_dir)
        return {
            "outputs": {
                "report_md": str(out / "report.md"),
                "report_json": str(out / "report.json"),
                "ab_mp4": str(out / "ab.mp4"),
            }
        }

    monkeypatch.setattr(shutil, "which", lambda name: f"C:/fake/{name}.exe")
    monkeypatch.setattr(evaluate, "compare", fake_compare)
    rc = cli.main(["compare", str(wd), str(ref), "--out", str(out)])
    assert rc == 0
    assert seen["args"] == (wd.resolve(), ref.resolve(), out.resolve())
    stdout = capsys.readouterr().out
    assert "report.md" in stdout and "ab.mp4" in stdout


def test_compare_end_to_end_synthetic(tmp_path, monkeypatch):
    import json
    from animedub import audio, segment, speakers
    from animedub.manifest import Segment

    sr = 48000
    dur = 6.0
    n = int(dur * sr)
    t = np.arange(n) / sr

    # Instrumental: deterministic broadband noise + tone so cross-correlation is sharp
    rng = np.random.default_rng(123)
    inst = (0.05 * rng.normal(0.0, 1.0, (n, 2))).astype("float32")

    def _voice(sec: float, freq: float, db: float) -> np.ndarray:
        tt = np.arange(int(sec * sr)) / sr
        amp = (10 ** (db / 20)) * np.sqrt(2)
        f = freq * (1.0 + 0.15 * np.sin(2 * np.pi * 2.0 * tt))
        ph = 2 * np.pi * np.cumsum(f) / sr
        return (amp * np.sin(ph))[:, None].astype("float32")

    wd = tmp_path / "job"
    (wd / "lines").mkdir(parents=True)

    ja_voc = np.zeros((n, 2), "float32")
    ja_voc[int(0.5 * sr):int(2.0 * sr)] = _voice(1.5, 220.0, -16.0)
    ja_voc[int(3.0 * sr):int(4.5 * sr)] = _voice(1.5, 300.0, -24.0)

    line0 = _voice(1.4, 210.0, -16.0)
    line1 = _voice(1.6, 290.0, -24.0)
    audio.write(wd / "lines" / "0000.wav", line0[:, 0], sr)
    audio.write(wd / "lines" / "0001.wav", line1[:, 0], sr)

    dub_mix = inst.copy()
    dub_mix[int(0.5 * sr):int(0.5 * sr) + len(line0)] += line0
    dub_mix[int(3.0 * sr):int(3.0 * sr) + len(line1)] += line1

    audio.write(wd / "clip.wav", inst + ja_voc, sr)
    audio.write(wd / "vocals.wav", ja_voc, sr)
    audio.write(wd / "instrumental.wav", inst, sr)
    audio.write(wd / "dub_mix.wav", dub_mix, sr)

    job = Job(
        source=str(tmp_path / "ja.mp4"),
        clip_start=0.0,
        clip_dur=dur,
        workdir=str(wd),
        paths={
            "clip": str(wd / "clip.wav"),
            "vocals": str(wd / "vocals.wav"),
            "instrumental": str(wd / "instrumental.wav"),
            "dub_mix": str(wd / "dub_mix.wav"),
        },
        segments=[
            Segment(id=0, start=0.5, end=2.0, kind="speech", speaker="S0",
                    ja="行くよ！", en="Let's go!", fitted_path=str(wd / "lines" / "0000.wav"), status="fitted"),
            Segment(id=1, start=3.0, end=4.5, kind="speech", speaker="S1",
                    ja="待って…", en="Wait for me.", fitted_path=str(wd / "lines" / "0001.wav"), status="fitted"),
        ],
    )
    job.save()

    # Build reference stems shifted +100 ms so alignment shift (>40 ms) triggers
    shift_s = int(0.100 * sr)
    ref_dir = tmp_path / "eval_out" / "ref"
    ref_dir.mkdir(parents=True)
    ref_inst = np.concatenate([np.zeros((shift_s, 2), "float32"), inst[:-shift_s]])
    ref_voc = np.zeros((n, 2), "float32")
    a0, b0 = int(round(0.6 * sr)), int(round(2.1 * sr))
    a1, b1 = int(round(3.1 * sr)), int(round(4.6 * sr))
    ref_voc[a0:b0] = _voice((b0 - a0) / sr, 200.0, -16.0)
    ref_voc[a1:b1] = _voice((b1 - a1) / sr, 280.0, -24.0)
    ref_clip = ref_inst + ref_voc

    audio.write(ref_dir / "clip.wav", ref_clip, sr)
    audio.write(ref_dir / "vocals.wav", ref_voc, sr)
    audio.write(ref_dir / "instrumental.wav", ref_inst, sr)
    audio.write(ref_dir / "our_inst.wav", inst, sr)

    monkeypatch.setattr(
        evaluate, "_ensure_stems",
        lambda j, rv, rd: (ref_dir / "clip.wav", ref_dir / "vocals.wav", ref_dir / "instrumental.wav", ref_dir / "our_inst.wav"),
    )
    monkeypatch.setattr(segment, "vad_regions", lambda p: [(0.5, 2.0), (3.0, 4.5)])
    monkeypatch.setattr(speakers, "load_model", lambda device="cpu": None)
    monkeypatch.setattr(speakers, "embed", lambda x: np.array([1.0, 0.0, 0.0], dtype="float32"))
    monkeypatch.setattr(evaluate, "transcribe_en", lambda x, spans: ["Let's go!", "Wait for me."])
    monkeypatch.setattr(evaluate, "mux_ab", lambda j, ref_p, out_p: out_p.write_bytes(b"MP4") or out_p)

    out_dir = tmp_path / "eval_out"
    report = evaluate.compare(wd, tmp_path / "ref.mp4", out_dir)

    al = report["summary"]["alignment"]
    assert al["shifted"] is True
    assert al["lag_ms"] == pytest.approx(100.0, abs=1.0)
    assert report["summary"]["background"]["our_snr_db"] > 100.0
    assert report["summary"]["timing"]["matched_lines"] == 2
    assert report["summary"]["timing"]["onset_abs_median_ms"] == pytest.approx(0.0, abs=1.0)
    assert report["summary"]["translation"]["corpus_chrf"] == pytest.approx(100.0)
    assert report["summary"]["voice"]["per_speaker"]["S0"]["mean_cos_vs_ja"] == pytest.approx(1.0)
    assert (out_dir / "report.json").is_file()
    assert (out_dir / "report.md").is_file()
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "## Translation Comparison" in md and "Let's go!" in md
    loaded = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert loaded["summary"]["translation"]["corpus_chrf"] == pytest.approx(100.0)

