"""Engine-free tests for timing, levels, masking, classification and syllables."""
import numpy as np

from animedub import audio, fit, levels, mix, segment
from animedub.translate import count_syllables

SR = 48000


def tone(sec, db=-20.0, f=220.0, ch=1):
    t = np.arange(int(sec * SR)) / SR
    x = (10 ** (db / 20)) * np.sqrt(2) * np.sin(2 * np.pi * f * t)
    return np.repeat(x[:, None], ch, axis=1).astype("float32")


def pad(x, before, after):
    z = lambda s: np.zeros((int(s * SR), x.shape[1]), "float32")
    return np.concatenate([z(before), x, z(after)])


def test_trim_silence_removes_padding():
    x = pad(tone(1.0), 0.5, 0.7)
    y = fit.trim_silence(x, SR)
    assert abs(len(y) / SR - 1.0) < 0.1


def test_fit_speeds_up_within_cap():
    r = fit.fit(tone(2.2), SR, target=2.0, max_dur=2.0)
    assert r.verdict == "ok" and 1.09 < r.stretch < 1.11
    assert abs(r.final_dur - 2.0) < 0.06


def test_fit_flags_too_long_instead_of_chipmunking():
    r = fit.fit(tone(3.0), SR, target=2.0, max_dur=2.0)
    assert r.verdict == "too_long" and r.stretch == fit.MAX_SPEEDUP


def test_fit_leaves_natural_length_alone():
    r = fit.fit(tone(1.8), SR, target=2.0, max_dur=2.4)
    assert r.verdict == "ok" and r.stretch == 1.0


def test_slot_borrows_silence_but_not_next_line():
    assert abs(fit.slot_max(10.0, 12.0, next_start=20.0, clip_end=60) - 2.6) < 1e-6
    assert abs(fit.slot_max(10.0, 12.0, next_start=12.3, clip_end=60) - 2.2) < 1e-6


def test_level_match_whisper_vs_shout():
    loud_ref, quiet_dub = tone(1.0, db=-8), tone(1.0, db=-24)
    out, g = levels.match(quiet_dub, loud_ref, SR)
    assert abs(audio.active_level_db(out, SR) - audio.active_level_db(loud_ref, SR)) < 1.0
    assert g > 15


def test_level_gain_is_capped():
    out, g = levels.match(tone(1.0, db=-60), tone(1.0, db=-6), SR)
    assert g == levels.MAX_GAIN_DB


def test_level_shape_follows_crescendo():
    ref = np.concatenate([tone(0.5, -30), tone(0.5, -25), tone(0.5, -15), tone(0.5, -8)])
    dub = tone(2.0, -20)
    out, _ = levels.match(dub, ref, SR)
    first, last = audio.active_level_db(out[: SR // 2], SR), audio.active_level_db(out[-SR // 2:], SR)
    assert last - first > 8


def test_keep_mask_mutes_only_dubbed_spans():
    m = mix.keep_mask(10 * SR, SR, [(2.0, 3.0)])
    assert m[int(1.0 * SR)] == 1.0 and m[int(2.5 * SR)] == 0.0 and m[int(5.0 * SR)] == 1.0
    assert m[int((3.0 + mix.MUTE_POST - 0.03) * SR)] == 0.0     # word tail stays muted


def test_classify_nonverbal():
    for t in ["あっ", "えっ！？", "うわぁ…", "ハハハハ", "はぁはぁ", "あははは", "", "…"]:
        assert segment.classify(t) == "nonverbal", t
    for t in ["はい", "待てよ、入間くん！", "何してるの？"]:
        assert segment.classify(t) == "speech", t


def test_merge_regions():
    r = segment.merge([(0.0, 1.0), (1.2, 2.0), (3.0, 3.1), (5.0, 6.0)])
    assert r == [(0.0, 2.0), (5.0, 6.0)]


def test_syllables():
    assert count_syllables("Wait up, Iruma!") in (5, 6)
    assert count_syllables("No way!") == 2


def test_gpu_lock_taken_over_from_dead_owner(tmp_path, monkeypatch):
    from animedub import gpulock
    lock = tmp_path / "gpu.lock"
    monkeypatch.setattr(gpulock, "LOCK", lock)
    lock.write_text("999999 crashed-worker Mon")          # a PID that does not exist
    with gpulock.gpu_lock("test", poll=0.01):
        assert lock.read_text().split()[0] != "999999"
    assert not lock.exists()


def test_limit_is_transparent_below_ceiling():
    from animedub import mix
    sr = 48000
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((sr * 3, 2)) * 0.05).astype("float32")   # peaks well under -1 dBFS
    y = mix.limit(x, sr)
    assert np.allclose(x, y)


def test_limit_catches_peaks_without_raising_loudness():
    import pyloudnorm
    from animedub import mix
    sr = 48000
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((sr * 5, 2)) * 0.05).astype("float32")
    x[sr * 2: sr * 2 + 200] *= 30                                       # a loud transient
    x[:50] = 0.99                                                       # one at t=0 (no look-ahead room)
    y = mix.limit(x, sr)
    assert mix.true_peak(y, sr) <= 10 ** (-1.0 / 20) + 1e-4
    m = pyloudnorm.Meter(sr)
    assert m.integrated_loudness(y) <= m.integrated_loudness(x) + 0.05
    # No make-up gain: audio away from the two peaks is bit-for-bit untouched.
    assert np.array_equal(x[sr // 2: sr * 19 // 10], y[sr // 2: sr * 19 // 10])
    assert np.array_equal(x[sr * 3:], y[sr * 3:])                       # released fully afterwards
