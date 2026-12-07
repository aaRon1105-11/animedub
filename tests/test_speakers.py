"""Speaker clustering and reference clips with synthetic embeddings (no ECAPA).

`speakers.embed` is monkeypatched, so these run on the CPU in a second and the
real model download/cache is never touched.
"""
import numpy as np
import pytest

from animedub import audio, speakers
from animedub.manifest import Job, Segment

SR = 48000

# (start, dur, kind) — durations are all different so the fake embedder can
# look a line up by its length alone.
LINES = [
    (0.5, 3.0, "speech"),      # A
    (4.0, 4.0, "speech"),      # B
    (9.0, 2.0, "speech"),      # A
    (11.5, 2.5, "speech"),     # B
    (14.5, 1.0, "nonverbal"),  # A
    (16.0, 0.5, "speech"),     # B, but too short to cluster on its own
]
# Two tight groups, roughly orthogonal: cosine distance between groups ~1.0.
VECTORS = {
    3.0: [1.0, 0.05, 0.0],
    2.0: [1.0, -0.03, 0.02],
    1.0: [0.9, 0.1, -0.05],    # the non-verbal A gasp
    4.0: [0.02, 1.0, 0.0],
    2.5: [0.05, 1.0, -0.04],
    0.5: [0.0, 1.0, 0.05],     # short line sits clearly in B
    0.6: [1.0, 0.02, 0.0],     # all-short single-speaker case
    0.7: [1.0, -0.02, 0.0],
    0.8: [0.95, 0.05, 0.0],
    15.0: [1.0, 0.0, 0.0],     # over-long line: must be trimmed, not copied whole
}


def make_job(tmp_path, lines, extra=(), amp_db=-20.0):
    end = max(s + d for s, d, _ in lines) + 1.0
    x = np.zeros((int(end * SR), 2), "float32")
    for start, dur, _ in lines:
        a = int(start * SR)
        t = np.arange(int(dur * SR)) / SR
        x[a:a + len(t), :] = (10 ** (amp_db / 20)) * np.sqrt(2) * np.sin(
            2 * np.pi * 220 * t)[:, None]
    wd = tmp_path / "job"
    wd.mkdir()
    audio.write(wd / "vocals.wav", x, SR)
    job = Job(source="ep.mp4", clip_start=0.0, clip_dur=end, workdir=str(wd),
              paths={"clip": str(wd / "clip.wav"), "vocals": str(wd / "vocals.wav"),
                     "instrumental": str(wd / "instrumental.wav")})
    job.segments = [Segment(id=i, start=s, end=s + d, kind=k)
                    for i, (s, d, k) in enumerate(list(lines) + list(extra))]
    return job


@pytest.fixture
def fake_embed(monkeypatch):
    monkeypatch.setattr(speakers, "load_model", lambda device="cpu": None)
    monkeypatch.setattr(speakers, "embed",
                        lambda x: np.asarray(VECTORS[round(len(x) / 16000, 2)], dtype="float32"))


def test_clusters_orders_and_places_short_line(tmp_path, fake_embed):
    job = make_job(tmp_path, LINES, extra=[(17.0, 1.0, "skip")])
    speakers.assign(job)

    # B speaks 7.0 s, A 6.0 s -> B must be S0 even though A is heard first.
    assert job.speakers["S0"]["lines"] == 3
    assert job.speakers["S1"]["lines"] == 3
    assert job.speakers["S0"]["seconds"] == pytest.approx(7.0)
    assert job.speakers["S1"]["seconds"] == pytest.approx(6.0)
    assert [s.speaker for s in job.segments] == ["S1", "S0", "S1", "S0", "S1", "S0", None]

    # the manifest, not just the in-memory objects, carries the labels
    loaded = Job.load(tmp_path / "job")
    assert [s.speaker for s in loaded.segments] == ["S1", "S0", "S1", "S0", "S1", "S0", None]


def test_reference_clips_are_written_sane(tmp_path, fake_embed):
    job = make_job(tmp_path, LINES)
    speakers.assign(job)
    for sid in ("S0", "S1"):
        ref = job.speakers[sid]["ref"]
        x, sr = audio.read(ref, sr=None)
        assert sr == 48000 and x.shape[1] == 1
        peak = float(np.max(np.abs(x)))
        assert peak == pytest.approx(10 ** (-3 / 20), abs=0.01)   # -3 dBFS
        assert 1.0 < len(x) / sr <= speakers.REF_MAX + 0.1
    # A's reference keeps speech only: 3.0 + 2.0 s plus one 0.15 s gap.
    a, _ = audio.read(job.speakers["S1"]["ref"], sr=None)
    assert len(a) / SR == pytest.approx(5.15, abs=0.02)
    # B's includes the short line: 4.0 + 2.5 + 0.5 s plus two gaps.
    b, _ = audio.read(job.speakers["S0"]["ref"], sr=None)
    assert len(b) / SR == pytest.approx(7.3, abs=0.02)


def test_single_long_line_means_one_speaker(tmp_path, fake_embed):
    lines = [(0.0, 0.6, "speech"), (1.0, 0.7, "speech"), (2.0, 0.8, "nonverbal")]
    job = make_job(tmp_path, lines)
    speakers.assign(job)
    assert list(job.speakers) == ["S0"]
    assert {s.speaker for s in job.segments} == {"S0"}


def test_long_line_is_trimmed_to_the_cap(tmp_path, fake_embed):
    job = make_job(tmp_path, [(0.5, 15.0, "speech")])
    speakers.assign(job)
    ref, _ = audio.read(job.speakers["S0"]["ref"], sr=None)
    assert len(ref) / SR == pytest.approx(speakers.REF_MAX, abs=0.01)


def test_silent_line_is_not_used_in_reference(tmp_path, fake_embed):
    lines = [(0.5, 3.0, "speech"), (5.0, 2.0, "speech")]
    job = make_job(tmp_path, lines)
    # second line is pure silence, so it must not end up in the reference
    x, _ = audio.read(job.path("vocals"), sr=None)
    x[5 * SR:7 * SR] = 0.0
    audio.write(job.path("vocals"), x, SR)
    speakers.assign(job)
    ref, _ = audio.read(job.speakers["S0"]["ref"], sr=None)
    assert len(ref) / SR == pytest.approx(3.0, abs=0.02)
