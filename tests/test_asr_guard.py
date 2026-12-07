"""CPU-only tests for the ASR hallucination guard (no model is loaded)."""
from animedub import segment
from animedub.asr import apply_guard, hallucination_reason
from animedub.manifest import Segment

SONGS = [
    ("グッドウウゥゥフゥフゥフゥフゥフゥフゥフゥフゥ…", 9.7),
    ("…アスタローなど、マスター・イルマス・ア・ア・ア・ア・ア・ア・ア…", 5.0),
    ("…ディテクションウォディングラセス。ウィーズ、ノーワンもノートサス", 5.0),
]

NORMAL = [
    ("待てよ、入間くん！", 1.2),
    ("何してるの？", 0.8),
    ("アスモデウス・アリスです。よろしくお願いします。", 2.5),
    ("ハンバーガー食べたい", 1.5),
]


def test_song_outputs_are_flagged():
    for text, dur in SONGS:
        assert hallucination_reason(text, dur), text


def test_normal_lines_pass():
    for text, dur in NORMAL:
        assert hallucination_reason(text, dur) is None, text


def test_hit_bound_is_flagged():
    assert hallucination_reason("はい", 0.5, hit_bound=True) == "hit token limit"


def test_guard_skips_a_song_run():
    lines = [("ああ", 1.0), *SONGS[:3]]           # 3 of 4 flagged
    segs = [Segment(id=i, start=float(i), end=i + 1.0, ja=t) for i, (t, _) in enumerate(lines)]
    reasons = [hallucination_reason(t, d) for t, d in lines]
    apply_guard(segs, reasons)
    assert all(s.kind == "skip" for s in segs)
    assert all("asr: likely song" in s.notes for s in segs)


def test_guard_leaves_a_normal_run_alone():
    lines = [("待てよ！", 1.0), ("何してるの？", 1.0), ("あっ", 0.4), ("ハンバーガー食べたい", 1.5)]
    regions = [(float(i), i + 1.0) for i in range(len(lines))]
    segs = segment.build_segments(regions, [t for t, _ in lines])
    apply_guard(segs, [None] * len(lines))
    assert [s.kind for s in segs] == ["speech", "speech", "nonverbal", "speech"]
    assert not any(s.notes for s in segs)
