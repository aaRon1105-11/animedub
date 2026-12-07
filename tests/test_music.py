import numpy as np
from types import SimpleNamespace as N

from animedub import music

SR = 16000


def _tone(sec, db, f=220.0):
    t = np.arange(int(sec * SR)) / SR
    return (np.sin(2 * np.pi * f * t) * 10 ** (db / 20) * np.sqrt(2)).astype("float32")


def _speechy(sec, db):
    # 0.6 s on / 0.4 s off, like dialogue
    x = _tone(sec, db, 180.0)
    t = np.arange(len(x)) / SR
    return x * ((t % 1.0) < 0.6)


def test_song_found_and_dialogue_ignored():
    dlg_v, dlg_m = _speechy(60, -25), _tone(60, -45, 110)          # BGM 20 dB under voices
    song_v, song_m = _tone(40, -28, 330), _tone(40, -25, 110)      # backing as loud as singer
    v = np.concatenate([dlg_v, song_v, dlg_v])
    m = np.concatenate([dlg_m, song_m, dlg_m])
    spans = music.spans_from_flags(music.window_flags(v, m, SR))
    assert spans == [(60.0, 100.0)]


def test_short_swell_is_not_a_song():
    flags = np.array([0, 1, 1, 1, 0, 0, 0], bool)                  # 15 s
    assert music.spans_from_flags(flags) == []


def test_one_quiet_window_is_bridged():
    flags = np.array([1, 1, 0, 1, 1], bool)
    assert music.spans_from_flags(flags) == [(0.0, 25.0)]


def test_mark_songs_needs_majority_overlap():
    segs = [N(start=0, end=4, kind="speech", notes=[]), N(start=18, end=24, kind="speech", notes=[]),
            N(start=10, end=12, kind="speech", notes=[])]
    assert music.mark_songs(segs, [(9.0, 20.0)]) == 1
    assert [s.kind for s in segs] == ["speech", "speech", "skip"]
