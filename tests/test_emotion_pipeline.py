"""Emotion routing, the translator's vector guardrail, best-of-N selection
and the director helpers (no GPU, no network)."""
import json
from pathlib import Path

import numpy as np

from animedub import director, dub, rerank, translate
from animedub.manifest import Job, Segment

PRIOR = [0.1, 0.05, 0.1, 0.05, 0.0, 0.0, 0.05, 0.6]


def _job(tmp_path, **settings):
    j = Job(source="x.mp4", clip_start=0, clip_dur=10, workdir=str(tmp_path))
    j.settings.update(settings)
    return j


def _seg(i=1, start=0.0, end=2.0, snr=20.0, prior=PRIOR, **kw):
    return Segment(id=i, start=start, end=end, ja="あ", en="Hi.", speaker="S0",
                   prosody={"vocal_snr_db": snr, "emo_prior": prior}, **kw)


def test_route_baseline_is_always_audio(tmp_path):
    assert dub.route(_job(tmp_path), _seg())[0] == "audio"


def test_route_auto_short_and_bleed_fall_back_to_vector(tmp_path):
    j = _job(tmp_path, emo_route="auto", min_emo_audio_dur=1.2, snr_fallback_db=5.0)
    assert dub.route(j, _seg(end=2.0, snr=20))[0] == "audio"
    assert dub.route(j, _seg(end=0.8, snr=20)) == ("vector", "short (0.80s < 1.2s)")
    assert dub.route(j, _seg(end=2.0, snr=2.0))[0] == "vector"
    # no vector available -> audio, whatever the line looks like
    assert dub.route(j, _seg(end=0.8, prior=None))[0] == "audio"


def test_refined_vector_beats_prior(tmp_path):
    s = _seg(emo_vector=[0, 0.5, 0, 0, 0, 0, 0, 0.2])
    assert dub._vector_for(s)[1] == 0.5
    assert dub._vector_for(_seg())[7] == 0.6


def test_expressive_ids_picks_top_share(tmp_path):
    j = _job(tmp_path, rerank_n=3, rerank_top_pct=0.25)
    for i, (f0, db) in enumerate([(2, 0), (12, 8), (5, 1), (4, -2)]):
        s = _seg(i=i)
        s.prosody.update(f0_range_st=f0, db_delta=db)
        j.segments.append(s)
    assert dub.expressive_ids(j) == {1}
    j.settings["rerank_n"] = 1
    assert dub.expressive_ids(j) == set()


def test_clean_vector_guardrail_and_sum():
    # a soft line may not be pushed far into anger by the subtext
    v = translate.clean_vector([0, 0.9, 0, 0, 0, 0, 0, 0.1], PRIOR, "soft")
    assert v[1] <= PRIOR[1] + translate.GUARD_MARGIN + 1e-9
    # loud lines are not capped; sum is brought to <= 1
    v = translate.clean_vector([0.5, 0.9, 0, 0, 0, 0, 0, 0.4], PRIOR, "loud")
    assert abs(sum(v) - 1.0) < 1e-2 and v[1] > 0.4
    assert translate.clean_vector([1, 2, 3], PRIOR, "normal") is None
    assert translate.clean_vector("nope", PRIOR, "normal") is None


def test_parse_objects_keeps_vectors_and_plain_format():
    txt = 'ok [{"id": 1, "en": "Hey.", "emo_vector": [0,0,0,0,0,0,0,1]}, {"id": 2, "en": null}]'
    out = translate._parse_objects(txt)
    assert out[1]["emo_vector"][7] == 1 and out[2]["en"] == ""
    assert translate._parse_lines(txt) == {1: "Hey.", 2: ""}


def test_baseline_payload_unchanged():
    s = Segment(id=3, start=0, end=1, ja="はい", speaker="S0")
    assert translate._line_payload(s, 1.0, {}) == {
        "id": 3, "speaker": "S0", "ja": "はい", "seconds": 1.0,
        "syllable_budget": translate.budget_for(1.0)}


def test_pick_prefers_ok_then_rank_sum():
    m = [{"f0_err": 0.5, "energy_corr": 0.1, "cos_vs_ja": 0.4},
         {"f0_err": 0.1, "energy_corr": 0.6, "cos_vs_ja": 0.5},
         {"f0_err": 0.0, "energy_corr": 0.9, "cos_vs_ja": 0.6}]
    assert rerank.pick(m, ["ok", "ok", "ok"]) == 2
    assert rerank.pick(m, ["ok", "ok", "too_long"]) == 1
    # missing metrics do not crash and fall back to the voice score
    m2 = [{"f0_err": None, "energy_corr": None, "cos_vs_ja": 0.3},
          {"f0_err": None, "energy_corr": None, "cos_vs_ja": 0.7}]
    assert rerank.pick(m2, ["ok", "ok"]) == 1


def test_director_fixes_context_and_parse(tmp_path):
    j = _job(tmp_path)
    a = Segment(id=1, start=0, end=1, ja="剣のために", speaker="S0")
    b = Segment(id=2, start=5, end=6, ja="はい", speaker="S1", en="Yes.")
    j.segments = [a, b]
    assert director.apply_fixes(j, {"1": "試験のために", "2": "いいえ", "9": "x"}) == 1
    assert a.ja == "試験のために" and a.ja_raw == "剣のために"
    assert b.ja == "はい"                     # already translated: left alone
    j.director = {"speaker_profiles": {"S0": {"baseline": "calm", "shifts": [{"from_t": 0.5, "state": "angry"}],
                                              "relations": [{"to": "S1", "dynamic": "looks down on"}]}},
                  "addressees": {"1": "S1"}, "line_notes": {"1": "cold, keep it quiet"}}
    ctx = director.line_context(j, a)
    assert ctx == {"speaker_state": "calm", "addressee": "S1 (looks down on)", "line_note": "cold, keep it quiet"}
    a.start = 0.6
    assert director.line_context(j, a)["speaker_state"] == "angry"
    obj = director._parse('```json\n{"speaker_profiles": {}, "asr_fixes": {}}\n```')
    assert obj["asr_fixes"] == {}


def test_director_run_writes_series_state(tmp_path, monkeypatch):
    j = _job(tmp_path)
    j.segments = [Segment(id=1, start=0, end=1, ja="剣", speaker="S0")]
    seen = {}

    def fake_call(prompt, model):
        seen["prompt"] = prompt
        return json.dumps({"asr_fixes": {"1": "試験"}, "speaker_profiles": {"S0": {"name": "Agott"}},
                           "line_notes": {}, "addressees": {},
                           "updated_series_state": {"characters": {"Agott": "rival apprentice"}}})

    monkeypatch.setattr(translate, "_call_claude", fake_call)
    state = tmp_path / "series_state.json"
    state.write_text(json.dumps({"characters": {"Coco": "apprentice"}}), encoding="utf-8")
    out = director.run(j, series_state=state)
    assert out["asr_fixes"] == 1 and "Coco" in seen["prompt"]
    assert json.loads(state.read_text(encoding="utf-8"))["characters"]["Agott"]
    assert Job.load(tmp_path).director["speaker_profiles"]["S0"]["name"] == "Agott"


def test_dub_best_of_n_candidates_then_rerank(tmp_path):
    from test_dub import FakeWorker, _make_vocals

    class VecWorker(FakeWorker):
        def synth(self, text, spk, out, emo=None, emo_alpha=1.0, duration_factor=1.0,
                  lang="EN", timeout=300, emo_vector=None):
            r = super().synth(text, spk, out, emo, emo_alpha, duration_factor, lang, timeout)
            self.calls[-1]["emo_vector"] = emo_vector
            return {**r, "emo_vector": emo_vector}

    wd = tmp_path / "job"
    wd.mkdir()
    voc = _make_vocals(wd, 4.0, [(0.2, 1.6, -20.0), (2.0, 3.6, -12.0)])
    j = Job(source="ep.mp4", clip_start=0.0, clip_dur=4.0, workdir=str(wd), paths={"vocals": str(voc)},
            settings={"rerank_n": 3, "rerank_top_pct": 0.5, "emo_route": "auto",
                      "min_emo_audio_dur": 1.5, "emo_alpha": 0.6})
    for i, (st, en, f0, db) in enumerate([(0.2, 1.6, 3.0, 0.0), (2.0, 3.6, 12.0, 6.0)]):
        j.segments.append(Segment(id=i, start=st, end=en, ja="あいう", en="Hello there.", speaker="S0",
                                  prosody={"f0_range_st": f0, "db_delta": db, "vocal_snr_db": 20.0,
                                           "emo_prior": PRIOR}))
    w = VecWorker(sec_per_char=0.11)
    counts = dub.run(j, w)
    calm, loud = j.segments
    # line 0 is 1.4 s < 1.5 s -> vector route; line 1 is long enough -> audio route
    assert calm.tts_params["route"] == "vector" and loud.tts_params["route"] == "audio"
    assert all(c["emo_alpha"] == 0.6 for c in w.calls)
    assert any(c["emo_vector"] == PRIOR for c in w.calls)
    # only the most expressive line (1 of 2) gets 3 candidates
    assert "candidates" not in calm.tts_params
    assert len(loud.tts_params["candidates"]) == 3 and counts["candidates"] == 3
    assert Path(loud.fitted_path).name == "0001.wav"
    out = rerank.run(j)
    assert out["lines"] == 1
    assert loud.tts_params["rerank"]["winner"] in (0, 1, 2)
    assert Path(loud.fitted_path).is_file()
