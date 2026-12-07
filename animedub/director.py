"""Episode-level "director" pass: one Claude call over the whole transcript.

Line-by-line translation sees at most the last 15 lines, so it cannot know
that a character turned from calm to menacing ten minutes ago, that a name
keeps being misheard by ASR, or that a quiet line is a threat. This stage
reads the full episode (plus what earlier episodes established, if a series
state file is given) and returns:

  * asr_fixes        {line_id: corrected_ja} for recurring mishearings (names,
                     homophones); applied to `ja`, with the raw ASR kept in `ja_raw`;
  * speaker_profiles per speaker: identity, baseline manner, timestamped state
                     shifts and how they treat each other;
  * line_notes       sparse acting notes where the subtext is not audible;
  * addressees       sparse {line_id: speaker_id} for who a line is said to;
  * updated_series_state, written back for the next episode.

The prompt goes through stdin (translate._call_claude does that): a full
transcript can exceed Windows' 32,767-character command-line limit.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import translate
from .manifest import Job

PROMPT = """You are the voice director for an English dub of a Japanese anime episode. You get the whole episode transcript (from speech recognition, which makes mistakes), the measured way each line was delivered (when available), and notes carried over from earlier episodes.

Your job is to prepare the translator and the voice actors. Return ONLY one JSON object with exactly these keys:

"asr_fixes": {"<line id>": "<corrected Japanese>"} - only lines where the transcript is clearly a mishearing you can fix from context (character names spelled inconsistently, homophones that make no sense in context, e.g. 剣 where the scene is about a 試験). Fix only the wrong words, keep the rest of the line verbatim. Do not "improve" correct lines. Empty object if none.

"speaker_profiles": {"<speaker id>": {"name": "<character name or null>", "identity": "<who they are, one short phrase>", "baseline": "<their usual manner of speaking>", "shifts": [{"from_t": <seconds>, "state": "<emotional state from this point>"}], "relations": [{"to": "<speaker id>", "dynamic": "<how they treat that person>"}]}} - speaker ids are the clustering labels (S0, S1, ...); one label can occasionally mix two characters, say so in identity if you see it. "shifts" lists only real changes in state, in time order.

"line_notes": {"<line id>": "<acting note>"} - SPARSE. Only lines where the narrative subtext changes how the line should be performed beyond what the audio measurement already shows (sarcasm, hidden fear, a threat said softly, a lie). One short sentence each, phrased for a voice actor. Never contradict the measured delivery: if a line was said quietly, the note must keep it quiet (e.g. "cold menace, keep it quiet and clipped").

"addressees": {"<line id>": "<speaker id>"} - who the line is said to, only where it is clear.

"updated_series_state": {"characters": {"<name>": "<identity, relationships, current arc state>"}, "terms": {"<Japanese term>": "<English rendering used>"}, "running_threads": ["<short>", ...]} - compact (under 400 words), merging the previous series state with this episode, for continuity in the next episode.
"""


def _transcript(job: Job) -> list[dict]:
    rows = []
    for s in job.segments:
        if s.kind != "speech":
            continue
        r = {"id": s.id, "start": round(s.start, 2), "end": round(s.end, 2),
             "speaker": s.speaker or "?", "ja": s.ja_raw if s.ja_raw is not None else s.ja}
        p = s.prosody or {}
        for k in ("top_emotion", "intensity", "pace", "pitch_energy"):
            if p.get(k):
                r[k] = p[k]
        rows.append(r)
    return rows


def _parse(text: str) -> dict:
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "speaker_profiles" in obj:
            return obj
    raise ValueError(f"no director JSON in model output: {text[:500]}")


def build_prompt(job: Job, context: str = "", glossary: str = "", series_state: dict | None = None) -> str:
    prompt = PROMPT
    if context:
        prompt += f"\n\nSeries context:\n{context}"
    if glossary:
        prompt += f"\n\nGlossary:\n{glossary}"
    if series_state:
        prompt += "\n\nSeries state from earlier episodes:\n" + json.dumps(series_state, ensure_ascii=False)
    prompt += "\n\nTranscript (one object per line; times in seconds):\n" + \
        json.dumps(_transcript(job), ensure_ascii=False)
    return prompt


def apply_fixes(job: Job, fixes: dict) -> int:
    """Put corrected Japanese into `ja`, keeping the raw ASR in `ja_raw`.
    Lines that already have English are left alone (their translation was
    made from, or edited against, the old text)."""
    by_id = {s.id: s for s in job.segments}
    n = 0
    for k, ja in (fixes or {}).items():
        try:
            s = by_id[int(k)]
        except (KeyError, ValueError):
            continue
        if not isinstance(ja, str) or not ja.strip() or s.en.strip():
            continue
        if s.ja_raw is None:
            s.ja_raw = s.ja
        if ja.strip() != s.ja:
            s.ja = ja.strip()
            n += 1
    return n


def run(job: Job, context: str = "", glossary: str = "", model: str = translate.DEFAULT_MODEL,
        series_state: Path | None = None) -> dict:
    """Run once per job (the CLI skips it when job.director is set)."""
    state_path = Path(series_state) if series_state else job.wd / "series_state.json"
    prev = None
    if state_path.exists():
        prev = json.loads(state_path.read_text(encoding="utf-8"))
    out = _parse(translate._call_claude(build_prompt(job, context, glossary, prev), model))
    fixed = apply_fixes(job, out.get("asr_fixes") or {})
    job.director = {
        "model": model,
        "speaker_profiles": out.get("speaker_profiles") or {},
        "line_notes": {str(k): v for k, v in (out.get("line_notes") or {}).items()},
        "addressees": {str(k): v for k, v in (out.get("addressees") or {}).items()},
        "asr_fixes": {str(k): v for k, v in (out.get("asr_fixes") or {}).items()},
        "series_state_path": str(state_path),
    }
    if out.get("updated_series_state"):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(out["updated_series_state"], ensure_ascii=False, indent=2),
                              encoding="utf-8")
    job.save()
    return {"asr_fixes": fixed, "line_notes": len(job.director["line_notes"]),
            "speakers": len(job.director["speaker_profiles"])}


def line_context(job: Job, s) -> dict:
    """What the translator should know about this line from the director:
    the speaker's state at this moment, how they treat the person they are
    talking to, and the acting note. Empty when the director has not run."""
    d = job.director or {}
    if not d:
        return {}
    out: dict = {}
    prof = (d.get("speaker_profiles") or {}).get(s.speaker or "", {})
    state = prof.get("baseline")
    for sh in sorted(prof.get("shifts") or [], key=lambda x: x.get("from_t", 0)):
        if float(sh.get("from_t", 0)) <= s.start + 1e-6:
            state = sh.get("state") or state
    if state:
        out["speaker_state"] = state
    to = (d.get("addressees") or {}).get(str(s.id))
    if to:
        dyn = next((r.get("dynamic") for r in prof.get("relations") or [] if r.get("to") == to), None)
        out["addressee"] = to + (f" ({dyn})" if dyn else "")
    note = (d.get("line_notes") or {}).get(str(s.id))
    if note:
        out["line_note"] = note
    return out
