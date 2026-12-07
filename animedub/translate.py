"""Japanese -> English dub script, written to fit each line's time slot.

Uses the Claude CLI in headless mode (`claude -p`), so no API key handling
is needed here. Each line gets a syllable budget from its slot length; the
model writes natural spoken English that fits it. Lines that still come out
too long after synthesis are sent back through `shorten()`.
"""
from __future__ import annotations

import json
import re
import subprocess

from .manifest import Job, Segment

SYLLABLES_PER_SEC = 3.9     # IndexTTS-2.5 EN pace at duration_factor 1.0 (measured median 3.87 syl/s, IQR 3.5-4.3, Dark Summoner 10); 5.0 ran lines ~16% long
BATCH = 60
DEFAULT_MODEL = "sonnet"

STYLE = """You are an experienced anime dub scriptwriter adapting Japanese dialogue into natural, performable English for voice acting (like a professional English dub, not a literal subtitle).
Rules:
- Each line has a time slot and a syllable budget. Write English that a voice actor can say naturally in that time: stay within the budget (+/-15%). Short slots need short, punchy lines.
- Keep meaning, intent, emotion and each character's personality/register (polite, rough, childish, arrogant...). Do not add new information or explain jokes.
- Names: keep Japanese names. Honorifics: drop -san/-kun/-chan unless they matter to the relationship; keep "senpai" and "-sama" when used for status or comedy.
- Interjections and reactions stay short ("Huh?", "Whoa!", "No way!").
- If a line is cut off or trails off in Japanese, cut it off in English too ("Wait, I—").
- Use the previous lines for context; lines from the same speaker should sound like the same person.
Return ONLY a JSON array of objects {"id": <int>, "en": "<line>"}, one per input line, same ids, no commentary."""


def count_syllables(text: str) -> int:
    total = 0
    for word in re.findall(r"[A-Za-z']+", text.lower()):
        word = word.strip("'")
        if not word:
            continue
        groups = re.findall(r"[aeiouy]+", word)
        n = len(groups)
        if word.endswith("e") and n > 1 and not word.endswith(("le", "ee", "ye")):
            n -= 1
        total += max(1, n)
    # digits are read out loud
    total += sum(len(d) for d in re.findall(r"\d+", text))
    return total


def budget_for(slot_seconds: float) -> int:
    return max(1, round(slot_seconds * SYLLABLES_PER_SEC))


def _call_claude(prompt: str, model: str) -> str:
    # No tools and no MCP servers: this call only writes text, it cannot act.
    res = subprocess.run(["claude", "-p", "--output-format", "json", "--model", model,
                          "--tools", "", "--strict-mcp-config"],
                         input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"claude CLI failed ({res.returncode}): {res.stderr[-2000:]}")
    envelope = json.loads(res.stdout)
    if envelope.get("is_error"):
        raise RuntimeError(f"claude CLI error: {envelope.get('result')}")
    return envelope["result"]


def _parse_lines(text: str) -> dict[int, str]:
    """Decode the first JSON array in the model output (ignores any prose or
    code fences around it)."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "[":
            continue
        try:
            arr, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(arr, list) and arr and all(isinstance(o, dict) and "id" in o for o in arr):
            # Coerce JSON null to "" so TTS never receives literal "None".
            return {int(o["id"]): "" if o.get("en") is None else str(o.get("en")).strip() for o in arr}
    raise ValueError(f"no JSON array in model output: {text[:500]}")


def _line_payload(s: Segment, slot: float, speaker_names: dict[str, str]) -> dict:
    return {"id": s.id, "speaker": speaker_names.get(s.speaker or "", s.speaker or "?"),
            "ja": s.ja, "seconds": round(slot, 2), "syllable_budget": budget_for(slot)}


def translate(job: Job, slots: dict[int, float], context: str = "", glossary: str = "",
              model: str = DEFAULT_MODEL) -> None:
    """Fill `en` and `syllable_budget` for speech segments with empty `en`."""
    names = {k: v.get("name", k) for k, v in job.speakers.items()}
    speech = job.speech_segments()
    # Only translate lines without existing English so manual/prior translations stay intact.
    todo = [s for s in speech if not s.en.strip()]
    if not todo:
        return
    pos = {s.id: idx for idx, s in enumerate(speech)}
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        batch_ids = {s.id for s in batch}
        cutoff = pos[batch[-1].id]
        done = [
            {"speaker": names.get(s.speaker or "", s.speaker or "?"), "ja": s.ja, "en": s.en}
            for s in speech[:cutoff]
            if s.id not in batch_ids and s.en.strip()
        ]
        payload = [_line_payload(s, slots[s.id], names) for s in batch]
        prompt = STYLE
        if context:
            prompt += f"\n\nSeries/scene context:\n{context}"
        if glossary:
            prompt += f"\n\nGlossary (use these spellings):\n{glossary}"
        if done:
            prompt += "\n\nPrevious lines (already translated, for continuity):\n" + \
                json.dumps(done[-15:], ensure_ascii=False)
        prompt += "\n\nLines to adapt:\n" + json.dumps(payload, ensure_ascii=False, indent=1)
        out = _parse_lines(_call_claude(prompt, model))
        for s, p in zip(batch, payload):
            if s.en.strip():
                continue
            s.syllable_budget = p["syllable_budget"]
            if s.id in out and out[s.id]:
                s.en = out[s.id]
                s.status = "translated"
            else:
                s.notes.append("translation missing")
    job.save()


def shorten(job: Job, seg_ids: list[int], ratio_needed: dict[int, float], context: str = "",
            glossary: str = "", model: str = DEFAULT_MODEL) -> set[int]:
    """Rewrite lines that came out too long. `ratio_needed[id]` is how many
    times too long the synthesized line was (e.g. 1.4). Returns the ids changed."""
    names = {k: v.get("name", k) for k, v in job.speakers.items()}
    wanted = set(seg_ids)
    segs = [s for s in job.speech_segments() if s.id in wanted and s.en]
    changed: set[int] = set()
    for i in range(0, len(segs), BATCH):
        batch = segs[i:i + BATCH]
        payload = []
        for s in batch:
            cur = count_syllables(s.en)
            ratio = max(1.05, ratio_needed.get(s.id, 1.3))
            payload.append({"id": s.id, "speaker": names.get(s.speaker or "", s.speaker or "?"),
                            "ja": s.ja, "current_en": s.en, "current_syllables": cur,
                            "syllable_budget": max(1, int(cur / ratio * 0.95))})
        prompt = STYLE
        if context:
            prompt += f"\n\nSeries/scene context:\n{context}"
        if glossary:
            prompt += f"\n\nGlossary (use these spellings):\n{glossary}"
        prompt += ("\n\nThese dubbed lines are too long for their time slots. Rewrite each one to fit "
                   "its new syllable_budget, keeping the meaning, emotion and the speaker's voice. "
                   "Return the same JSON format.\n" + json.dumps(payload, ensure_ascii=False, indent=1))
        out = _parse_lines(_call_claude(prompt, model))
        for s, p in zip(batch, payload):
            new_en = out.get(s.id, "").strip()
            if new_en and new_en != s.en:
                s.en = new_en
                s.syllable_budget = p["syllable_budget"]
                s.status = "translated"            # must be re-synthesized
                s.tts_path = s.fitted_path = None
                s.stretch = None
                s.notes.append("shortened")
                changed.add(s.id)
    job.save()
    return changed
