# AnimeDub Architecture

This document describes the implemented core modules in `animedub/`, the `job.json` manifest schema, and how data and files flow between pipeline stages.

> **Scope note**: Modules marked **Implemented** below reflect the exact code currently in `animedub/`. Stages marked **Planned** (`extract`, `separate`, `asr`, `diarize`, `synthesize`, and the CLI orchestrator) are part of the pipeline design and interact with the manifest contract described here, but their Python wrappers are not written yet.

---

## 1. Repository Layout

```text
AnimeDub/
├── animedub/
│   ├── __init__.py
│   ├── manifest.py    # Job & Segment dataclasses, atomic job.json persistence
│   ├── audio.py       # 2D float32 audio I/O, resampling, RMS/active level, gain
│   ├── segment.py     # Silero VAD regions, merging, speech vs. nonverbal classifier
│   ├── translate.py   # Claude CLI dub-script adaptation & shorten() retry
│   ├── fit.py         # Silence trimming, slot borrowing, bounded time-stretch
│   ├── levels.py      # Per-line active level & 4-part dynamic-shape matching
│   └── mix.py         # Selective vocal-stem muting, loudness match, limiter, mux
├── tests/
│   └── test_core.py   # Engine-free unit tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── RESEARCH.md
│   └── env-main.txt   # Frozen main-env package snapshot
├── engines/           # Isolated external engine checkouts (e.g. index-tts)
├── work/              # Per-job working directories (gitignored)
└── pyproject.toml
```

All internal audio arrays follow `animedub/audio.py`'s convention: `numpy.ndarray` with `dtype="float32"` and shape `(frames, channels)`.

---

## 2. The `job.json` Manifest Schema (`animedub/manifest.py`)

`MANIFEST_NAME = "job.json"`

Every stage reads `job.json` from `workdir`, writes its audio artefacts into `workdir`, updates `Job` / `Segment` fields, and persists the manifest atomically via `Job.save()` (writes `job.json.tmp`, then replaces `job.json`).

### `Job` fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `source` | `str` | *(required)* | Path to original source video (read-only; never modified). |
| `clip_start` | `float` | *(required)* | Clip start offset in `source` (seconds). |
| `clip_dur` | `float \| None` | *(required)* | Clip duration in seconds (`None` = to end of `source`). |
| `workdir` | `str` | *(required)* | Job working directory containing `job.json` and stage outputs. |
| `sr` | `int` | `48000` | Working sample rate for mixing and level matching. |
| `target_lang` | `str` | `"en"` | Target dubbing language code. |
| `paths` | `dict[str, str]` | `{}` | Named stage artefacts (see Stage Data Flow below). |
| `speakers` | `dict[str, dict]` | `{}` | Speaker map: `speaker_id -> {"name": ..., "ref": ...}`. |
| `segments` | `list[Segment]` | `[]` | Ordered list of VAD-derived dialogue/non-verbal segments. |

`Job` helper properties & methods:
- `wd -> Path`: `Path(self.workdir)`
- `path(key: str) -> Path`: `Path(self.paths[key])`
- `save() -> None`: atomic write to `<workdir>/job.json`
- `load(workdir: str | Path) -> Job`: classmethod loading `<workdir>/job.json`
- `speech_segments() -> list[Segment]`: returns `[s for s in self.segments if s.kind == "speech"]`

### `Segment` fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `id` | `int` | *(required)* | Zero-based segment index. |
| `start` | `float` | *(required)* | Segment start time in the clip's timeline (seconds). |
| `end` | `float` | *(required)* | Segment end time in the clip's timeline (seconds). |
| `kind` | `str` | `"speech"` | `"speech"` \| `"nonverbal"` \| `"skip"`. Only `"speech"` is dubbed. |
| `speaker` | `str \| None` | `None` | Speaker cluster ID (key into `Job.speakers`). |
| `ja` | `str` | `""` | Japanese ASR transcript for this line. |
| `en` | `str` | `""` | Adapted English dub line. |
| `syllable_budget` | `int \| None` | `None` | Target English syllable count from `translate.budget_for()`. |
| `tts_path` | `str \| None` | `None` | Path to raw synthesized TTS WAV. |
| `fitted_path` | `str \| None` | `None` | Path to trimmed, time-fitted, level-matched WAV. |
| `stretch` | `float \| None` | `None` | Time-stretch factor applied (`> 1.0` means sped up). |
| `status` | `str` | `"new"` | `"new"` \| `"translated"` \| `"synthesized"` \| `"fitted"` \| `"needs_review"`. |
| `notes` | `list[str]` | `[]` | Diagnostic tags (e.g. `"translation missing"`, `"shortened"`). |

`Segment` property:
- `dur -> float`: `self.end - self.start`

---

## 3. Data Flow & Files Written Per Stage

```text
source video
  │
  ├─[1. extract (planned)]──────────▶ paths["clip"]         (clip.wav)
  │
  ├─[2. separate (planned)]─────────▶ paths["vocals"]       (vocals.wav)
  │                                   paths["instrumental"] (instrumental.wav)
  │
  ├─[3. segment.py]─────────────────▶ raw (start, end) regions on vocals.wav
  │
  ├─[4. asr (planned)]──────────────▶ Segment.ja populated per region
  │
  ├─[5. segment.build_segments]─────▶ Segment.kind ("speech" | "nonverbal") -> job.json
  │
  ├─[6. diarize (planned)]──────────▶ Segment.speaker + Job.speakers[id]["ref"] -> job.json
  │
  ├─[7. translate.py]───────────────▶ Segment.en, Segment.syllable_budget, status="translated" -> job.json
  │
  ├─[8. synthesize (planned)]───────▶ Segment.tts_path (per-line raw WAV) -> job.json
  │
  ├─[9. fit.py + 10. levels.py]─────▶ Segment.fitted_path, Segment.stretch -> job.json
  │      └─ if verdict == "too_long" ─▶ translate.shorten() + re-synthesize
  │
  ├─[11. mix.render]────────────────▶ paths["dub_mix"]      (dub_mix.wav)
  │
  └─[12. mix.mux]───────────────────▶ paths["dubbed_video"] (dubbed.mp4)
```

Keys read or written in `Job.paths`:
- `"clip"`: extracted original clip audio WAV (read by `mix._match_program_loudness` and `mix.mux`).
- `"vocals"`: separated vocal stem WAV (read by `segment.vad_regions` and `mix.render`).
- `"instrumental"`: separated music + SFX stem WAV (read by `mix.render`).
- `"dub_mix"`: written by `mix.render(job)` as `<workdir>/dub_mix.wav` (`job.sr` Hz, stereo, 24-bit PCM).
- `"dubbed_video"`: written by `mix.mux(job)` as `<workdir>/dubbed.mp4` (unless `out_path` is overridden).

---

## 4. Module-by-Module Reference

### `animedub/audio.py` (Implemented)
Low-level 2D `float32` audio utilities built on `soundfile`, `numpy`, and `scipy.signal.resample_poly`.

- `read(path, sr=None, channels=None) -> tuple[np.ndarray, int]`: reads audio as 2D `float32`, optionally resamples and adjusts channel count.
- `write(path, x, sr) -> None`: creates parent directories and writes 24-bit PCM (`subtype="PCM_24"`).
- `resample(x, sr_in, sr_out) -> np.ndarray`: polyphase resampling using `gcd(sr_in, sr_out)`.
- `set_channels(x, n) -> np.ndarray`: converts to `n` channels by averaging to mono and repeating if `n > 1`.
- `mono(x) -> np.ndarray`: averages across channels if 2D.
- `slice_sec(x, sr, start, end) -> np.ndarray`: slices `[start, end)` seconds.
- `frame_rms_db(x, sr, win=0.025) -> np.ndarray`: computes per-frame RMS dBFS over non-overlapping `win`-second windows (returns `[-120.0]` if shorter than one window).
- `active_level_db(x, sr, gate_below_peak_db=30.0) -> float`: mean power (in dBFS) of frames within `30.0 dB` of the loudest frame, so pauses and breaths do not pull down the measured vocal loudness. Returns `-120.0` for near-silence (`max < -90 dBFS`).
- `gain_db(x, db) -> np.ndarray`: applies linear gain `10 ** (db / 20)`.

### `animedub/segment.py` (Implemented)
Vocal-stem segmentation and speech vs. non-verbal classification.

- **Constants**:
  - `MERGE_GAP = 0.35` (seconds; join VAD regions separated by less than this)
  - `MAX_LINE = 9.0` (seconds; maximum merged line duration)
  - `MIN_LINE = 0.25` (seconds; discard regions shorter than this)
  - `_NV_CHARS`: set of 43 kana characters used in Japanese interjections, small kana, and vowel-extension marks
  - `_PUNCT`: regex stripping whitespace and Japanese/ASCII punctuation
- **Functions**:
  - `vad_regions(vocals_path: str) -> list[tuple[float, float]]`: loads Silero VAD (`silero_vad.load_silero_vad()`), resamples vocals to `16000 Hz` mono, and calls `get_speech_timestamps(..., threshold=0.45, min_speech_duration_ms=120, min_silence_duration_ms=200, speech_pad_ms=40, return_seconds=True)`.
  - `merge(regions) -> list[tuple[float, float]]`: merges adjacent regions closer than `MERGE_GAP` while total span `<= MAX_LINE`, then drops spans `< MIN_LINE`.
  - `classify(ja: str) -> str`: strips `_PUNCT`; returns `"nonverbal"` if empty, if `len <= 4` and all characters are in `_NV_CHARS`, or if it matches repeated laughter/panting kana (`(?:[はハふフへヘひヒほホぁァ][ぁァっッーはハ]?){2,}`); otherwise returns `"speech"`.
  - `build_segments(regions, texts) -> list[Segment]`: zips `(start, end)` regions (rounded to 3 decimals) with ASR strings into `Segment` objects tagged by `classify()`.
  - `has_voice(x, sr, floor_db=-50.0) -> bool`: helper checking `audio.active_level_db(x, sr) > floor_db`.

### `animedub/translate.py` (Implemented)
Headless Claude CLI dub-script adaptation with per-line syllable budgets.

- **Constants**:
  - `SYLLABLES_PER_SEC = 5.0` (target English dubbing cadence)
  - `BATCH = 60` (lines per `translate()` request)
  - `DEFAULT_MODEL = "sonnet"`
  - `STYLE`: system/style prompt instructing natural performable anime dub dialogue within `±15%` of each line's syllable budget, preserving character register, keeping Japanese names, dropping `-san`/`-kun`/`-chan` (keeping `senpai`/`-sama` when relevant), and returning JSON `[{"id": <int>, "en": "<line>"}]`.
- **Functions**:
  - `count_syllables(text: str) -> int`: heuristic vowel-group syllable counter (`[aeiouy]+`, silent trailing `-e` adjustment excluding `le`/`ee`/`ye`, minimum 1 per word) plus 1 syllable per digit character.
  - `budget_for(slot_seconds: float) -> int`: `max(1, round(slot_seconds * SYLLABLES_PER_SEC))`.
  - `_call_claude(prompt: str, model: str) -> str`: invokes `claude -p --output-format json --model <model> --tools "" --strict-mcp-config` (600 s timeout) with tools disabled and returns `envelope["result"]`.
  - `_parse_lines(text: str) -> dict[int, str]`: extracts the JSON array via regex and maps `id -> en`.
  - `_line_payload(s: Segment, slot: float, speaker_names: dict[str, str]) -> dict`: formats `id`, `speaker`, `ja`, `seconds`, and `syllable_budget`.
  - `translate(job, slots, context="", glossary="", model=DEFAULT_MODEL) -> None`: translates `job.speech_segments()` in batches of `BATCH`, passing series context, glossary, and a 15-line sliding window (`done[-15:]`) of prior lines; sets `s.en`, `s.syllable_budget`, `s.status = "translated"` (or appends `"translation missing"` to `s.notes`) and calls `job.save()`.
  - `shorten(job, seg_ids, ratio_needed, model=DEFAULT_MODEL) -> None`: rewrites over-long lines with tighter budget `max(1, int(count_syllables(s.en) / ratio_needed.get(s.id, 1.3) * 0.95))`, updates `s.en` and `s.syllable_budget`, appends `"shortened"` to `s.notes`, and calls `job.save()`.

### `animedub/fit.py` (Implemented)
Time-slot fitting without pitch distortion or aggressive speed-ups.

- **Constants**:
  - `MAX_SPEEDUP = 1.15` (15% faster maximum)
  - `MAX_SLOWDOWN = 0.93` (7% slower maximum)
  - `BORROW_LIMIT = 0.6` (seconds a line may extend past `end`)
  - `GAP_BEFORE_NEXT = 0.10` (minimum silence preserved before `next_start` or `clip_end`)
- **Types & Functions**:
  - `FitResult(audio, stretch, verdict, natural_dur, final_dur)` where `verdict` is `"ok" | "too_long" | "too_short"`.
  - `trim_silence(x, sr, thresh_below_peak_db=45.0, pad=0.03) -> np.ndarray`: computes 10 ms frame RMS (`win=0.01`), trims leading/trailing silence below `peak - 45 dB`, keeping `30 ms` padding.
  - `slot_max(start, end, next_start, clip_end) -> float`: computes the maximum allowable duration `max(end - start, min(end + BORROW_LIMIT, hard) - start)` where `hard = (next_start or clip_end) - GAP_BEFORE_NEXT`.
  - `stretch(x, sr, factor) -> np.ndarray`: no-op if `abs(factor - 1.0) < 0.01`; otherwise lazy-imports `pedalboard` and calls `pedalboard.time_stretch(..., stretch_factor=float(factor), high_quality=True, preserve_formants=True)`.
  - `fit(x, sr, target, max_dur) -> FitResult`: trims silence, computes speed factor `need = d / max_dur` if `d > max_dur` (capping at `MAX_SPEEDUP` and marking `"too_long"` if exceeded), or gently slows down up to `MAX_SLOWDOWN` when `d < 0.7 * target` (targeting `0.85 * target`, marking `"too_short"` if `d / factor < 0.6 * target`), then returns `FitResult`.

### `animedub/levels.py` (Implemented)
Per-line voiced loudness and coarse dynamic-envelope matching.

- **Constants**:
  - `MAX_GAIN_DB = 18.0`
  - `SHAPE_PARTS = 4`
  - `SHAPE_MAX_DB = 6.0`
- **Functions**:
  - `_part_levels(x, sr, parts) -> np.ndarray`: splits `x` into `parts` equal slices and computes `active_level_db()` for each slice longer than `0.05 s` (shorter slices return `-120.0`).
  - `match(dub, ref, sr) -> tuple[np.ndarray, float]`:
    1. Computes `ref_db` and `dub_db` with `active_level_db()`; returns `(dub, 0.0)` unchanged if either is `< -80 dBFS`.
    2. Applies overall gain `g = clip(ref_db - dub_db, -MAX_GAIN_DB, MAX_GAIN_DB)`.
    3. Computes 4-part levels for `ref` and gain-adjusted `dub`. Where at least 2 parts exceed `-80 dBFS`, computes relative deviation from each line's mean (`ref_shape - dub_shape`), clamps to `±SHAPE_MAX_DB`, linearly interpolates across part centers (`np.interp`), and applies the smooth gain curve.

### `animedub/mix.py` (Implemented)
Selective vocal-stem replacement, loudness matching, limiting, and MP4 muxing.

- **Constants**:
  - `MUTE_PRE = 0.05` (seconds muted before `s.start`)
  - `MUTE_POST = 0.12` (seconds muted after `s.end` to catch Japanese word tails)
  - `FADE = 0.02` (seconds for linear crossfade smoothing via moving-average convolution)
- **Functions**:
  - `keep_mask(n, sr, spans) -> np.ndarray`: builds a `float32` gain vector of ones of length `n`, zeroes `[s - MUTE_PRE, e + MUTE_POST)` for each dubbed span, and smooths edges with a `FADE`-second boxcar convolution (`np.convolve(..., mode="same")`).
  - `render(job: Job) -> Path`: loads `instrumental` and `vocals` at `job.sr` stereo, truncates to `min(len(inst), len(voc))`, applies `keep_mask` across speech segments that have an existing `fitted_path` (so failed/un-dubbed lines retain original Japanese audio), adds each `fitted_path` at `int(s.start * sr)`, calls `_match_program_loudness()`, writes `<workdir>/dub_mix.wav`, updates `job.paths["dub_mix"]`, and saves `job.json`.
  - `_match_program_loudness(out, job, sr) -> np.ndarray`: measures integrated LUFS of `job.path("clip")` and `out` via `pyloudnorm.Meter(sr)`, applies overall gain clamped to `[-12, 12] dB`, and runs `pedalboard.Limiter(threshold_db=-1.0, release_ms=100)`.
  - `mux(job: Job, out_path: Path | None = None) -> Path`: runs `ffmpeg` trimming `job.source` with `-ss <clip_start>` and optional `-t <clip_dur>`, mapping `0:v:0`, `1:a` (`dub_mix`, `eng`, default disposition), and `2:a` (`clip`, `jpn`), encoding video with `h264_nvenc -preset p5 -cq 21` and audio with `aac -b:a 192k` (`-shortest`), writing `<workdir>/dubbed.mp4` by default and storing `job.paths["dubbed_video"]`.
