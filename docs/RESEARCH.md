# AnimeDub Research Notes (December 2026)

This document summarises the prior-art survey, failure analysis, and hardware/language feasibility findings that shaped AnimeDub's architecture.

> **Verification note**: External benchmark figures, commercial pricing, and third-party repository details below are compiled from pre-implementation literature and tool surveys as of December 2026. Anything not independently benchmarked inside this repository (including end-to-end runtime and external score comparisons) should be treated as unverified in our own setup until tested locally.

---

## 1. Industry Catalyst: Prime Video "AI Beta" Dub Backlash (Nov–Dec 2025)

In November–December 2025, Amazon Prime Video briefly streamed "AI beta" English dubs for *Banana Fish*, *No Game No Life Zero*, and *Pet*, before pulling them following widespread viewer backlash:

- **Flat delivery in emotional peaks**: Dramatic, tearful, and shouted scenes sounded wooden and deadpan.
- **Japanese audio audible underneath**: During overlapping dialogue, the original Japanese voices leaked through beneath the English lines.
- **Poor mix levels**: The dubbed dialogue was mixed too quietly relative to the score and effects.
- **Licensing/approval controversy**: Kadokawa stated it had never approved the AI dubs.

Sources:
- Anime News Network (2025-12-03): https://www.animenewsnetwork.com/news/2025-12-03/amazon-streamed-ai-english-dubs-on-banana-fish-no-game-no-life-zero-pet-anime/.231513
- Kotaku: https://kotaku.com/amazon-ai-generated-english-dub-banana-fish-reaction-2000649707
- Gizmodo: https://gizmodo.com/amazon-anime-ai-dub-banana-fish-no-game-no-life-2000693962

---

## 2. Commercial Dubbing Tools

Surveyed tools: **ElevenLabs Dubbing v2** (~$2.20/min, pricing unverified for current tiers), **CAMB.AI**, **Rask**, **HeyGen**, and **Deepdub**.

While all of these preserve background music to some degree, documented anime-specific failure modes include:

- **Dropped gasps, grunts, and breaths** that carry emotional pacing between words.
- **Accent drift** when cloning from Japanese voice references into English.
- **Voice swaps between characters** when speaker tracking/diarization loses track in rapid cuts.
- **SFX stripping** (notably reported on HeyGen), wiping out sound effects alongside dialogue.
- **Fragility to stem separation**: Downstream cloning and mixing degrade sharply whenever vocal/instrumental separation leaves residue.

---

## 3. Open-Source Landscape

| Project | Notes & Limitations |
|---|---|
| **pyVideoTrans** | GPL-3.0, ~20k GitHub stars; supports per-speaker cloning, but lacks fine-grained emotion control. |
| **VideoLingo** | Strong subtitle/translation workflow, but no per-speaker voice assignment. |
| **SoniTranslate** | Suffers from audible speed-up artefacts when fitting longer translations into short slots. |
| **Linly-Dubbing** | Appears stale since ~2025-03 (status unverified beyond last observed activity). |
| **swax/dub-anything** | Newer approach that preserves original audio between dubbed lines rather than discarding the vocal stem. |
| **OpenDub** | Newer pipeline combining IndexTTS-2.5 + BS-RoFormer (early v0.1). |
| **HoloDub** | Newer pipeline exploring IndexTTS-2 duration control. |

AnimeDub adopts the core "keep the original vocal stem everywhere except under translated speech" insight (as in `dub-anything`), pairs it with `BS-RoFormer` + `IndexTTS-2.5` + `litagin/anime-whisper`, and adds strict speed caps, syllable-budgeted dub adaptation, and per-line loudness/dynamic-shape matching.

---

## 4. Top 10 Observed Failure Modes in AI Anime Dubbing

1. **Flat acting at emotional peaks** — TTS averages out expressive Japanese prosody into neutral reading.
2. **Dropped breaths and gasps** — Removing non-verbal vocalisations breaks physical exertion, shock, and comedic timing.
3. **Crosstalk leaving Japanese audible** — Unmuted or poorly separated overlapping speakers bleed under the English dub.
4. **Speed-ups and timing drift** — Literal translations exceed the Japanese duration and get time-compressed into unnatural "chipmunk" speech.
5. **Bad mixing and loudness** — Synthesized lines are either buried under music or jump out way louder than the surrounding scene.
6. **Music-bed errors** — Vocal separators accidentally duck or carve out instruments/percussion, or fail to preserve OP/ED songs intact.
7. **Voice identity jumps** — Diarization errors assign a character's line to the wrong voice reference.
8. **Japanese accent leaking into English** — Cross-lingual voice cloning transfers Japanese phoneme timing/accent onto English words.
9. **Junk text read aloud** — ASR hallucinations, punctuation markers, or non-speech tags get passed straight to TTS and spoken verbatim.
10. **Pipeline degradation vs. demos** — Models that sound great on curated 5-second clips sound noticeably worse when fed noisy separated stems, short interjections, and imperfect VAD cuts inside an automated pipeline.

---

## 5. Hardest Unsolved Problems

- **Non-verbal vocalisations**: On the STEB benchmark (2026; exact test protocol unverified here), even top systems scored around **2.31 / 5** on preserving non-verbal vocalisations. AnimeDub's pragmatic workaround is not to synthesize them at all—keep the original actor's non-verbal audio.
- **SOV -> SVO word order vs. mid-sentence pauses**: Japanese (Subject-Object-Verb) and English (Subject-Verb-Object) place verbs and pauses differently, which clashes with on-screen lip flaps and reaction cuts during long multi-clause sentences.
- **Separation residue under screams + SFX**: Loud screams overlapping heavy battle SFX or distortion frequently leave bleed in both stems.
- **Cross-lingual pitch-contour transfer**: Direct F0/pitch-contour copying from Japanese to English tends to sound robotic because stress and intonation contours work differently across the two languages.
- **Overlapping speech diarization**: Diarization error rates remain high (~26% DER reported at >=30% speech overlap; exact dataset benchmark unverified here).
- **Non-linear voice FX**: Radio filters, monster/demonic pitch modulation, telepathy echo, and heavy spatial reverb on the original Japanese vocal are lost when replacing the line with clean TTS.
- **Automatic quality metrics penalising real acting**: Standard MOS predictors such as UTMOS and NISQA penalise genuine screaming, raspy shouting, and dramatic strain as "audio distortion", making them unreliable automatic gates for anime acting.

---

## 6. Target Language Feasibility

| Language | Feasibility | Notes |
|---|---|---|
| **English** | **Best** | Supported by IndexTTS-2.5 with emotion reference and duration control, plus strong syllable-budgeted dub-script adaptation. |
| **Hindi** | **Partial** | No open model currently combines IndexTTS-level emotion control with Hindi. XTTS-v2 and Chatterbox can clone Japanese->Hindi, while commercial systems (ElevenLabs v4, CAMB.AI, Sarvam) support Hindi (details/versions unverified locally). |
| **Malayalam** | **Not feasible (open models)** | No open TTS/cloning stack reliably supports expressive Malayalam dubbing today. |

**Translation rule**: When targeting Hindi or Malayalam, translate directly `ja -> hi` or `ja -> ml`, never pivoting through English (`ja -> en -> hi/ml`), to avoid compounding meaning drift and English phrasing artefacts.

---

## 7. Compute Budget on an 8 GB Laptop GPU

Target hardware profile: **Windows 10/11 laptop with an 8 GB NVIDIA GPU** (e.g. RTX 5060 Laptop, Blackwell `sm_120`, CUDA 12.8).

- **Run heavy GPU stages sequentially**: Unload separation, ASR, speaker embedding, and TTS models between stages so each model gets the full 8 GB VRAM budget without OOM swaps. (Desktop apps like Premiere Pro or animated wallpapers can consume ~5 GB of VRAM and must be closed first.)
- **Offload translation to API / Claude CLI**: Keeps LLM weights completely out of local VRAM.
- **Expected throughput** *(estimate, unverified end-to-end)*: ~25–45 minutes per 24-minute episode for an automated first pass, plus ~15–30 minutes of manual `job.json` review and line editing.
