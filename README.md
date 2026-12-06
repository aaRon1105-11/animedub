# AnimeDub

A local, performance-preserving Japanese-to-English anime dubbing pipeline.

AnimeDub is built to keep what makes anime voice acting work: each character's voice timbre, emotional delivery, loudness and dynamic shape, the original actors' non-verbal performances (gasps, screams, laughs, breaths), and the original music and sound effects—while fitting translated English dialogue into the original timing without "chipmunk" speed-ups.

> **Project status: Early work in progress.**
> Core signal-processing, timing, loudness-matching, VAD segmentation/classification, manifest, and Claude CLI translation modules are implemented and covered by unit tests (`animedub/manifest.py`, `audio.py`, `segment.py`, `translate.py`, `fit.py`, `levels.py`, `mix.py`). Model wrappers (vocal separation, Japanese ASR, speaker clustering, IndexTTS-2.5 synthesis) and the end-to-end CLI runner are still under development. End-to-end dubbing quality has not been tested yet.

---

## Why This Exists

Existing commercial and open-source AI dubbing tools routinely break on anime:

- **Flat emotional peaks**: expressive shouting or crying collapses into monotone narration.
- **Dropped non-verbals**: gasps, grunts, breaths, and laughs are either cut out or awkwardly re-synthesized.
- **Crosstalk bleed**: overlapping Japanese speech remains audible underneath the dubbed track.
- **Speed-up artefacts**: literal translations run too long and get time-compressed past natural speech rates.
- **Bad mixing**: dubbed lines sit too quietly or too loudly against the score, or background SFX get stripped.
- **Voice identity jumps**: speaker turns mis-cluster and swap character voices mid-scene.

See [docs/RESEARCH.md](docs/RESEARCH.md) for the full research notes behind these findings.

---

## Pipeline Stages

| Stage | Step | Backend / Module | Behaviour & Output | Status |
|---:|---|---|---|---|
| 1 | Extract clip | `ffmpeg` | Trim clip from source video (`clip.wav`) without modifying the source file | Planned |
| 2 | Separate stems | `BS-RoFormer` via `python-audio-separator` | Split vocals (`vocals.wav`) from music & SFX (`instrumental.wav`) | Planned |
| 3 | Line segmentation | Silero VAD (`animedub/segment.py`) | Detect speech regions on the vocal stem (`merge()`), avoiding unreliable Whisper timestamps | Implemented |
| 4 | Japanese ASR | `litagin/anime-whisper` | Transcribe each segmented vocal region individually (`ja`) | Planned |
| 5 | Speech vs. non-verbal | `animedub/segment.py` (`classify`) | Tag gasps, laughs, screams, and short interjections as `nonverbal` so original Japanese audio is kept | Implemented |
| 6 | Speaker clustering | SpeechBrain ECAPA embeddings + clustering | Group lines by speaker and select per-character voice reference clips | Planned |
| 7 | Dub-script translation | Claude CLI (`animedub/translate.py`) | Translate with per-line syllable budgets (`5.0` syllables/sec), glossary, and context, plus `shorten()` retry | Implemented |
| 8 | Voice synthesis | IndexTTS-2.5 (`engines/index-tts`) | Synthesize each line using the character voice reference, original Japanese line as emotion reference, and duration control | Planned |
| 9 | Fit to slot | `animedub/fit.py` | Trim silence, borrow up to `0.6 s` of trailing silence (never into the next line), cap stretch at `0.93×–1.15×`, or flag for `shorten()` | Implemented |
| 10 | Level & shape matching | `animedub/levels.py` | Match voiced active level (within `±18 dB`) and 4-part coarse dynamic contour (within `±6 dB`) to the Japanese line | Implemented |
| 11 | Mix | `animedub/mix.py` (`render`) | Mute original vocals only under dubbed speech (`50 ms` pre / `120 ms` post padding, `20 ms` fades), match integrated loudness via `pyloudnorm`, limit at `-1 dBFS` | Implemented |
| 12 | Mux video | `ffmpeg` (`animedub/mix.py:mux`) | Write MP4 (`h264_nvenc`) with English dub as default track 1 and original Japanese as track 2 | Implemented |

---

## Design Principles

1. **Keep original non-verbals**: Gasps, screams, laughs, and breaths are language-neutral and almost impossible for TTS to match convincingly. They stay in the original actor's voice.
2. **Never chipmunk**: Speed changes are strictly capped at `0.93×–1.15×`. If a line still overflows its slot (after borrowing up to `0.6 s` of trailing silence), it is flagged as `too_long` and sent back through `translate.shorten()` rather than squashed.
3. **Manifest-driven and resumable**: Every stage reads and writes `job.json` (`animedub/manifest.py`), so individual stages can be re-run independently and a human can inspect or edit `ja`, `en`, `speaker`, or `kind` between stages.
4. **Leave songs in Japanese**: Openings, endings, and insert songs are kept in their original Japanese audio, following standard official anime dubbing practice.

---

## Requirements

- **OS**: Windows 10 / 11
- **GPU**: NVIDIA GPU (tested target: RTX 5060 Laptop 8 GB, Blackwell `sm_120`, which requires PyTorch built for **CUDA 12.8**)
- **Tools on `PATH`**:
  - `ffmpeg` (with `h264_nvenc` support for video muxing)
  - `uv`
  - Python **3.11** (supported: `>=3.11,<3.13`)
  - **Claude Code CLI** (`claude`), authenticated and logged in (used as the runtime translation backend by `animedub/translate.py`)

> **8 GB VRAM note**: Desktop applications such as Premiere Pro, animated wallpaper utilities, and hardware-accelerated browsers can occupy ~5 GB of VRAM before a job even starts. Close VRAM-heavy desktop apps before running vocal separation or TTS synthesis.

IndexTTS-2.5 runs in its own isolated Python environment under `engines/index-tts` so its dependencies do not conflict with the main `animedub` environment.

---

## Installation (Provisional)

> **Note**: The commands below are provisional while the Windows + CUDA 12.8 environment and `engines/index-tts` setup are still being verified.

1. **Create the main virtual environment with `uv`**:
   ```powershell
   uv venv --python 3.11 .venv
   ```

2. **Install PyTorch for CUDA 12.8** (required for Blackwell `sm_120` GPUs):
   ```powershell
   uv pip install --python .venv\Scripts\python torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128
   ```

3. **Install `animedub` and its Python dependencies**:
   ```powershell
   uv pip install --python .venv\Scripts\python -e ".[dev]"
   ```
   Or install the dependency list directly:
   `audio-separator[gpu]`, `transformers`, `accelerate`, `silero-vad`, `speechbrain`, `scikit-learn`, `pyloudnorm`, `soundfile`, `librosa`, `pedalboard`, `numpy`, `scipy`, `pytest`.

4. **Set up IndexTTS-2.5 in `engines/index-tts`**:
   Clone the upstream `index-tts` repository into `engines/index-tts` and follow its README to create its isolated environment and download its model weights.

---

## Usage

### Running the pipeline *(coming soon)*

The end-to-end CLI runner is not implemented yet. Planned invocation:

```powershell
python -m animedub run <video> --start 00:03:00 --dur 120 --out work/<name>
```

### Running unit tests

Engine-free core tests (timing, levels, masking, classification, region merging, syllable counting) can be run today:

```powershell
.venv\Scripts\python -m pytest tests
```

---

## Known Limitations

- **Overlapping speech**: Simultaneous dialogue (crosstalk) is not cleanly separated or diarized.
- **Stylised voice effects**: Radio filters, monster modulation, telepathy, and heavy room reverb are not re-applied to synthesized lines yet.
- **Screams with words**: Lines that combine intelligible dialogue with intense screaming sit awkwardly between `speech` and `nonverbal`.
- **Language support**: Hindi and Malayalam are not supported by IndexTTS-2.5.
- **Manual review required**: Expect roughly 15–30 minutes of per-line review and editing in `job.json` per episode for clean results.
- **Untested end-to-end**: Full pipeline audio/video output quality has not been evaluated end-to-end yet.

---

## Legal & Ethics

AnimeDub is intended strictly for **personal use with media you own**.

Cloning a voice actor's voice and publishing or distributing the resulting audio can infringe publicity and personality rights:

- **Japan**: On 2026-09-30, the Tokyo District Court recognised voice publicity rights in *Tsuda v. TikTok*. In October 2026, the Japan Actors Union published generative-AI voice guidelines requiring explicit, per-language written consent.
- **India**: In *Arijit Singh v. Codible* (Bombay High Court, 2024), the court protected a performer's personality and voice rights against unauthorized AI voice cloning.

**Do not publish or distribute dubs generated with cloned voices.**

---

## Models & Dependencies Licences

| Component | Role | Licence / Terms |
|---|---|---|
| `python-audio-separator` | Stem separation wrapper | MIT (code); downloaded model weights have their own licences |
| `BS-RoFormer` weights | Vocals / instrumental separation | Check upstream model/checkpoint licence |
| `litagin/anime-whisper` | Japanese anime ASR | Check Hugging Face model card for licence terms |
| `Silero VAD` | Voice activity detection | MIT |
| `SpeechBrain` ECAPA | Speaker embeddings | Apache-2.0 |
| `IndexTTS-2.5` | Emotion- & duration-controlled TTS | bilibili Model Use License (free commercial use below 100M MAU / RMB 1B revenue; prohibits training competing models) |
| `pyloudnorm` | Integrated loudness measurement | MIT |
| `pedalboard` | Time-stretching & peak limiter | **GPL-3.0** (important if you redistribute bundled binaries or derivative works) |
| `Claude CLI` | Dub-script translation backend | Subject to Anthropic terms of service |

---

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the `job.json` manifest schema, module-by-module function reference, constants, and stage data flow.

---

## Acknowledgements & Prior Art

- [pyVideoTrans](https://github.com/jianchang512/pyVideoTrans)
- [VideoLingo](https://github.com/Huanshere/VideoLingo)
- [SoniTranslate](https://github.com/R3gm/SoniTranslate)
- [swax/dub-anything](https://github.com/swax/dub-anything) (inspiration for preserving original audio between dubbed lines)
- OpenDub & HoloDub
- The IndexTTS team
- `litagin` (`anime-whisper`)
