# AnimeDub: presentation text (draft for review)

Each slide has the **on-screen text** (keep it short) and **what to say** (speaker notes, in plain words).
Things in [square brackets] are for you to fill in or check.

---

## Slide 1: Title

**On screen**
- AnimeDub
- Turning Japanese anime into English, while keeping the actor's performance
- [Your name], [Class / Year 2], [College], [Date]

**What to say**
"My project takes a Japanese anime episode and produces an English dub of it automatically, on my own computer. The hard part is not translation. The hard part is making it sound like the same character, with the same emotion, at the same moment on screen."

---

## Slide 2: The problem

**On screen**
- Most anime is never dubbed into English, or is dubbed months later
- Subtitles mean reading instead of watching
- Human dubbing: studio, actors, director, weeks of work, high cost
- Goal: a dub that keeps the *who*, the *when* and the *how it felt*

**What to say**
"Dubbing is expensive, so only popular shows get it. Subtitles work, but you miss the animation while reading. I wanted to see how close a single PC can get to a real dub."

---

## Slide 3: How a real (human) dub is made

**On screen**
1. Translate the script
2. Adapt it so lines fit the mouth movements and timing
3. Cast voice actors for each character
4. Record line by line with a voice director
5. Mix the new voices with the original music and sound effects

**What to say**
"This is the 'gold standard'. Notice step 2 and step 5: a good dub isn't just translated, it is *timed*, and the music and sound effects stay the same. My project copies this process with AI models at each step."

---

## Slide 4: How existing AI dubbing tools work

**On screen**
- Typical pipeline: speech to text, translate, text to speech, put it on the video
- Examples: online AI dubbing services (e.g. ElevenLabs Dubbing, Rask AI, HeyGen), YouTube's auto-dubbing
- Built for talking-head videos: one speaker, calm voice, clean audio

**What to say**
"Most AI dubbing tools follow the same four steps. They work well for a YouTuber talking to the camera. Anime is different: several characters, shouting, crying, whispering, and loud music under the voices."

---

## Slide 5: Where they fall short on anime

**On screen**
- Flat, "newsreader" emotion: a scream comes out calm
- Every character can end up sounding similar
- English lines run too long and drift out of sync with the scene
- Music and sound effects get damaged or lost
- Usually cloud-only and paid per minute

**What to say**
"These are the things I could hear when watching AI dubs of anime clips. Each problem became one part of my design."

---

## Slide 6: What AnimeDub does differently

**On screen**

| Problem | AnimeDub's answer |
|---|---|
| Music gets damaged | Separate voices from music first, put music back untouched |
| Everyone sounds the same | Detect who is speaking; each character gets their own voice |
| Flat emotion | Use the original Japanese line as the emotion guide for each English line |
| Out of sync | Write the translation to fit the time, then fine-tune speed |
| One bad take ruins a line | Make several takes and automatically keep the best one |

- Runs locally on one PC with a GPU

**What to say**
"This is the core of the project. It's not one AI model; it's a pipeline of several models, each one fixing one problem."

---

## Slide 7: The pipeline at a glance

**On screen**
Episode in, then:
1. **Separate**: split voices from music and effects
2. **Lines & speakers**: find each spoken line and who said it
3. **Transcribe & translate**: Japanese text, then English that fits the time
4. **Voice**: speak each English line in that character's voice and emotion
5. **Best take**: pick the best of several attempts
6. **Mix**: put the new voices over the original music, out comes a video with an English track and the Japanese track

**What to say**
"These are the same six steps you'll see in the app's progress bar later. I'll go through them quickly."

---

## Slide 8: Step 1 and 2: Separate, then find lines and speakers

**On screen**
- Separation model (BS-RoFormer): voices.wav and music+effects.wav
- Voice activity detection (Silero VAD): where each line starts and ends
- Speaker recognition (SpeechBrain ECAPA): a "voice fingerprint" per line, grouped into characters (S0, S1, S2 ...)

**What to say**
"Think of the separation model like taking the singer out of a song. Then I find every stretch of speech. For each line the computer makes a 'voice fingerprint', a list of numbers that is similar for the same person, and groups lines with similar fingerprints together. That's how it knows which character is talking, without anyone labelling it."

---

## Slide 9: Step 3: Transcribe and translate

**On screen**
- Japanese speech to text: Whisper, a version trained on anime (anime-whisper)
- Translation by a large language model (Claude) with a **time budget per line**: about 5 syllables per second
- Optional "director" pass reads the whole episode first, for consistent names and tone
- If a line is still too long, it is asked to shorten it

**What to say**
"Normal translation doesn't care about time. Here every line has a budget: if the Japanese line lasts 2 seconds, the English must be speakable in about 2 seconds. That's the same thing human dub writers do."

---

## Slide 10: Step 4 and 5: Voice and best take

**On screen**
- Text-to-speech model: IndexTTS-2.5
  - **Voice reference**: a clean clip of that character, so it sounds like them
  - **Emotion reference**: the original Japanese line, so it feels like the original
- Fit: small speed changes so the line lands on time
- Best of N: generate several takes, score them, keep the best

**What to say**
"This is the key idea. The voice model gets two audio examples: one says *who* to sound like, the other says *how* to say it. So if the Japanese actor screamed, the English line is screamed too. Because AI speech is a bit random, I make a few versions of each line and automatically keep the one that matches best."

---

## Slide 11: Step 6: Mix, and the honesty rule

**On screen**
- New English voices + original music and effects, matched for loudness
- Output video has 2 audio tracks: English (AI) and Japanese (original)
- The pipeline **never** looks at the official English dub or subtitles
- The official dub is used only afterwards, to grade the result

**What to say**
"An important rule I kept: the system is not allowed to copy the official English dub. It only uses the Japanese audio. The official dub is used only in a separate 'compare' tool, like an answer key for marking."

---

## Slide 12: The app

**On screen**
- Drag and drop a video or audio file
- Choose Fast or Best, press DUB IT
- Live progress: 6 steps, current line, which character, time left
- Cancel stops everything instantly
- When done: Play, or Open folder
- [Screenshot of the app]

**What to say**
"Normally this needs command-line knowledge, so I built a simple desktop app. It's written in Rust with a UI library called Slint, and it just runs the Python pipeline in the background and shows progress. It draws on the CPU so the graphics card's memory stays free for the AI models."

---

## Slide 13: Results (test clip)

**On screen**
- Test: 70-second scene, Witch Hat Atelier episode 3, 14 lines, 3 characters
- Timing: lines start within **0.25 s** of the original (median)
- Our speech overlaps the original speaking time **83%**
- Pitch movement follows the Japanese actor: correlation **0.52** (1.0 = identical)
- Voice similarity to the original character: **0.41** (to the official English actor: 0.21, expected, since that's a different person)
- English lines are about **22% longer** than the Japanese (median), still a weak spot

**What to say**
"I measured the result instead of only listening. Timing is close: a quarter of a second is about the same as a human dub. Pitch follows the original actor moderately. The weakest part is length: English often needs more syllables than Japanese, so some lines are a bit rushed or long."

*(Check these numbers against `work/witchhat03_1220_70/eval/report.md` before presenting.)*

---

## Slide 14: Demo

**On screen**
- Before / after video: Japanese original, then AnimeDub English
- [Embed or link the comparison video]

**What to say**
"Here is the same scene in Japanese, then in my English dub. Listen for the different voices per character and whether the emotion matches."

---

## Slide 15: Limitations

**On screen**
- Slow: needs a GPU, and a full episode takes a long time [fill in: e.g. X minutes per minute of video on your GPU]
- Voices are similar to the original, not identical
- Translation can lose jokes and wordplay
- Only English output for now (the voice model doesn't support Hindi or Malayalam)
- No lip-sync: mouths aren't redrawn

**What to say**
"It's not a replacement for real voice actors. It's a tool for shows that would otherwise never get a dub."

---

## Slide 16: Ethics

**On screen**
- Voice cloning can be misused, so this is for personal and research use only
- Copyrighted episodes: only short clips, for testing and evaluation
- Professional dubbing is real work; this is not meant to replace actors

**What to say**
"Any project that copies voices has to think about consent and misuse. I keep it local, I don't publish dubbed episodes, and I only use short clips for testing."

---

## Slide 17: Tech stack

**On screen**
- Python: the pipeline
- PyTorch models: BS-RoFormer, Silero VAD, anime-whisper, SpeechBrain ECAPA, emotion2vec, IndexTTS-2.5
- Claude: translation
- FFmpeg: audio and video processing
- Rust + Slint: the desktop app
- pytest: [129+] automated tests

**What to say**
"Most of the work was connecting existing models in the right order and measuring the result."

---

## Slide 18: What's next

**On screen**
- Faster runs (fewer wasted takes, smarter memory use: already in progress)
- Better line-length control in translation
- More languages when voice models support them
- Lip-sync

---

## Slide 19: Thank you / Questions

**On screen**
- Thank you
- github.com/aaRon1105-11/animedub
- Questions?

---

## Backup: likely questions and short answers

- **Is this just Google Translate plus a robot voice?** No. It also separates the music, recognises who is speaking, copies each character's voice and emotion, and fits each line to its time slot.
- **Did you train the AI models?** No. I used existing open models and built the pipeline that connects them, plus the timing, selection and evaluation logic.
- **How do you know it's good?** A separate compare tool measures timing, pitch, loudness and voice similarity against the original and the official dub.
- **Does it use the official dub?** Only for grading, never to make the dub.
- **Why Rust for the app?** Small, fast, and a single .exe that doesn't use the graphics card, so the GPU stays free for the AI.
- **Can it do Hindi?** Not yet; the voice model doesn't support it.
