"""Stage 3: group the vocal lines by speaker and cut one reference clip per voice.

IndexTTS clones a voice from a few seconds of that voice's own audio, so every
line needs a speaker label and every speaker needs one clean clip. Clustering
runs on ECAPA speaker embeddings of the separated vocal stem, which is cleaner
than the raw mix because the music is already gone.

No pyannote diarization: its pretrained pipelines are gated behind a Hugging
Face login, and this pipeline must run offline from existing weights.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from . import audio
from .gpulock import gpu_lock
from .manifest import Job, Segment

MODELS = Path(os.environ.get("ANIMEDUB_MODELS", Path.home() / ".cache" / "animedub-models"))
SPK_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
EMBED_SR = 16000          # ECAPA was trained at 16 kHz

# Cosine distance above which two lines are treated as different voices.
# Measured on 3 min of the test episode (a ~10-character classroom shout at
# 6:00, see work/speakers_test/report.md): 0.4-0.6 shatter one recurring voice
# into 1-2 line fragments (silhouette 0.10-0.26), while 0.8 already merges three
# distinct voices into one 40 s cluster. 0.7 is the knee: silhouette 0.276 and
# six voices with >= 5 s of speech, the plausible cast of a normal scene.
DEFAULT_THRESHOLD = 0.7

MIN_CLUSTER_DUR = 1.0     # shorter lines are too little audio to cluster on their own
REF_SR = 48000            # what the TTS engine expects
REF_MAX = 12.0            # more reference audio than this does not help cloning
REF_GAP = 0.15            # silence between concatenated pieces
REF_PEAK_DBFS = -3.0      # leave headroom so the cloner never clips
REF_PREFER = (2.0, 8.0)   # ECAPA-style "typical" length: enough voice, not a monologue
REF_MIN_ACTIVE_DB = -45.0  # a line this quiet is breaths/music bleed, not usable voice

_MODEL = None


def load_model(device: str = "cpu"):
    """Cached ECAPA encoder. SpeechBrain's default fetch strategy symlinks, which
    Windows refuses without developer mode, so fall back to copying the weights.

    The cache is per process; asking for a different device reloads the 20 MB
    model instead of silently keeping it on the old one."""
    global _MODEL
    if _MODEL is not None and str(_MODEL.device) != device:
        _MODEL = None
    if _MODEL is None:
        from speechbrain.inference.speaker import EncoderClassifier

        kw = dict(source=SPK_MODEL, savedir=str(MODELS / "speechbrain"),
                  run_opts={"device": device})
        try:
            _MODEL = EncoderClassifier.from_hparams(**kw)
        except OSError:
            from speechbrain.utils.fetching import LocalStrategy

            _MODEL = EncoderClassifier.from_hparams(**kw, local_strategy=LocalStrategy.COPY)
    return _MODEL


def embed(x16k_mono: np.ndarray) -> np.ndarray:
    """One L2-normalised speaker vector for a line, so dot product is cosine."""
    import torch

    model = _MODEL if _MODEL is not None else load_model()
    wav = torch.from_numpy(np.ascontiguousarray(x16k_mono, dtype="float32"))[None]
    with torch.no_grad():
        e = model.encode_batch(wav).squeeze().cpu().numpy().astype("float32")
    return e / (np.linalg.norm(e) + 1e-9)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _centroids(vecs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    k = int(labels.max()) + 1
    c = np.stack([vecs[labels == i].mean(axis=0) for i in range(k)])
    return c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)


def _cluster(vecs: np.ndarray, durs: np.ndarray, threshold: float) -> np.ndarray:
    """Cluster the long lines; drop short ones onto the nearest centroid after.

    Short lines (a "hm", a gasp) are too little audio for a reliable embedding
    match, and letting them set the distance threshold would let noise glue
    distant voices together.
    """
    long = durs >= MIN_CLUSTER_DUR
    labels = np.zeros(len(vecs), dtype=int)
    if long.sum() < 2:
        return labels
    labels[long] = AgglomerativeClustering(
        n_clusters=None, distance_threshold=threshold, metric="cosine",
        linkage="average").fit_predict(vecs[long])
    short = np.where(~long)[0]
    if short.size:
        cen = _centroids(vecs[long], labels[long])
        labels[short] = (vecs[short] @ cen.T).argmax(axis=1)
    return labels


def _ref_clip(x: np.ndarray, sr: int, lines: list[tuple[Segment, np.ndarray]],
              centroid: np.ndarray) -> np.ndarray:
    """Concatenate the most typical, loud-enough speech lines into <= REF_MAX s."""
    speech = [(s, v) for s, v in lines if s.kind == "speech"] or lines
    ranked = sorted(speech, key=lambda sv: (not REF_PREFER[0] <= sv[0].dur <= REF_PREFER[1],
                                            -_cos(sv[1], centroid)))
    pieces: list[np.ndarray] = []
    total = 0.0
    for seg, _ in ranked:
        if total >= REF_MAX:
            break
        clip = audio.slice_sec(x, sr, seg.start, seg.end)[:, 0]
        if audio.active_level_db(clip, sr) < REF_MIN_ACTIVE_DB:
            continue
        room = REF_MAX - total - (REF_GAP if pieces else 0.0)
        if seg.dur > room:
            # a single long line still makes a fine reference: keep its head
            if room < 1.0:
                break
            clip = clip[: int(room * sr)]
        pieces.append(clip)
        total += len(clip) / sr + (REF_GAP if len(pieces) > 1 else 0.0)
    if not pieces:
        return np.zeros(int(0.5 * sr), dtype="float32")
    gap = np.zeros(int(REF_GAP * sr), dtype="float32")
    out: list[np.ndarray] = []
    for piece in pieces:
        if out:
            out.append(gap)
        out.append(piece)
    y = np.concatenate(out)
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y * ((10 ** (REF_PEAK_DBFS / 20)) / peak)
    return y.astype("float32")


def assign(job: Job, threshold: float = DEFAULT_THRESHOLD, device: str = "cpu") -> None:
    """Label every speech/non-verbal line with a speaker and write one ref clip each.

    Default is CPU: ECAPA is ~20 MB and runs faster on lines than the GPU
    transfer costs, and it keeps the GPU free for the TTS engine.
    """
    if device.startswith("cuda"):
        with gpu_lock("speakers"):
            _assign(job, threshold, device)
    else:
        _assign(job, threshold, device)
    job.save()


def _assign(job: Job, threshold: float, device: str) -> None:
    load_model(device)
    lines = [s for s in job.segments if s.kind in ("speech", "nonverbal")]
    if not lines:
        job.speakers = {}
        return

    x16, _ = audio.read(job.path("vocals"), sr=EMBED_SR, channels=1)
    clips = [audio.slice_sec(x16, EMBED_SR, s.start, s.end)[:, 0] for s in lines]
    min_samples = int(0.1 * EMBED_SR)
    # Lines with < 0.1 s of audio (including 0-length / past-EOF) crash ECAPA Conv1d
    # or carry no voice signal; skip embedding them and fall back to nearest line.
    usable = [i for i, c in enumerate(clips) if len(c) >= min_samples]
    tiny = [i for i, c in enumerate(clips) if len(c) < min_samples]

    vec_by_idx: dict[int, np.ndarray] = {}
    labels = np.zeros(len(lines), dtype=int)
    if usable:
        u_vecs = np.stack([embed(clips[i]) for i in usable])
        u_durs = np.array([max(0.0, float(lines[i].dur)) for i in usable])
        u_labels = _cluster(u_vecs, u_durs, threshold)
        for idx, vec, lab in zip(usable, u_vecs, u_labels):
            vec_by_idx[idx] = vec
            labels[idx] = int(lab)
        for idx in tiny:
            s = lines[idx]
            nearest = min(
                usable,
                key=lambda u: (
                    max(0.0, s.start - lines[u].end, lines[u].start - s.end),
                    abs((s.start + s.end) - (lines[u].start + lines[u].end)),
                ),
            )
            labels[idx] = labels[nearest]

    # Label by total speaking time, not by first appearance: a one-line
    # bystander should not become "S0" and own the main character's voice.
    seconds: dict[int, float] = {}
    for lab, s in zip(labels, lines):
        seconds[int(lab)] = seconds.get(int(lab), 0.0) + max(0.0, float(s.dur))
    order = sorted(seconds, key=lambda c: -seconds[c])
    names = {c: f"S{i}" for i, c in enumerate(order)}

    x48, sr = audio.read(job.path("vocals"), sr=REF_SR, channels=1)
    job.speakers = {}
    (job.wd / "speakers").mkdir(parents=True, exist_ok=True)
    for c in order:
        sid = names[c]
        all_members = [s for s, lab in zip(lines, labels) if int(lab) == c]
        emb_members = [(lines[i], vec_by_idx[i]) for i in usable if int(labels[i]) == c]
        if emb_members:
            mean = np.stack([v for _, v in emb_members]).mean(axis=0)
            centroid = mean / (np.linalg.norm(mean) + 1e-9)
        else:
            centroid = np.zeros(1, dtype="float32")
        ref = job.wd / "speakers" / f"{sid}.wav"
        audio.write(ref, _ref_clip(x48, sr, emb_members, centroid)[:, None], sr)
        job.speakers[sid] = {"name": sid, "ref": str(ref), "lines": len(all_members),
                             "seconds": round(seconds[c], 3)}
    for s, lab in zip(lines, labels):
        s.speaker = names[int(lab)]
