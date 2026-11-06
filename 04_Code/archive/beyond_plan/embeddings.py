"""B2 speaker embeddings per window with a pretrained ECAPA-TDNN (SpeechBrain), as an alternative
to the MFCC window statistics in features.py.

Model: speechbrain/spkrec-ecapa-voxceleb (16 kHz, 192-dim, trained on VoxCeleb 1+2; cite
Desplanques et al., "ECAPA-TDNN", Interspeech 2020, and Ravanelli et al., "SpeechBrain", 2021).
Alternative: pyannote/wespeaker-voxceleb-resnet34-LM (ResNet34, 256-dim, VoxCeleb 2, large-margin
fine-tuned; cite Wang et al., "Wespeaker", ICASSP 2023), the embedding model of pyannote's own pipeline.
The embeddings are mean-centred over the recording and L2-normalised, so cosine AHC compares
speakers relative to the session average. Cached per recording (dev only) in data/ecapa16k/.
"""
from __future__ import annotations

import hashlib

import numpy as np

from src.analysis_utils import recording_id
from src.config import DATA_CACHE_DIR, DEV_SESSIONS

from .audio import SAMPLE_RATE

EMB_DIR = DATA_CACHE_DIR / "ecapa16k"
EMB_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
WESPEAKER_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
_encoder = None
_wespeaker = None


def _load_encoder():
    global _encoder
    if _encoder is None:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        _encoder = EncoderClassifier.from_hparams(
            source=EMB_MODEL, savedir=str(DATA_CACHE_DIR / "pretrained_models" / EMB_MODEL.split("/")[-1]),
            run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)   # COPY: no symlinks on Windows
        _encoder.eval()
    return _encoder


def raw_embeddings(audio: np.ndarray, wins, batch: int = 64) -> np.ndarray:
    """(n_windows, 192) ECAPA embeddings of the audio in each window (windows may differ in length)."""
    import torch
    enc = _load_encoder()
    segs = [audio[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)] for s, e in wins]
    out = []
    with torch.no_grad():
        for i in range(0, len(segs), batch):
            chunk = segs[i: i + batch]
            n = max(len(c) for c in chunk)
            x = torch.zeros(len(chunk), n)
            for j, c in enumerate(chunk):
                x[j, : len(c)] = torch.as_tensor(c, dtype=torch.float32)
            lens = torch.tensor([len(c) / n for c in chunk])
            out.append(enc.encode_batch(x, lens).squeeze(1).numpy())
    return np.vstack(out)


def wespeaker_raw_embeddings(audio: np.ndarray, wins, batch: int = 64) -> np.ndarray:
    """(n_windows, 256) WeSpeaker ResNet34 embeddings; windows of equal length are batched together."""
    import torch
    global _wespeaker
    if _wespeaker is None:
        from pyannote.audio import Model
        _wespeaker = Model.from_pretrained(WESPEAKER_MODEL, cache_dir=str(DATA_CACHE_DIR / "pretrained_models" / "pyannote"))
        _wespeaker.eval()
    segs = [audio[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)] for s, e in wins]
    out = np.zeros((len(segs), 256), dtype=np.float32)
    by_len: dict[int, list[int]] = {}
    for i, c in enumerate(segs):
        by_len.setdefault(len(c), []).append(i)
    with torch.no_grad():
        for idx in by_len.values():
            for b in range(0, len(idx), batch):
                ii = idx[b: b + batch]
                x = torch.as_tensor(np.stack([segs[i] for i in ii]), dtype=torch.float32)[:, None, :]
                out[ii] = _wespeaker(x).numpy()
    return out


def ecapa_embeddings(session: str, track: str, audio: np.ndarray, wins, tag: str,
                     model: str = "ecapa") -> np.ndarray:
    """Mean-centred, L2-normalised speaker embeddings per window (model ecapa | wespeaker);
    cached for dev sessions."""
    key = hashlib.sha1(np.round(np.asarray(wins, dtype=float), 3).tobytes()).hexdigest()[:10]
    prefix = "" if model == "ecapa" else f"{model}_"
    path = EMB_DIR / f"{prefix}{recording_id(session, track)}_{tag}_{key}.npy"
    if path.is_file():
        x = np.load(path)
    else:
        x = raw_embeddings(audio, wins) if model == "ecapa" else wespeaker_raw_embeddings(audio, wins)
        if session in DEV_SESSIONS:
            EMB_DIR.mkdir(parents=True, exist_ok=True)
            np.save(path, x)
    x = x - x.mean(axis=0)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
