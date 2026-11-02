"""B1 overlap detection: which speech frames contain two or more speakers, from the audio only.

The oracle VAD says where speech is, not where people overlap, so overlap has to be detected.
A gradient-boosting classifier on MFCC frames (+ context statistics) predicts P(overlap) for
every VAD frame; the posterior is median-smoothed and thresholded, short detections are removed.

Training labels (>= 2 reference speakers) come from the tune split only. To keep the tune
numbers honest, a tune session is processed with a model trained on the other tune sessions
(leave-one-session-out); every other session uses the model trained on all tune sessions.
Models: outputs/models/overlap/<name>.joblib (train with scripts/train_overlap.py).
"""
from __future__ import annotations

import joblib
import numpy as np
from scipy.ndimage import median_filter
from sklearn.ensemble import HistGradientBoostingClassifier

from src.analysis_utils import count_profile, recording_id
from src.config import DATA_CACHE_DIR, DEV_SESSIONS, OUTPUTS_DIR, TUNE_SESSIONS

from .audio import SAMPLE_RATE
from .features import HOP_S, cmvn, frame_mask, mfcc

MODEL_DIR = OUTPUTS_DIR / "models" / "overlap"


def detector_features(audio: np.ndarray, vad, context: int = 25) -> np.ndarray:
    """(n_frames, 180): MFCC c0-c19 + deltas (CMVN over speech), plus their mean and standard
    deviation over +-context frames (0.25 s at the default)."""
    f = mfcc(audio, SAMPLE_RATE, n_mfcc=20, drop_c0=False, deltas=True)
    f = cmvn(f, frame_mask(vad, len(f))).astype(np.float64)
    n, w = len(f), 2 * context + 1
    pad = np.pad(f, ((context, context), (0, 0)), mode="edge")
    c1 = np.vstack([np.zeros((1, f.shape[1])), np.cumsum(pad, axis=0)])
    c2 = np.vstack([np.zeros((1, f.shape[1])), np.cumsum(pad ** 2, axis=0)])
    mean = (c1[w:w + n] - c1[:n]) / w
    std = np.sqrt(np.maximum((c2[w:w + n] - c2[:n]) / w - mean ** 2, 0.0))
    return np.hstack([f, mean, std]).astype(np.float32)


def reference_overlap(ref: dict, n_frames: int) -> np.ndarray:
    """Boolean per frame: two or more reference speakers active (training labels / headroom only)."""
    bounds, counts = count_profile(ref)
    return frame_mask([(s, e) for s, e, c in zip(bounds[:-1], bounds[1:], counts) if c >= 2], n_frames)


def train(x: np.ndarray, y: np.ndarray, seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed).fit(x, y)


def model_name(session: str) -> str:
    """Leave-one-session-out model for tune sessions, the all-tune model for everything else."""
    return f"loso_{session}" if session in TUNE_SESSIONS else "all_tune"


def load_model(session: str):
    path = MODEL_DIR / f"{model_name(session)}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run scripts/train_overlap.py first")
    return joblib.load(path)


def posterior(model, x: np.ndarray, speech: np.ndarray) -> np.ndarray:
    p = np.zeros(len(x), dtype=np.float32)
    if speech.any():
        p[speech] = model.predict_proba(x[speech])[:, 1]
    return p


def detect(p: np.ndarray, speech: np.ndarray, threshold: float = 0.5, median_s: float = 0.2,
           min_s: float = 0.2) -> np.ndarray:
    """Boolean overlap mask from the posterior: median filter, threshold, drop short runs, stay in VAD."""
    k = max(1, int(round(median_s / HOP_S)) | 1)
    m = (median_filter(p, size=k) >= threshold) & speech
    return remove_short(m, int(round(min_s / HOP_S)))


def remove_short(mask: np.ndarray, min_frames: int) -> np.ndarray:
    if min_frames <= 1:
        return mask
    out = mask.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < min_frames:
            out[a:b] = False
    return out


def mask_to_regions(mask: np.ndarray) -> list[tuple[float, float]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return [(float(a * HOP_S - HOP_S / 2) if a else 0.0, float(b * HOP_S - HOP_S / 2))
            for a, b in zip(edges[::2], edges[1::2])]


def save_model(model, name: str) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{name}.joblib")


# Pretrained alternative: pyannote/segmentation-3.0 (Plaquet & Bredin, "Powerset multi-class cross
# entropy loss for neural speaker diarization", Interspeech 2023). It predicts, per ~17 ms frame of a
# 10 s chunk, a powerset class {none, 1, 2, 3, 1+2, 1+3, 2+3}; P(overlap) = sum of the 3 pair classes,
# averaged over the overlapping chunks. Gated on Hugging Face (needs a token, see CLAUDE.md).
PYANNOTE_MODEL = "pyannote/segmentation-3.0"
PYANNOTE_DIR = DATA_CACHE_DIR / "pyannote16k"
_segmenter = None


def pyannote_posterior(session: str, track: str, audio: np.ndarray, n_frames: int, step: float = 1.0) -> np.ndarray:
    """P(overlap) per 10 ms frame from the pyannote segmentation model; cached for dev sessions."""
    global _segmenter
    path = PYANNOTE_DIR / f"{recording_id(session, track)}_s{step:g}.npy"
    if path.is_file():
        p = np.load(path)
    else:
        import torch
        from pyannote.audio import Inference, Model
        if _segmenter is None:
            model = Model.from_pretrained(PYANNOTE_MODEL, cache_dir=str(DATA_CACHE_DIR / "pretrained_models" / "pyannote"))
            _segmenter = Inference(model, step=step, skip_aggregation=True, skip_conversion=True)
        out = _segmenter({"waveform": torch.from_numpy(audio.astype(np.float32))[None], "sample_rate": SAMPLE_RATE})
        chunks, frames = out.data.shape[:2]
        dur = _segmenter.model.specifications.duration
        n = int(np.ceil(len(audio) / SAMPLE_RATE / HOP_S))
        acc, cnt = np.zeros(n), np.zeros(n)
        for c in range(chunks):
            t = out.sliding_window[c].start + (np.arange(frames) + 0.5) * dur / frames
            idx = np.round(t / HOP_S).astype(int)
            ok = idx < n
            pov = np.exp(out.data[c, :, 4:]).sum(axis=1)
            np.add.at(acc, idx[ok], pov[ok])
            np.add.at(cnt, idx[ok], 1)
        filled = cnt > 0                               # 10 ms grid is finer than ~17 ms: interpolate gaps
        p = np.interp(np.arange(n), np.flatnonzero(filled), acc[filled] / cnt[filled]).astype(np.float32)
        if session in DEV_SESSIONS:
            PYANNOTE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(path, p)
    return np.pad(p, (0, max(0, n_frames - len(p))))[:n_frames]
