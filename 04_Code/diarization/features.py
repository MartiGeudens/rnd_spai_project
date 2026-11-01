"""B2 features: MFCC + delta + delta-delta per 10 ms frame, CMVN over the session's speech frames,
and fixed-length windows inside the oracle-VAD regions for clustering.

All features are computed at the pipeline sample rate (16 kHz), the same rate as the
separated overlap audio, so separated and unseparated segments are comparable.
"""
from __future__ import annotations

import librosa
import numpy as np

HOP_S = 0.010          # frame hop; frame i is centred at i * HOP_S


def mfcc(audio: np.ndarray, sr: int, n_mfcc: int = 20, drop_c0: bool = True, deltas: bool = True,
         n_mels: int = 40, win_s: float = 0.025) -> np.ndarray:
    """(n_frames, n_dims) MFCC (+ delta + delta-delta). c0 (loudness) is dropped by default:
    it follows the distance to the mic more than the speaker, especially for R1."""
    hop, win = int(round(HOP_S * sr)), int(round(win_s * sr))
    m = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=512, win_length=win, hop_length=hop,
                             n_mels=n_mels, fmin=50, fmax=sr / 2, center=True)
    if drop_c0:
        m = m[1:]
    if deltas:
        m = np.vstack([m, librosa.feature.delta(m, order=1), librosa.feature.delta(m, order=2)])
    return m.T.astype(np.float32)


def frame_mask(intervals, n_frames: int) -> np.ndarray:
    """Boolean per frame: frame centre inside one of the intervals."""
    t = np.arange(n_frames) * HOP_S
    mask = np.zeros(n_frames, dtype=bool)
    for s, e in intervals:
        mask[int(np.ceil(s / HOP_S)): int(np.ceil(e / HOP_S))] = True
    return mask[: len(t)]


def cmvn(feats: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Mean and variance normalisation per dimension, statistics from the (speech) frames in mask."""
    ref = feats if mask is None or not mask.any() else feats[mask]
    return ((feats - ref.mean(axis=0)) / (ref.std(axis=0) + 1e-8)).astype(np.float32)


def windows(vad, win_s: float = 1.5, hop_s: float = 0.75, min_s: float = 0.2) -> list[tuple[float, float]]:
    """Fixed-length windows inside each VAD region; a region shorter than win_s is one window.
    The last window of a region is aligned to the region end, so the whole region is covered."""
    out = []
    for s, e in vad:
        if e - s < min_s:
            continue
        if e - s <= win_s:
            out.append((s, e))
            continue
        starts = list(np.arange(s, e - win_s, hop_s)) + [e - win_s]
        out.extend((float(a), float(a + win_s)) for a in starts)
    return out


def window_embeddings(feats: np.ndarray, wins) -> np.ndarray:
    """Mean and standard deviation of the frames of each window, standardised over all windows."""
    rows = []
    for s, e in wins:
        f = feats[int(round(s / HOP_S)): max(int(round(e / HOP_S)), int(round(s / HOP_S)) + 1)]
        rows.append(np.concatenate([f.mean(axis=0), f.std(axis=0)]))
    x = np.asarray(rows, dtype=np.float64)
    return (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
