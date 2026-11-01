"""B3 overlap assignment: who is the second (or both) speaker(s) in a detected overlap region.

  second     no separation: the second speaker is the best-scoring other speaker GMM over the region
  sepformer  SepFormer splits the region into 2 signals; their MFCCs are scored against every speaker
             GMM and the Hungarian algorithm assigns the 2 signals to 2 different speakers

The separated signals are cached per recording (dev only, 16 kHz) in 04_Code/data/sepformer16k/.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.analysis_utils import recording_id
from src.config import DATA_CACHE_DIR, DEV_SESSIONS

from .audio import SAMPLE_RATE
from .features import HOP_S

SEP_DIR = DATA_CACHE_DIR / "sepformer16k"
SEP_MODEL = "speechbrain/sepformer-whamr16k"     # 16 kHz, trained on noisy + reverberant mixtures
_separator = None


def frame_range(s: float, e: float, n_frames: int) -> slice:
    return slice(int(np.ceil(s / HOP_S)), min(int(np.ceil(e / HOP_S)), n_frames))


def add_second_best(labels: np.ndarray, regions, keep, gmms, feats: np.ndarray) -> np.ndarray:
    """labels2 (-1 = none): per overlap region, the other speaker whose GMM scores best on average."""
    labels2 = np.full_like(labels, -1)
    if len(keep) < 2:
        return labels2
    for s, e in regions:
        sl = frame_range(s, e, len(labels))
        if sl.stop <= sl.start:
            continue
        score = np.array([g.score_samples(feats[sl]).mean() for g in gmms])
        order = np.asarray(keep)[np.argsort(-score)]
        own = labels[sl]
        labels2[sl] = np.where(own == order[0], order[1], order[0])
    return labels2


def separate(session: str, track: str, audio: np.ndarray, regions, tag: str, context: float = 0.5) -> list[np.ndarray]:
    """(2, n) separated signals per region at 16 kHz; cached for dev sessions under a key of the regions."""
    global _separator
    key = hashlib.sha1(np.round(np.asarray(regions, dtype=float), 3).tobytes()).hexdigest()[:10]
    path = SEP_DIR / f"{recording_id(session, track)}_{tag}_{key}.npz"
    if path.is_file():
        with np.load(path) as z:
            return [z[f"r{i}"] for i in range(len(regions))]
    if _separator is None:
        from sepformer_separation import SepformerSeparator
        from src.config import DATA_CACHE_DIR as cache
        _separator = SepformerSeparator(SEP_MODEL, savedir=str(cache / "pretrained_models"))
    out = [r["sources"] for r in _separator.separate_regions(audio, SAMPLE_RATE, regions, context=context)]
    if session in DEV_SESSIONS:
        SEP_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"r{i}": (src * 32767).astype(np.int16).astype(np.float32) / 32767
                          for i, src in enumerate(out)})
    return out


def add_separated(labels: np.ndarray, regions, sources, keep, gmms, featurize) -> np.ndarray:
    """Hungarian assignment of the 2 separated signals of each region to 2 different speakers.
    `featurize(signal)` returns normalised MFCC frames of a signal. Sets labels (first speaker)
    in place and returns labels2 (second speaker), both covering the region."""
    labels2 = np.full_like(labels, -1)
    if len(keep) < 2:
        return labels2
    for (s, e), src in zip(regions, sources):
        sl = frame_range(s, e, len(labels))
        if sl.stop <= sl.start or src.shape[1] < int(0.05 * SAMPLE_RATE):
            continue
        score = np.array([[g.score_samples(f).mean() for g in gmms] for f in map(featurize, src)])  # (2, K)
        rows, cols = linear_sum_assignment(score, maximize=True)
        pair = np.asarray(keep)[cols[np.argsort(rows)]]
        labels[sl] = pair[0]
        labels2[sl] = pair[1]
    return labels2
