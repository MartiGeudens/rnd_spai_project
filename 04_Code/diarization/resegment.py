"""B3 resegmentation: one GMM per cluster on frame level, then Viterbi with a switch penalty.

Starting from the clustering labels, each iteration
  1. fits a diagonal GMM per speaker on that speaker's speech frames (MFCC + deltas, CMVN),
  2. scores every speech frame against every speaker GMM (log-likelihood),
  3. decodes the best label sequence over all speech frames with a fixed penalty for a
     speaker change (an HMM with one state per speaker and uniform switch probability).
Speakers that end up with too few frames are dropped, so the speaker count can shrink.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture


def viterbi(ll: np.ndarray, switch_penalty: float) -> np.ndarray:
    """Best state sequence for frame log-likelihoods ll (T, K) with a cost per state change."""
    T, K = ll.shape
    back = np.zeros((T, K), dtype=np.int32)
    delta = ll[0].copy()
    for t in range(1, T):
        best = int(np.argmax(delta))
        switch = delta[best] - switch_penalty
        stay = delta >= switch
        back[t] = np.where(stay, np.arange(K), best)
        delta = np.where(stay, delta, switch) + ll[t]
    path = np.empty(T, dtype=np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def smooth_ll(ll: np.ndarray, frames: int) -> np.ndarray:
    """Moving average of the log-likelihoods over `frames` frames (0/1 = off)."""
    if frames <= 1:
        return ll
    kernel = np.ones(frames) / frames
    return np.stack([np.convolve(ll[:, k], kernel, mode="same") for k in range(ll.shape[1])], axis=1)


def fit_gmms(x: np.ndarray, labels: np.ndarray, keep, n_components: int = 16, max_train: int = 30000,
             seed: int = 0) -> list[GaussianMixture]:
    """One diagonal GMM per speaker in `keep`, trained on the rows of x with that label."""
    rng = np.random.default_rng(seed)
    gmms = []
    for k in keep:
        xk = x[labels == k]
        if len(xk) > max_train:
            xk = xk[rng.choice(len(xk), max_train, replace=False)]
        with warnings.catch_warnings():                # 50 EM iterations are enough here
            warnings.simplefilter("ignore", ConvergenceWarning)
            gmms.append(GaussianMixture(n_components=min(n_components, len(xk) // 20 or 1), covariance_type="diag",
                                        reg_covar=1e-3, max_iter=50, random_state=seed).fit(xk))
    return gmms


def speaker_gmms(feats: np.ndarray, labels: np.ndarray, train_mask: np.ndarray | None = None,
                 n_components: int = 16, min_frames: int = 300) -> tuple[list[int], list[GaussianMixture]]:
    """Speaker IDs with >= min_frames training frames and their GMMs (training frames: labels >= 0 & train_mask)."""
    use = (labels >= 0) if train_mask is None else (labels >= 0) & train_mask
    keep = [int(k) for k in np.unique(labels[use]) if (labels[use] == k).sum() >= min_frames]
    return keep, fit_gmms(feats[use], labels[use], keep, n_components)


def gmm_resegment(feats: np.ndarray, labels: np.ndarray, n_components: int = 16, switch_penalty: float = 50.0,
                  iters: int = 3, smooth_frames: int = 0, min_frames: int = 300,
                  train_mask: np.ndarray | None = None) -> np.ndarray:
    """New frame labels (-1 stays -1 = non-speech) after GMM/Viterbi resegmentation.
    `train_mask` (optional) limits the GMM training frames, e.g. to frames without detected overlap."""
    labels = labels.copy()
    speech = labels >= 0
    x = feats[speech]
    for _ in range(iters):
        cur = labels[speech]
        keep, gmms = speaker_gmms(feats, labels, train_mask, n_components, min_frames)
        if len(keep) <= 1:
            labels[speech] = keep[0] if keep else 0
            break
        ll = np.stack([g.score_samples(x) for g in gmms], axis=1)
        new = np.asarray(keep)[viterbi(smooth_ll(ll, smooth_frames), switch_penalty)]
        if np.array_equal(new, cur):
            break
        labels[speech] = new
    return np.unique(labels, return_inverse=True)[1].reshape(labels.shape) - (1 if (labels < 0).any() else 0)
