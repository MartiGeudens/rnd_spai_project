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


def gmm_resegment(feats: np.ndarray, labels: np.ndarray, n_components: int = 16, switch_penalty: float = 50.0,
                  iters: int = 3, smooth_frames: int = 0, min_frames: int = 300, max_train: int = 30000,
                  seed: int = 0) -> np.ndarray:
    """New frame labels (-1 stays -1 = non-speech) after GMM/Viterbi resegmentation."""
    rng = np.random.default_rng(seed)
    labels = labels.copy()
    speech = labels >= 0
    x = feats[speech]
    for _ in range(iters):
        cur = labels[speech]
        keep = [k for k in np.unique(cur) if (cur == k).sum() >= min_frames]
        if len(keep) <= 1:
            labels[speech] = keep[0] if keep else 0
            break
        ll = []
        for k in keep:
            xk = x[cur == k]
            if len(xk) > max_train:
                xk = xk[rng.choice(len(xk), max_train, replace=False)]
            with warnings.catch_warnings():                # 50 EM iterations are enough here
                warnings.simplefilter("ignore", ConvergenceWarning)
                g = GaussianMixture(n_components=min(n_components, len(xk) // 20 or 1), covariance_type="diag",
                                    reg_covar=1e-3, max_iter=50, random_state=seed).fit(xk)
            ll.append(g.score_samples(x))
        path = viterbi(smooth_ll(np.stack(ll, axis=1), smooth_frames), switch_penalty)
        new = np.asarray(keep)[path]
        if np.array_equal(new, cur):
            break
        labels[speech] = new
    return np.unique(labels, return_inverse=True)[1].reshape(labels.shape) - (1 if (labels < 0).any() else 0)
