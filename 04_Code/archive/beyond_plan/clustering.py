"""B2 clustering: agglomerative hierarchical clustering (AHC) of window embeddings.

The number of speakers is unknown (2-8 in the data), so the dendrogram is cut at a distance
threshold that is tuned on the tune split (cosine distance for average linkage, Euclidean
distance for Ward linkage, so the thresholds of the two are on different scales). Tiny clusters (usually noise, laughter or overlap)
are merged into the nearest large cluster.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist


def ahc(x: np.ndarray, threshold: float, method: str = "average", metric: str = "cosine",
        max_speakers: int = 10, min_cluster_frac: float = 0.02) -> np.ndarray:
    """Labels 0..K-1 for the rows of x (K <= max_speakers), ordered by cluster size."""
    if len(x) < 2:
        return np.zeros(len(x), dtype=int)
    if method == "ward":                         # Ward is defined for Euclidean distances only
        metric = "euclidean"
    z = linkage(pdist(x, metric=metric), method=method)
    labels = fcluster(z, t=threshold, criterion="distance") - 1
    if labels.max() + 1 > max_speakers:
        labels = fcluster(z, t=max_speakers, criterion="maxclust") - 1
    return merge_small(x, labels, min_cluster_frac, metric)


def spectral(x: np.ndarray, max_speakers: int = 8, p_fracs=None, fixed_k: int | None = None,
             min_cluster_frac: float = 0.02, seed: int = 0) -> tuple[np.ndarray, int]:
    """Spectral clustering with the speaker count from the eigengap (NME-SC, Park et al., "Auto-tuning
    spectral clustering for speaker diarization using normalized maximum eigengap", IEEE SPL 2019).
    Cosine affinity, each row binarised to its p nearest neighbours; p is chosen per recording by the
    lowest p / (normalised max eigengap). Returns (labels ordered by cluster size, estimated K)."""
    from sklearn.cluster import KMeans
    n = len(x)
    if n < 4:
        return np.zeros(n, dtype=int), 1
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    sim = xn @ xn.T
    order = np.argsort(-sim, axis=1)
    best = None
    for frac in p_fracs or np.linspace(0.01, 0.2, 20):
        p = max(2, int(frac * n))
        a = np.zeros_like(sim)
        np.put_along_axis(a, order[:, :p], 1.0, axis=1)
        a = (a + a.T) / 2
        lap = np.diag(a.sum(axis=1)) - a
        w, v = np.linalg.eigh(lap)
        gaps = np.diff(w[: max_speakers + 1])
        k = int(np.argmax(gaps)) + 1
        ratio = p / (gaps.max() / (w[-1] + 1e-10) + 1e-10)
        if best is None or ratio < best[0]:
            best = (ratio, k, v)
    _, k, v = best
    k = fixed_k or k
    if k <= 1:
        return np.zeros(n, dtype=int), 1
    emb = v[:, :k]
    labels = KMeans(k, n_init=10, random_state=seed).fit_predict(emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12))
    return merge_small(x, labels, min_cluster_frac, "cosine"), k


def merge_small(x: np.ndarray, labels: np.ndarray, min_frac: float, metric: str = "cosine") -> np.ndarray:
    """Give the members of clusters smaller than min_frac of all rows the label of the nearest
    large cluster centroid; relabel so that 0 is the largest cluster."""
    sizes = np.bincount(labels)
    big = np.flatnonzero(sizes >= max(1, min_frac * len(labels)))
    if len(big) == 0:
        big = np.array([int(np.argmax(sizes))])
    cents = np.stack([x[labels == k].mean(axis=0) for k in big])
    small = ~np.isin(labels, big)
    if small.any():
        if metric == "cosine":
            a = x[small] / (np.linalg.norm(x[small], axis=1, keepdims=True) + 1e-12)
            b = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-12)
            labels = labels.copy()
            labels[small] = big[np.argmax(a @ b.T, axis=1)]
        else:
            d = ((x[small, None, :] - cents[None]) ** 2).sum(-1)
            labels = labels.copy()
            labels[small] = big[np.argmin(d, axis=1)]
    order = np.argsort(-np.bincount(labels, minlength=labels.max() + 1))
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    labels = remap[labels]
    return np.unique(labels, return_inverse=True)[1]
