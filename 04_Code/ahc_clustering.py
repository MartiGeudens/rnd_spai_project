"""
Clustering of the pieces into speakers (agglomerative hierarchical clustering, AHC), and the final
speaker models that the next block uses for the separated streams and the smoothing.

Inputs
------
  mfcc        the (T, C) array given to BicSegmenter.segment (bic_segmentation.py)
  seg_result  the SegmentationResult of that call (pieces and windows tables, bad-frame mask)
  scores      the SpeakerScores of GmmSpeakerScorer.score (gmm_speaker_scoring.py): CLR and LLR
              matrices and the statistics n, F of every piece's model
  scorer      that GmmSpeakerScorer, given when building AhcClusterer, so the UBM, feature columns,
              relevance factor and fast-scoring setting are exactly those used for the scores

Method
------
1. Seeds. Only pieces of at least min_seed_s (2 s) are clustered. Shorter pieces give models that
   barely move from the UBM, so their CLR values are mostly noise. If fewer than k_min pieces are
   that long, all scored pieces are clustered (with a warning).

2. Merging, down to one cluster. Every merge is recorded in a history table, so the stop threshold
   can be applied afterwards (point 3).
   method="readapt" (Zhu et al. 2005: merge, retrain, threshold stop):
       each cluster c keeps the summed statistics n_c, F_c of its pieces; its model is
       adapt_means(n_c, F_c), the same as adapting the UBM on all of its frames at once.
           LLR(X_c | model d) = sum over pieces i in c of T_i * LLR(X_i | model d) / T_c
                                (exact: LLR is an average per frame; T = number of frames)
           CLR(c, d)          = LLR(X_c | model d) + LLR(X_d | model c)
       Repeat: merge the pair with the highest CLR into m; n_m = n_c + n_d, F_m = F_c + F_d;
       rebuild m's model; score every seed piece against it once (the 5 best UBM Gaussians of
       each frame are found once and reused); update m's CLR with every other cluster.
   method="average" (default): scipy average linkage on the fixed CLR matrix of the seeds
       (distance = max CLR - CLR). The CLR of two clusters is the mean CLR of their piece pairs;
       no model is rebuilt. On the development sessions "readapt" merged almost everything into
       one cluster, while the "average" merge scores fall steadily, which suits a threshold.

3. Stop (cut). Merging stops at the first merge whose CLR is below the stop threshold. Then the
   number of speakers is kept between k_min and k_max (defaults 1 and 10; the recordings of train
   and dev have 2-8 speakers): merging goes on past the threshold while K > k_max and never goes
   below k_min. cut(history, threshold) gives K for any threshold from one history table without
   merging again. The threshold comes from theta in one of two ways (theta_mode):
   "absolute": the threshold is theta itself, a CLR value, e.g. theta = 0 (the first setting,
       used with k_min = 2 and k_max = 8): CLR > 0 means each side's frames fit the other's model
       better than the UBM. A fixed CLR threshold is the usual design (Zhu et al. 2005; tuned on
       held-out data, Sell et al. 2018).
   "relative" (default, theta = -0.1): the threshold is set per recording,
           threshold = mu + theta * sigma,
       where mu and sigma are the mean and standard deviation of the CLR over all pairs of seeds of
       this recording. Merging stops when the two most similar clusters left are no more alike than
       a typical pair of seeds of the same recording (theta < 0: somewhat less alike). This is the
       idea of z-norm score normalisation (Auckenthaler et al. 2000) applied within one recording:
       the CLR level differs from recording to recording, so one fixed CLR threshold does not carry
       over. theta = -0.1 with k_min = 1 and k_max = 10 was chosen on the tune sessions by replaying
       saved merge histories (scripts/stopping_rule_study.py); mu, sigma and the threshold are
       saved in the settings.
   With "readapt" the merge CLRs need not fall steadily; the rule above is applied as stated.

4. Final speaker models. Each final cluster's model is adapted from the summed statistics of its
   seed pieces. Every other scored piece is given to the speaker whose model gives its frames the
   highest LLR. Then each speaker model is adapted once more on all of that speaker's pieces.
   Confidence per piece: margin = LLR under its own speaker's final model minus the best LLR under
   any other speaker's model (positive = fits its own speaker best; NaN when K = 1).
   Speakers are named spk1, spk2, ... in order of first appearance in time.

Not labelled here: pieces with too few valid frames ("unscored") and solo segments shorter than
0.5 s (they never became pieces). speaker_candidates.py turns that speech into "gap" candidates
for the next block.

Separated streams (stream_mode "cluster", see speaker_candidates.py) are simply extra rows of the
pieces table (kind = "stream"): they skip the BIC step, get their own model in the GMM step, and
follow the same rules here (a seed if at least min_seed_s long, otherwise assigned afterwards;
their frames go into the final speaker models). Label-free stream checks are reported in
settings["streams"] and the warnings: speakers made only of streams, and overlap regions whose
two streams got the same label.

Outputs (ClusteringResult)
--------------------------
  pieces    piece_id, seg_id, kind (solo / stream), start_s, end_s, n_frames,
            role (seed / assigned / unscored), seed_index (cluster id in the history, -1 if not a
            seed), speaker, llr_own, llr_other_best, margin
  piece_scores  LLR of every scored piece (and stream) under every final speaker model: index
            piece_id, columns spk1..spkK. Column j is speaker index j in the next block, so its
            SPEAKER_00 is spk1. These are the speaker_scores of the candidates (speaker_candidates.py).
  windows   the windows table of seg_result plus the speaker of each window (from its piece)
  history   step, a, b, new, clr, n_clusters_after, size: ids below the number of seeds are seed
            pieces (seed_index), higher ids are merged clusters (number of seeds + step - 1)
  speakers  speaker, n_pieces, n_seeds, total_s, n_frames, n_streams
  means (K, G, D), n (K, G), F (K, G, D)   final speaker GMMs: these means with the UBM's weights
            and variances. The next block scores each separated stream against them with
            gmm_speaker_scoring.llr(stream_frames, clusters.means, ubm).
  segments_list() -> [(start_s, end_s, speaker)] for solo speech (streams too with
  include_streams=True); save() writes CSVs (including piece_scores), an .npz with the speaker GMMs,
  a solo-speech RTTM and the settings. The candidate list for the next block (overlap_assignment.py)
  is built from this result by speaker_candidates.CandidateBuilder.

Not done yet: spectral clustering as an alternative and the dendrogram plot. The checks (purity and
coverage per session, estimated vs true K, confusion on solo speech) are in
scripts/clustering_diagnostics.py, the comparison of stop rules in scripts/stopping_rule_study.py.

Calling it (as main.py does)
----------------------------
    from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm
    from ahc_clustering import AhcClusterer

    scorer = GmmSpeakerScorer(load_ubm("ubm_512.pkl"))
    scores = scorer.score(mfcc, seg_result)          # or (mfcc_x, seg_x) with streams appended
    clusters = AhcClusterer(scorer).cluster(mfcc, seg_result, scores)
    # defaults: average linkage, threshold set per recording (theta -0.1), 1-10 speakers;
    # the first setting: AhcClusterer(scorer, method="readapt", theta_mode="absolute", theta=0.0,
    #                                 k_min=2, k_max=8)
    for w in clusters.warnings:
        print("warning:", w)
    clusters.save(args.out_dir, f"{args.session}_{args.track}")
    solo_labels = clusters.segments_list()          # [(start_s, end_s, "spk1"), ...]
    # the candidate list for overlap_assignment.py: see speaker_candidates.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from gmm_speaker_scoring import Ubm, _loglik_on, _write_csv, adapt_means, llr, top_components

# ============================================================================ settings

METHOD = "average"       # "average" (fixed CLR matrix) or "readapt" (merge, rebuild model, re-score)
THETA = -0.1             # stop threshold: c in mu + c * sigma ("relative") or a CLR value ("absolute", e.g. 0)
THETA_MODE = "relative"  # "relative" (threshold set per recording) or "absolute" (theta is the threshold)
K_MIN = 1                # never fewer speakers than this (2 with the first, absolute setting)
K_MAX = 10               # never more speakers than this (8 with the first, absolute setting)
MIN_SEED_S = 2.0         # pieces at least this long are clustered; shorter ones are assigned afterwards
FRAME_CHUNK = 50_000     # frames scored at once when a merged model is scored (bounds memory)

HISTORY_COLS = ["step", "a", "b", "new", "clr", "n_clusters_after", "size"]


# ============================================================================ stop rule

def cut(history: pd.DataFrame, theta: float = THETA, k_min: int = K_MIN, k_max: int = K_MAX,
        n_items: int | None = None) -> int:
    """Number of speakers K for threshold theta, read from a merge history.

    K_theta = clusters just before the first merge whose CLR is below theta; K = K_theta limited to
    [k_min, k_max] and never more than the number of clustered pieces (n_items, default len + 1).
    """
    n = len(history) + 1 if n_items is None else n_items
    if n <= 0:
        return 0
    clr = history["clr"].to_numpy(float)
    below = np.flatnonzero(~(clr >= theta))          # NaN counts as below
    k_theta = n - (int(below[0]) if len(below) else len(clr))
    return int(min(n, max(min(k_min, n), min(k_theta, k_max))))


def labels_at(history: pd.DataFrame, n_items: int, k: int) -> np.ndarray:
    """Cluster number 0..k-1 of each clustered piece after the first n_items - k merges."""
    members = {i: [i] for i in range(n_items)}
    for row in history.iloc[: max(n_items - k, 0)].itertuples(index=False):
        members[int(row.new)] = members.pop(int(row.a)) + members.pop(int(row.b))
    labels = np.empty(n_items, dtype=int)
    for c, items in enumerate(members.values()):
        labels[items] = c
    return labels


def _frame_llr(X: np.ndarray, top: tuple[np.ndarray, np.ndarray], means: np.ndarray, ubm: Ubm,
               chunk: int = FRAME_CHUNK) -> np.ndarray:
    """Per-frame LLR (N,) of frames X against one model, reusing the UBM's top Gaussians per frame."""
    idx, ubm_ll = top
    out = np.empty(len(X))
    for a in range(0, len(X), chunk):
        sl = slice(a, a + chunk)
        out[sl] = _loglik_on(X[sl], idx[sl], means[None], ubm)[0] - ubm_ll[sl]
    return out


def _stream_diagnostics(pieces: pd.DataFrame, speakers: pd.DataFrame) -> tuple[dict, list[str]]:
    """Label-free checks of how separated streams behave in the clustering (empty without streams).

    Needs no reference labels, so it shows behaviour, not accuracy: speakers made only of streams
    (possibly not real speakers) and overlap regions whose two streams got the same label (separation
    failed, or one stream is residue).
    """
    st = pieces[pieces["kind"] == "stream"]
    if st.empty:
        return {}, []
    labelled = st[st["speaker"] != ""]
    groups = [g for _, g in labelled.groupby("seg_id") if len(g) >= 2]
    same = sum(int(g["speaker"].duplicated().any()) for g in groups)
    only_streams = speakers.loc[(speakers["n_pieces"] > 0) & (speakers["n_streams"] == speakers["n_pieces"]),
                                "speaker"].tolist()
    margins = st["margin"].to_numpy(float)
    diag = {"n_streams": len(st), "n_stream_seeds": int((st["role"] == "seed").sum()),
            "n_stream_assigned": int((st["role"] == "assigned").sum()),
            "n_stream_unscored": int((st["role"] == "unscored").sum()),
            "stream_only_speakers": only_streams, "groups_with_2plus_streams": len(groups),
            "same_label_share": same / len(groups) if groups else None,
            "median_stream_margin": float(np.nanmedian(margins)) if np.isfinite(margins).any() else None}
    warn = []
    if only_streams:
        warn.append(f"speaker(s) {only_streams} are made only of separated streams: possibly not a real speaker")
    if same:
        warn.append(f"in {same} of {len(groups)} overlap regions two streams got the same speaker label "
                    f"(separation failed, or one stream is residue)")
    return diag, warn


# ============================================================================ result

@dataclass
class ClusteringResult:
    """Everything AhcClusterer.cluster produces for one recording (see the module docstring)."""
    pieces: pd.DataFrame
    windows: pd.DataFrame
    history: pd.DataFrame
    speakers: pd.DataFrame
    means: np.ndarray
    n: np.ndarray
    F: np.ndarray
    k: int
    warnings: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    ubm: Ubm | None = field(default=None, repr=False)
    # LLR of every scored piece (and stream) under every final speaker model: index piece_id,
    # columns spk1..spkK; column j is speaker index j in the next block (SPEAKER_00 = spk1).
    piece_scores: pd.DataFrame | None = None

    def segments_list(self, include_streams: bool = False) -> list[tuple[float, float, str]]:
        """[(start_s, end_s, speaker)] of every labelled solo piece (and stream, if asked), in time order."""
        lab = self.pieces[self.pieces["speaker"] != ""]
        if not include_streams and "kind" in lab:
            lab = lab[lab["kind"] != "stream"]
        lab = lab.sort_values("start_s")
        return [(float(r.start_s), float(r.end_s), str(r.speaker)) for r in lab.itertuples(index=False)]

    def save(self, out_dir, stem: str) -> Path:
        """Write <stem>_ahc_pieces/_ahc_windows/_ahc_history/_ahc_speakers.csv, <stem>_ahc_piece_scores.csv,
        <stem>_speakers.npz, <stem>_solo.rttm (file id = stem) and <stem>_ahc_settings.json into out_dir."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("pieces", "windows", "history", "speakers"):
            _write_csv(getattr(self, name), out / f"{stem}_ahc_{name}.csv")
        if self.piece_scores is not None:
            _write_csv(self.piece_scores, out / f"{stem}_ahc_piece_scores.csv", index=True)
        arrays = {"speakers": self.speakers["speaker"].to_numpy(str), "means": self.means.astype(np.float32),
                  "n": self.n.astype(np.float32), "F": self.F.astype(np.float32)}
        if self.ubm is not None:
            arrays.update(ubm_weights=self.ubm.weights, ubm_variances=self.ubm.variances)
        np.savez(out / f"{stem}_speakers.npz", **arrays)
        with (out / f"{stem}_solo.rttm").open("w", encoding="utf-8", newline="\n") as f:
            for s, e, spk in self.segments_list():
                f.write(f"SPEAKER {stem} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")
        info = {"settings": self.settings, "warnings": self.warnings}
        (out / f"{stem}_ahc_settings.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        return out


# ============================================================================ main class

class AhcClusterer:
    """Groups the pieces into speakers by AHC on CLR, then builds and assigns the final speaker models."""

    def __init__(self, scorer, method=METHOD, theta=THETA, k_min=K_MIN, k_max=K_MAX, min_seed_s=MIN_SEED_S,
                 theta_mode=THETA_MODE):
        """scorer: the GmmSpeakerScorer whose score() produced the scores to be clustered.
        theta_mode: "absolute" (theta is the stop threshold on CLR) or "relative" (the threshold is
        mu + theta * sigma of the CLR over all seed pairs of the recording; see point 3 above)."""
        if method not in ("readapt", "average"):
            raise ValueError(f"method must be 'readapt' or 'average', not {method!r}")
        if theta_mode not in ("absolute", "relative"):
            raise ValueError(f"theta_mode must be 'absolute' or 'relative', not {theta_mode!r}")
        self.scorer = scorer
        self.method = method
        self.theta = theta
        self.theta_mode = theta_mode
        self.k_min = k_min
        self.k_max = k_max
        self.min_seed_s = min_seed_s

    def settings(self) -> dict:
        return {"method": self.method, "theta": self.theta, "theta_mode": self.theta_mode, "k_min": self.k_min,
                "k_max": self.k_max, "min_seed_s": self.min_seed_s, **self.scorer.settings()}

    def threshold(self, seeds: np.ndarray, scores) -> tuple[float, dict, list[str]]:
        """Stop threshold on the merge CLR for these seeds (positions in the pieces table).

        Returns (threshold, statistics for the settings, warnings). "absolute": theta itself.
        "relative": mu + theta * sigma, the mean and standard deviation of the CLR over all seed pairs.
        """
        if self.theta_mode == "absolute":
            return float(self.theta), {}, []
        S = len(seeds)
        clr = scores.clr.to_numpy(float)[np.ix_(seeds, seeds)]
        clr = np.where(np.isnan(clr), clr.T, clr)             # use the other half where one is missing
        values = clr[np.triu_indices(S, k=1)]
        values = values[np.isfinite(values)]
        if len(values) < 2:
            return float(self.theta), {"pair_clr_mean": None, "pair_clr_std": None}, [
                f"fewer than 2 finite seed-pair CLRs: no relative threshold, theta = {self.theta} used as a CLR value"]
        mu, sigma = float(values.mean()), float(values.std())
        return mu + self.theta * sigma, {"pair_clr_mean": mu, "pair_clr_std": sigma}, []

    # ---------------------------------------------------------------- merging

    def _merge_readapt(self, seeds: np.ndarray, frames: list, scores) -> pd.DataFrame:
        """Greedy merging with a rebuilt model after every merge (down to one cluster)."""
        sc, ubm = self.scorer, self.scorer.ubm
        S, G, D = len(seeds), ubm.n_components, ubm.dim
        if S < 2:
            return pd.DataFrame(columns=HISTORY_COLS)
        X_all = np.vstack([frames[i] for i in seeds])
        T = np.array([len(frames[i]) for i in seeds], dtype=float)
        starts = np.r_[0, np.cumsum(T)[:-1]].astype(int)
        top_all = top_components(X_all, ubm, sc.top_c)        # found once, reused for every merged model

        n_ids = 2 * S - 1                                     # S seeds + S - 1 merged clusters
        n_c, F_c, T_c = np.zeros((n_ids, G)), np.zeros((n_ids, G, D)), np.zeros(n_ids)
        n_c[:S], F_c[:S], T_c[:S] = scores.n[seeds], scores.F[seeds], T
        A = np.full((S, n_ids), np.nan)                       # A[i, c] = LLR(frames of seed i | model c)
        A[:, :S] = scores.llr.to_numpy(float)[np.ix_(seeds, seeds)]
        A[np.arange(S), np.arange(S)] = scores.pieces["self_llr"].to_numpy(float)[seeds]
        B = np.full((n_ids, n_ids), np.nan)                   # B[c, d] = LLR(frames of cluster c | model d)
        B[:S, :S] = A[:, :S]
        C = np.full((n_ids, n_ids), -np.inf)                  # CLR of active pairs, -inf elsewhere
        C[:S, :S] = np.nan_to_num(B[:S, :S] + B[:S, :S].T, nan=-np.inf)
        np.fill_diagonal(C, -np.inf)
        members = {i: [i] for i in range(S)}
        active = np.zeros(n_ids, dtype=bool)
        active[:S] = True

        rows = []
        for step in range(S - 1):
            if np.isfinite(C.max()):
                a, b = divmod(int(np.argmax(C)), n_ids)
                value = float(C[a, b])
            else:                                             # no finite CLR left: join two clusters anyway
                a, b = np.flatnonzero(active)[:2]
                value = float("nan")
            m = S + step
            n_c[m], F_c[m], T_c[m] = n_c[a] + n_c[b], F_c[a] + F_c[b], T_c[a] + T_c[b]
            members[m] = members.pop(a) + members.pop(b)
            model = adapt_means(n_c[m], F_c[m], ubm, sc.relevance)
            A[:, m] = np.add.reduceat(_frame_llr(X_all, top_all, model, ubm), starts) / T
            active[a] = active[b] = False
            C[[a, b], :] = -np.inf
            C[:, [a, b]] = -np.inf
            for e in np.flatnonzero(active):
                B[m, e] = (T_c[a] * B[a, e] + T_c[b] * B[b, e]) / T_c[m]   # merged frames, model e
                idx = members[e]
                B[e, m] = float((T[idx] * A[idx, m]).sum() / T_c[e])        # frames of e, new model m
                clr = B[m, e] + B[e, m]
                C[m, e] = C[e, m] = clr if np.isfinite(clr) else -np.inf
            active[m] = True
            rows.append({"step": step + 1, "a": int(a), "b": int(b), "new": m, "clr": value,
                         "n_clusters_after": S - step - 1, "size": len(members[m])})
        return pd.DataFrame(rows, columns=HISTORY_COLS)

    def _merge_average(self, seeds: np.ndarray, scores) -> pd.DataFrame:
        """scipy average linkage on the fixed CLR matrix of the seeds (down to one cluster)."""
        S = len(seeds)
        if S < 2:
            return pd.DataFrame(columns=HISTORY_COLS)
        clr = scores.clr.to_numpy(float)[np.ix_(seeds, seeds)]
        off = ~np.eye(S, dtype=bool)
        top = np.nanmax(clr[off])
        dist = top - clr
        dist[~np.isfinite(dist)] = np.nanmax(dist[off]) if np.isfinite(dist[off]).any() else 0.0
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method="average")
        rows = [{"step": s + 1, "a": int(Z[s, 0]), "b": int(Z[s, 1]), "new": S + s, "clr": float(top - Z[s, 2]),
                 "n_clusters_after": S - s - 1, "size": int(Z[s, 3])} for s in range(S - 1)]
        return pd.DataFrame(rows, columns=HISTORY_COLS)

    # ---------------------------------------------------------------- whole step

    def cluster(self, mfcc, seg_result, scores) -> ClusteringResult:
        """Seeds -> merge history -> cut at theta -> final speaker models -> labels for all pieces."""
        sc, ubm = self.scorer, self.scorer.ubm
        G, D = ubm.n_components, ubm.dim
        pieces = scores.pieces.reset_index(drop=True)
        seg_pieces = getattr(seg_result, "pieces", seg_result).reset_index(drop=True)
        if pieces["piece_id"].tolist() != seg_pieces["piece_id"].tolist():
            raise ValueError("scores and seg_result describe different pieces: use the scores of this seg_result")
        frames = sc.piece_frames(mfcc, seg_result)
        if [len(f) for f in frames] != pieces["n_frames"].astype(int).tolist():
            raise ValueError("the frames differ from those that were scored: same mfcc, seg_result and scorer?")

        warnings = []
        P = len(pieces)
        scored = np.flatnonzero(pieces["scored"].to_numpy(bool)) if P else np.zeros(0, dtype=int)
        duration = (pieces["end_s"] - pieces["start_s"]).to_numpy(float)
        seeds = scored[duration[scored] >= self.min_seed_s - 1e-9]
        if len(seeds) < self.k_min and len(scored) > len(seeds):
            warnings.append(f"only {len(seeds)} piece(s) of at least {self.min_seed_s} s: all {len(scored)} "
                            f"scored pieces are clustered instead")
            seeds = scored
        S = len(seeds)
        if S == 0:
            warnings.append("no scored pieces: nothing to cluster")
        elif S < self.k_min:
            warnings.append(f"only {S} piece(s) to cluster: fewer speakers than k_min = {self.k_min}")

        # merge history and cut
        history = self._merge_readapt(seeds, frames, scores) if self.method == "readapt" \
            else self._merge_average(seeds, scores)
        threshold, pair_stats, threshold_warnings = self.threshold(seeds, scores) if S else (float(self.theta), {}, [])
        warnings += threshold_warnings
        k = cut(history, threshold, self.k_min, self.k_max, n_items=S)
        k_theta = cut(history, threshold, 1, max(S, 1), n_items=S)
        if S and k != k_theta:
            rule = f"theta = {self.theta}" if self.theta_mode == "absolute" else \
                f"the relative threshold {threshold:.4f} (mean + {self.theta} x spread of the seed-pair CLRs)"
            warnings.append(f"{rule} alone gives K = {k_theta}; limited to K = {k} "
                            f"(range {self.k_min}..{self.k_max})")
        labels = np.full(P, -1, dtype=int)
        if S:
            labels[seeds] = labels_at(history, S, k)

        # final speaker models: seeds first, then assign the other scored pieces, then adapt on all
        def speaker_models(lab):
            n_spk = np.stack([scores.n[lab == c].sum(axis=0) for c in range(k)]) if k else np.zeros((0, G))
            F_spk = np.stack([scores.F[lab == c].sum(axis=0) for c in range(k)]) if k else np.zeros((0, G, D))
            mu = np.stack([adapt_means(n_spk[c], F_spk[c], ubm, sc.relevance) for c in range(k)]) \
                if k else np.zeros((0, G, D))
            return mu, n_spk, F_spk

        means, n_spk, F_spk = speaker_models(labels)
        others = np.setdiff1d(scored, seeds)
        for i in others:
            labels[i] = int(np.argmax(llr(frames[i], means, ubm, sc.top_c)))
        means, n_spk, F_spk = speaker_models(labels)

        # scores under the final models (kept per speaker for the next block) and confidence
        score_mat = np.full((P, k), np.nan)
        llr_own = np.full(P, np.nan)
        llr_other = np.full(P, np.nan)
        for i in scored:
            v = np.atleast_1d(llr(frames[i], means, ubm, sc.top_c))
            score_mat[i] = v
            llr_own[i] = v[labels[i]]
            if k > 1:
                llr_other[i] = float(np.max(np.delete(v, labels[i])))

        # names spk1.. in order of first appearance; reorder the models the same way
        start = pieces["start_s"].to_numpy(float)
        first = np.array([start[labels == c].min() for c in range(k)])
        order = np.argsort(first, kind="stable")              # order[j] = cluster named spk(j+1)
        rank = np.empty(k, dtype=int)
        rank[order] = np.arange(k)
        means, n_spk, F_spk = means[order], n_spk[order], F_spk[order]
        score_mat = score_mat[:, order]                      # column j = spk(j+1)
        names = np.array([""] * P, dtype=object)
        names[labels >= 0] = [f"spk{rank[c] + 1}" for c in labels[labels >= 0]]
        spk_names = [f"spk{j + 1}" for j in range(k)]

        kinds = pieces["kind"].to_numpy(object) if "kind" in pieces else np.full(P, "solo", dtype=object)
        role = np.full(P, "unscored", dtype=object)
        role[scored] = "assigned"
        role[seeds] = "seed"
        seed_index = np.full(P, -1, dtype=int)
        seed_index[seeds] = np.arange(S)
        out = pd.DataFrame({"piece_id": pieces["piece_id"], "seg_id": pieces["seg_id"], "kind": kinds,
                            "start_s": pieces["start_s"], "end_s": pieces["end_s"], "n_frames": pieces["n_frames"],
                            "role": role, "seed_index": seed_index, "speaker": names,
                            "llr_own": llr_own, "llr_other_best": llr_other, "margin": llr_own - llr_other})
        piece_scores = pd.DataFrame(score_mat, index=pieces["piece_id"].tolist(), columns=spk_names)

        spk_rows = []
        for name in spk_names:
            mine = (out["speaker"] == name).to_numpy()
            spk_rows.append({"speaker": name, "n_pieces": int(mine.sum()),
                             "n_seeds": int((mine & (out["role"] == "seed").to_numpy()).sum()),
                             "total_s": float(duration[mine].sum()), "n_frames": int(out.loc[mine, "n_frames"].sum()),
                             "n_streams": int((mine & (out["kind"] == "stream").to_numpy()).sum())})
        speakers = pd.DataFrame(spk_rows, columns=["speaker", "n_pieces", "n_seeds", "total_s", "n_frames",
                                                   "n_streams"])
        stream_diag, stream_warn = _stream_diagnostics(out, speakers)
        warnings += stream_warn

        windows = getattr(seg_result, "windows", None)
        if windows is not None:
            windows = windows.copy()
            spk_of = {}
            for p, name in zip(seg_pieces.itertuples(index=False), names):
                for w in range(int(p.first_win), int(p.last_win) + 1):
                    spk_of[(p.seg_id, w)] = name
            windows["speaker"] = [spk_of.get((s, int(w)), "") for s, w in zip(windows["seg_id"], windows["win"])]
        else:
            windows = pd.DataFrame()

        n_neg = int((out["margin"] < 0).sum())
        if n_neg:
            warnings.append(f"{n_neg} piece(s) fit another speaker's final model better than their own (margin < 0)")
        settings = dict(self.settings(), n_pieces=P, n_scored=len(scored), n_seeds=S,
                        n_assigned=len(others), threshold=threshold, **pair_stats, k=k, k_theta=k_theta,
                        streams=stream_diag)
        return ClusteringResult(pieces=out, windows=windows, history=history, speakers=speakers, means=means,
                                n=n_spk, F=F_spk, k=k, warnings=warnings, settings=settings, ubm=ubm,
                                piece_scores=piece_scores)
