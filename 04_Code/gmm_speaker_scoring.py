"""
Speaker comparison with GMMs: one MAP-adapted model per piece, then LLR and CLR scores between pieces.

Inputs
------
  mfcc        the same (T, C) array that went into BicSegmenter.segment (bic_segmentation.py)
  seg_result  the SegmentationResult of that call: its pieces table (frame_start, frame_end) and its
              bad-frame mask, so exactly the same frames are used
  ubm         universal background model of the same track (D1 UBM for D1, R1 UBM for R1), trained
              by a teammate; read with load_ubm() from an sklearn GaussianMixture (.pkl / .joblib,
              saved with joblib or pickle), a .npz or a dict

Feature columns: the MFCCs come from speechfeatureextraction.extract_recording_mfcc(signal, num_ceps=20), so
columns c0..c19. FEATURE_COLUMNS = slice(1, 20) uses c1..c19 and drops c0 (loudness), as in the BIC
step. The team's UBM holds c0..c19; load_ubm() removes its c0 dimension (UBM_KEEP_DIMS). For a
diagonal GMM this is exact: the weights stay, and the c0 column of the means and variances is left out.
The number of feature columns used must equal the UBM's dimension after that.

Method
------
1. One GMM per piece by MAP adaptation (Reynolds, Quatieri & Dunn 2000; Zhu et al. 2005).
   Copy the UBM and move only its means toward the piece's frames:
       gamma_tk = share of frame t given to Gaussian k by the UBM (posterior)
       n_k      = sum_t gamma_tk                     soft count of frames for Gaussian k
       F_k      = sum_t gamma_tk * x_t               so E_k[x] = F_k / n_k
       alpha_k  = n_k / (n_k + r)
       mu_k'    = alpha_k * E_k[x] + (1 - alpha_k) * mu_k  =  (F_k + r * mu_k) / (n_k + r)
   r = 16 (relevance factor). A Gaussian that saw many frames moves far; one that saw few stays put.
   Weights and variances stay those of the UBM. n and F simply add up, so a merged cluster's model
   is adapt_means(n_i + n_j, F_i + F_j): the clustering step can re-adapt after each merge without
   going back to the frames.

2. Scores (Reynolds et al. 2000 for LLR and fast scoring; Zhu et al. 2005 for CLR).
       LLR(X | s)  = 1/T * sum_t [ log p(x_t | model s) - log p(x_t | UBM) ]
       CLR(i, j)   = LLR(X_i | model j) + LLR(X_j | model i)
   CLR is symmetric; higher means more alike. A piece scored against its own model is biased high,
   so the CLR diagonal is NaN and that value is reported as self_llr.
   Fast scoring: per frame, only the TOP_C = 5 UBM Gaussians that score best for that frame are
   used, in the UBM and in every adapted model (the models differ only in their means, so the same
   Gaussians dominate). top_c=None scores with all Gaussians (exact, slower).

The UBM provided by the team: ubm_512.pkl
------------------------------------------
  - sklearn GaussianMixture, 512 Gaussians, covariance_type="diag", 20 features (c0..c19 of
    extract_recording_mfcc(num_ceps=20)), float32; k-means start, random_state=42, converged after 82 EM
    iterations, average log-likelihood -22.96 per frame; sklearn 1.9.1
  - saved with joblib (the arrays are stored inline), so it is read with joblib.load; plain
    pickle.load cannot read it. joblib comes with scikit-learn.
  - its features are normalised (overall mean 0, variance 1 per coefficient), like recording-level CMVN
  - 7 variances of one Gaussian are below VAR_FLOOR (1e-3) and are raised to it (with a warning)
  - trained on the individual headset (close-talk) recordings, not on D1 or R1 audio (teammate,
    2026-11-16). Headsets are allowed for training, but the test features come from a far-field
    mic (reverberation, noise, Wiener filter), so this UBM does not match the test channel. CMVN
    removes a fixed channel colour, not reverberation longer than a frame.
  - 512 Gaussians (the plan started from 128): each Gaussian sees fewer frames of a piece, so the
    adapted models move less (lower mean_alpha); a smaller r may suit it when tuning

What any UBM must match
-----------------------
  - diagonal covariances (sklearn covariance_type="diag")
  - trained only on training sessions of the same track (D1 audio for the D1 UBM); ubm_512.pkl
    does not meet this yet (headset audio)
  - exactly the same feature chain as at test time: Wiener filter -> 16 kHz -> extract_recording_mfcc
    -> CMVN over all frames of the whole recording; the same coefficients (c0..c19, c1..c19 used);
    no deltas unless both sides use them
  - delivered as an sklearn GaussianMixture (joblib or pickle), or a .npz with weights (K,),
    means (K, D), variances (K, D)

Known limits
------------
  - Short pieces (about 0.5-2 s) give models close to the UBM, so their CLR is near 0 against every
    other piece and carries little information. mean_alpha in the pieces table shows how far each
    model moved. The remedy belongs to the clustering step (long pieces start the clusters, short
    ones are assigned afterwards).
  - r = 16 is the starting value; tune 8-32 later.
  - Not done yet: the check of how well CLR separates same-speaker from different-speaker piece
    pairs (EER against the reference RTTM, D1 vs R1, R1 near vs far pieces) and a synthetic sanity
    check.

Calling it from main.py
-------------------------------------------------------------------------------------
    from speechfeatureextraction import extract_recording_mfcc
    from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm

    mfcc, stats = extract_recording_mfcc(audio16, num_ceps=20)   # (T, 20): c0..c19
    ubm = load_ubm("ubm_512.pkl")                                # UBM of this track; c0 removed -> 19 dims
    scores = GmmSpeakerScorer(ubm).score(mfcc, seg_result)       # same mfcc as the BIC step
    for w in scores.warnings:
        print("warning:", w)
    scores.save(args.out_dir, f"{args.session}_{args.track}")
    clr = scores.clr                                             # input to the clustering step
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

# ============================================================================ settings

FEATURE_COLUMNS = slice(1, 20)     # c1..c19 of extract_recording_mfcc(num_ceps=20): c0 dropped
UBM_KEEP_DIMS = slice(1, None)     # the team's UBM holds c0..c19: keep its c1..c19 dimensions
RELEVANCE = 16.0                   # MAP relevance factor r
TOP_C = 5                          # UBM Gaussians per frame used for scoring (None = all)
MIN_FRAMES = 50                    # pieces with fewer valid frames get no model (0.5 s)
VAR_FLOOR = 1e-3                   # floor for UBM variances (features have unit variance after CMVN)
LOW_ALPHA = 0.2                    # a model with mean_alpha below this barely moved from the UBM
CHUNK_BYTES = 100e6                # memory budget when scoring frames against many models at once


# ============================================================================ UBM

@dataclass
class Ubm:
    """Diagonal-covariance GMM: weights (K,), means (K, D), variances (K, D)."""
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self):
        with np.errstate(divide="ignore"):         # a zero weight gives -inf: that Gaussian is never used
            # g_k = log w_k - 1/2 sum_d log(2 pi var_kd); shared by every adapted model (only means move)
            self.log_norm = np.log(self.weights) - 0.5 * np.log(2 * np.pi * self.variances).sum(axis=1)
        self.inv_var = 1.0 / self.variances

    @property
    def n_components(self) -> int:
        return len(self.weights)

    @property
    def dim(self) -> int:
        return self.means.shape[1]


def make_ubm(weights, means, variances, var_floor: float = VAR_FLOOR) -> Ubm:
    """Check the arrays and build a Ubm (weights renormalised, variances floored, with warnings)."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    mu = np.asarray(means, dtype=np.float64)
    var = np.asarray(variances, dtype=np.float64)
    if mu.ndim != 2 or var.shape != mu.shape or len(w) != len(mu):
        raise ValueError(f"UBM shapes do not fit: weights {w.shape}, means {mu.shape}, variances {var.shape} "
                         f"(expected (K,), (K, D), (K, D); full covariances are not supported)")
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(var))):
        raise ValueError("UBM contains NaN or Inf")
    if np.any(w < 0) or np.any(var <= 0):
        raise ValueError("UBM has negative weights or non-positive variances")
    warn = []
    if abs(w.sum() - 1) > 1e-3:
        warn.append(f"UBM weights sum to {w.sum():.4f}; renormalised to 1")
    w = w / w.sum()
    n_floor = int((var < var_floor).sum())
    if n_floor:
        warn.append(f"{n_floor} UBM variances below {var_floor} raised to that floor")
    return Ubm(weights=w, means=mu, variances=np.maximum(var, var_floor), warnings=warn)


def load_ubm(source, var_floor: float = VAR_FLOOR, keep_dims=UBM_KEEP_DIMS) -> Ubm:
    """Read the UBM from an sklearn GaussianMixture, a dict, a .npz file or a .pkl/.joblib file.

    .npz / dict keys: weights, means, variances (or covariances). A .pkl/.joblib may hold either a
    GaussianMixture or such a dict; it is read with joblib.load (which also reads plain pickles; the
    team's ubm_512.pkl needs it), or with pickle.load if joblib is not installed. Unpickling runs code
    from the file: only load files from the team.

    keep_dims selects the UBM dimensions that are used (default: drop the first one, c0). For a
    diagonal GMM this is exact: the mixture of the remaining dimensions keeps the same weights.
    Use keep_dims=slice(None) to keep every dimension.
    """
    obj = source
    if isinstance(source, (str, Path)):
        path = Path(source)
        ext = path.suffix.lower()
        if ext == ".npz":
            with np.load(path, allow_pickle=False) as data:
                obj = {k: data[k] for k in data.files}
        elif ext in (".pkl", ".pickle", ".joblib"):
            try:
                import joblib                        # comes with scikit-learn
                obj = joblib.load(path)
            except ImportError:
                with path.open("rb") as f:
                    obj = pickle.load(f)
        else:
            raise ValueError(f"{path.name}: no reader for '{ext}' (use .npz, .pkl or .joblib, see load_ubm)")

    if hasattr(obj, "means_") and hasattr(obj, "weights_"):           # sklearn GaussianMixture
        kind = getattr(obj, "covariance_type", "diag")
        weights = obj.weights_
        means = np.asarray(obj.means_, dtype=np.float64)
        cov = np.asarray(obj.covariances_, dtype=np.float64)
        if kind == "diag":
            variances = cov
        elif kind == "spherical":
            variances = np.repeat(cov.reshape(-1, 1), means.shape[1], axis=1)
        else:
            raise ValueError(f"UBM has covariance_type={kind!r}; diagonal covariances are needed "
                             f"(train it with covariance_type='diag')")
        n_features = getattr(obj, "n_features_in_", None)
        if n_features is not None and int(n_features) != means.shape[1]:
            raise ValueError(f"UBM n_features_in_={n_features} but its means have {means.shape[1]} columns")
    elif isinstance(obj, dict):
        var_key = "variances" if "variances" in obj else "covariances"
        if not {"weights", "means", var_key} <= set(obj):
            raise KeyError(f"UBM dict needs keys weights, means, variances; got {sorted(obj)}")
        weights, means, variances = obj["weights"], np.asarray(obj["means"]), np.asarray(obj[var_key])
    else:
        raise TypeError(f"cannot read a UBM from {type(obj).__name__}")

    if means.ndim == 2 and variances.ndim == 2:
        means, variances = means[:, keep_dims], variances[:, keep_dims]
    return make_ubm(weights, means, variances, var_floor)


# ============================================================================ core functions

def component_loglik(X: np.ndarray, means: np.ndarray, ubm: Ubm) -> np.ndarray:
    """(T, K): log w_k + log N(x_t | means_k, var_k) for every frame and Gaussian.

    Uses sum_d (x - mu)^2 / var = x^2 . (1/var) - 2 x . (mu/var) + sum mu^2/var  (one matrix product).
    """
    iv = ubm.inv_var
    quad = (X ** 2) @ iv.T - 2.0 * X @ (means * iv).T + (means ** 2 * iv).sum(axis=1)
    return ubm.log_norm - 0.5 * quad


def _stats_and_loglik(X: np.ndarray, ubm: Ubm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n (K,), F (K, D) and the per-frame UBM log-likelihood (T,)."""
    ll = component_loglik(X, ubm.means, ubm)
    frame_ll = logsumexp(ll, axis=1)
    post = np.exp(ll - frame_ll[:, None])                     # gamma_tk, each row sums to 1
    return post.sum(axis=0), post.T @ X, frame_ll


def map_stats(X: np.ndarray, ubm: Ubm) -> tuple[np.ndarray, np.ndarray]:
    """Soft counts n (K,) and first-order sums F (K, D) of frames X under the UBM."""
    n, F, _ = _stats_and_loglik(X, ubm)
    return n, F


def adapt_means(n: np.ndarray, F: np.ndarray, ubm: Ubm, relevance: float = RELEVANCE) -> np.ndarray:
    """MAP-adapted means (K, D): (F_k + r mu_k) / (n_k + r) = alpha_k E_k[x] + (1 - alpha_k) mu_k."""
    return (F + relevance * ubm.means) / (n + relevance)[:, None]


def mean_alpha(n: np.ndarray, relevance: float = RELEVANCE) -> float:
    """Frame-weighted average of alpha_k = n_k / (n_k + r): how far the model moved from the UBM (0..1)."""
    total = n.sum()
    return float((n * n / (n + relevance)).sum() / total) if total > 0 else 0.0


def top_components(X: np.ndarray, ubm: Ubm, top_c: int | None = TOP_C) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: indices (T, c) of the best UBM Gaussians and the UBM log-likelihood (T,) over them."""
    ll = component_loglik(X, ubm.means, ubm)
    k = ubm.n_components
    if top_c is None or top_c >= k:
        return np.tile(np.arange(k), (len(X), 1)), logsumexp(ll, axis=1)
    idx = np.argpartition(-ll, top_c - 1, axis=1)[:, :top_c]
    return idx, logsumexp(np.take_along_axis(ll, idx, axis=1), axis=1)


def _loglik_on(X: np.ndarray, idx: np.ndarray, means_stack: np.ndarray, ubm: Ubm) -> np.ndarray:
    """(M, T): log p(x_t | model m) using only the Gaussians idx[t], for models means_stack (M, K, D)."""
    iv = ubm.inv_var[idx]                                     # (T, c, D)
    diff = X[None, :, None, :] - means_stack[:, idx]          # (M, T, c, D)
    quad = np.einsum("mtcd,mtcd,tcd->mtc", diff, diff, iv)
    return logsumexp(ubm.log_norm[idx][None] - 0.5 * quad, axis=2)


def llr(X: np.ndarray, means, ubm: Ubm, top_c: int | None = TOP_C, chunk_bytes: float = CHUNK_BYTES,
        top: tuple[np.ndarray, np.ndarray] | None = None):
    """Average per-frame log-likelihood ratio of frames X: adapted model(s) vs the UBM.

    means: (K, D) for one model -> float, or (M, K, D) for several models -> array (M,).
    The UBM's top Gaussians per frame are found once and reused for every model.
    top: optional (idx, ubm_ll) = top_components(X, ubm, top_c), computed earlier for the same X;
         saves that step when the same frames are scored again and again (e.g. during clustering).
    """
    X = np.asarray(X, dtype=np.float64)
    stack = np.asarray(means, dtype=np.float64)
    single = stack.ndim == 2
    if single:
        stack = stack[None]
    out = np.full(len(stack), np.nan)
    if len(X) == 0:
        return float(out[0]) if single else out
    idx, ubm_ll = top_components(X, ubm, top_c) if top is None else top
    per_model = 3 * X.shape[0] * idx.shape[1] * X.shape[1] * 8          # bytes of temporaries per model
    step = max(1, int(chunk_bytes // per_model))
    for a in range(0, len(stack), step):
        out[a:a + step] = (_loglik_on(X, idx, stack[a:a + step], ubm) - ubm_ll[None]).mean(axis=1)
    return float(out[0]) if single else out


# ============================================================================ result

def _write_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """Times (columns ending in _s) to 1 us, every other float to 4 decimals."""
    df = df.copy()
    for col in df.columns:
        if df[col].dtype.kind == "f":
            df[col] = df[col].round(6 if str(col).endswith("_s") else 4)
    df.to_csv(path, index=index)


@dataclass
class SpeakerScores:
    """Everything GmmSpeakerScorer.score produces for one recording (hand-over to the clustering step).

    pieces  piece_id, seg_id, kind ("solo", or "stream" for separated streams appended by
            speaker_candidates.extend_with_streams), start_s, end_s, n_frames (valid frames used), scored (has a model),
            mean_alpha (how far the model moved, 0..1), self_llr (piece vs its own model),
            ubm_avg_loglik (average UBM log-likelihood per frame)
    llr     P x P, row i = frames of piece i, column j = model of piece j; diagonal NaN
    clr     P x P symmetric, llr + llr.T; diagonal NaN; NaN for pieces without a model
    means   (P, K, D) adapted means; n (P, K), F (P, K, D) sufficient statistics for re-adaptation
            (NaN means and zero statistics for pieces without a model)
    """
    pieces: pd.DataFrame
    llr: pd.DataFrame
    clr: pd.DataFrame
    means: np.ndarray
    n: np.ndarray
    F: np.ndarray
    warnings: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def save(self, out_dir, stem: str) -> Path:
        """Write <stem>_gmm_pieces.csv, _llr.csv, _clr.csv, _gmm_models.npz and _gmm_settings.json."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(self.pieces, out / f"{stem}_gmm_pieces.csv")
        _write_csv(self.llr, out / f"{stem}_llr.csv", index=True)
        _write_csv(self.clr, out / f"{stem}_clr.csv", index=True)
        np.savez(out / f"{stem}_gmm_models.npz", piece_ids=self.pieces["piece_id"].to_numpy(str),
                 means=self.means.astype(np.float32), n=self.n.astype(np.float32), F=self.F.astype(np.float32))
        info = {"settings": self.settings, "warnings": self.warnings}
        (out / f"{stem}_gmm_settings.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        return out


# ============================================================================ main class

class GmmSpeakerScorer:
    """One MAP-adapted GMM per piece, then LLR of every piece against every model, and CLR."""

    def __init__(self, ubm, columns=FEATURE_COLUMNS, relevance=RELEVANCE, top_c=TOP_C, min_frames=MIN_FRAMES):
        """ubm: a Ubm, or anything load_ubm() accepts. columns: feature columns used (default: drop c0)."""
        self.ubm = ubm if isinstance(ubm, Ubm) else load_ubm(ubm)
        self.columns = columns
        self.relevance = relevance
        self.top_c = top_c
        self.min_frames = min_frames

    def settings(self) -> dict:
        return {"columns": str(self.columns), "relevance": self.relevance, "top_c": self.top_c,
                "min_frames": self.min_frames, "ubm_components": self.ubm.n_components, "ubm_dim": self.ubm.dim}

    def piece_frames(self, mfcc, seg_result, bad=None) -> list[np.ndarray]:
        """Frames of every piece, in the order of the pieces table: selected feature columns only,
        bad and NaN/Inf rows removed. The scoring and the clustering step both take frames from here.

        mfcc        the (T, C) array given to BicSegmenter.segment
        seg_result  its SegmentationResult (or just a pieces DataFrame with frame_start, frame_end)
        bad         optional (T,) mask; default: seg_result.bad. NaN/Inf rows are always left out.
        """
        mfcc = np.asarray(mfcc, dtype=np.float64)
        if mfcc.ndim != 2:
            raise ValueError(f"mfcc must be a 2-D (frames, coefficients) array, got shape {mfcc.shape}")
        x = mfcc[:, self.columns]
        if x.shape[1] != self.ubm.dim:
            raise ValueError(f"{x.shape[1]} feature columns selected ({self.columns}) but the UBM has dimension "
                             f"{self.ubm.dim}: is c0 included on one side only, are deltas appended, or does "
                             f"num_ceps differ?")
        n_rows = len(x)
        if bad is None:
            bad = getattr(seg_result, "bad", None)
        bad = np.zeros(n_rows, dtype=bool) if bad is None else np.asarray(bad, dtype=bool).copy()
        if len(bad) != n_rows:
            raise ValueError(f"{n_rows} MFCC frames but {len(bad)} bad-frame flags")
        bad |= ~np.isfinite(x).all(axis=1)
        pieces_in = getattr(seg_result, "pieces", seg_result)
        out = []
        for p in pieces_in.itertuples(index=False):
            f0, f1 = int(p.frame_start), int(p.frame_end)
            out.append(x[f0:f1][~bad[f0:f1]])
        return out

    def score(self, mfcc, seg_result, bad=None) -> SpeakerScores:
        """Adapt a model per piece and score all pieces against all models.

        mfcc        the (T, C) array given to BicSegmenter.segment
        seg_result  its SegmentationResult (or just a pieces DataFrame with frame_start, frame_end)
        bad         optional (T,) mask; default: seg_result.bad. NaN/Inf rows are always left out.
        """
        ubm = self.ubm
        frames = self.piece_frames(mfcc, seg_result, bad)
        pieces_in = getattr(seg_result, "pieces", seg_result)

        warnings = list(ubm.warnings)
        K, D, P = ubm.n_components, ubm.dim, len(pieces_in)
        means = np.full((P, K, D), np.nan)
        n_stats = np.zeros((P, K))
        F_stats = np.zeros((P, K, D))
        rows = []
        for i, (p, X) in enumerate(zip(pieces_in.itertuples(index=False), frames)):
            row = {"piece_id": p.piece_id, "seg_id": getattr(p, "seg_id", ""),
                   "kind": getattr(p, "kind", "solo"), "start_s": p.start_s,
                   "end_s": p.end_s, "n_frames": len(X), "scored": len(X) >= self.min_frames,
                   "mean_alpha": np.nan, "self_llr": np.nan, "ubm_avg_loglik": np.nan}
            if row["scored"]:
                n_k, F_k, frame_ll = _stats_and_loglik(X, ubm)
                n_stats[i], F_stats[i] = n_k, F_k
                means[i] = adapt_means(n_k, F_k, ubm, self.relevance)
                row["mean_alpha"] = mean_alpha(n_k, self.relevance)
                row["ubm_avg_loglik"] = float(frame_ll.mean())
            rows.append(row)
        table = pd.DataFrame(rows, columns=["piece_id", "seg_id", "kind", "start_s", "end_s", "n_frames",
                                            "scored", "mean_alpha", "self_llr", "ubm_avg_loglik"])

        # LLR of every scored piece's frames against every scored model
        ok = np.flatnonzero(table["scored"].to_numpy(bool)) if P else np.zeros(0, dtype=int)
        L = np.full((P, P), np.nan)
        models = means[ok]
        for i in ok:
            L[i, ok] = llr(frames[i], models, ubm, self.top_c)
        if P:
            table["self_llr"] = np.diag(L).copy()
            np.fill_diagonal(L, np.nan)
        C = L + L.T
        ids = table["piece_id"].tolist()

        # checks (warnings only)
        if len(ok) < P:
            warnings.append(f"{P - len(ok)} of {P} pieces have fewer than {self.min_frames} valid frames: no model")
        if len(ok):
            weak = int((table.loc[ok, "mean_alpha"] < LOW_ALPHA).sum())
            if weak:
                warnings.append(f"{weak} of {len(ok)} models moved little from the UBM (mean_alpha < {LOW_ALPHA}; "
                                f"short pieces): their CLR values carry little information")
            used = np.vstack([frames[i] for i in ok])
            mix_mean = ubm.weights @ ubm.means
            mix_var = ubm.weights @ (ubm.variances + ubm.means ** 2) - mix_mean ** 2
            d_mean = float(np.abs(used.mean(axis=0) - mix_mean).max())
            ratio = used.var(axis=0) / mix_var
            if d_mean > 0.5 or np.any((ratio < 0.5) | (ratio > 2.0)):
                warnings.append(f"features differ from the UBM's training data (largest mean difference {d_mean:.2f}, "
                                f"variance ratio {ratio.min():.2f}..{ratio.max():.2f}): same feature chain and "
                                f"normalisation on both sides?")

        settings = dict(self.settings(), n_pieces=P, n_scored=len(ok),
                        median_ubm_loglik=float(np.nanmedian(table["ubm_avg_loglik"])) if len(ok) else None)
        return SpeakerScores(pieces=table,
                             llr=pd.DataFrame(L, index=ids, columns=ids),
                             clr=pd.DataFrame(C, index=ids, columns=ids),
                             means=means, n=n_stats, F=F_stats, warnings=warnings, settings=settings)
