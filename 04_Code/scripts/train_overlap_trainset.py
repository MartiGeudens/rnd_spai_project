"""Train the overlap detector (diarization/overlap.py) on the training set, D1 and R1 together, and
compare it on the development set with the detectors trained on the tune sessions.

Training recordings: every D1 and R1 recording of the training set whose annotation is usable as
frame labels. Two rules, measured on every recording (training and development) by this script:
  1. the annotation matches the audio: the cross-correlation of the annotated speech with the
     audio's 10 ms energy envelope peaks within LAG_RANGE, as on the development recordings;
  2. interval length: the session's median annotated interval must be at most MAX_MEDIAN_INTERVAL_S
     (the development sessions have 1.4..3.2 s; longer means the speech was annotated in chunks).
Labels: frames with >= 2 reference speakers. Only VAD frames are used, every N-th one (as in
scripts/train_overlap.py). Detector and its settings: diarization/overlap.py, unchanged.

Number of iterations: by default the classifier of diarization/overlap.py (300 iterations at most,
stopped early on a random 10 % of the frames). With --max-iter, the number is chosen on held-out
training sessions instead: the classifier (same settings otherwise) is trained on the other
sessions for up to --max-iter iterations, the average precision on the held-out sessions is
measured every ITER_STEP iterations, and the final model is trained on all sessions with the best
number. (The training sessions share speakers, so the held-out sessions are not speaker-disjoint.)

Saves outputs/models/overlap_full_training/trainset.joblib and trainset.json (recordings used,
excluded and why); the tune-split models stay in outputs/models/overlap/.
Then scores the detections on all development recordings for two detectors:
  - "trainset": the new model;
  - "tune": the current models (loso_<session> for a tune session, all_tune for the others).
Frame precision / recall / F1 over a grid of thresholds, plus average precision of the posterior.
Writes results/overlap_detector.csv and results/overlap_detector.md. A hand-written
"## Observations" section in the .md file is kept when the file is rebuilt.

Usage (from the Code folder, EAR1_DATASET_ROOT pointing at the dataset):
    python scripts/train_overlap_trainset.py
    python scripts/train_overlap_trainset.py --evaluate-only     # reuse trainset.joblib
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the Code folder
from diarization.audio import SAMPLE_RATE, load_audio, load_vad  # noqa: E402
from diarization.features import frame_mask  # noqa: E402
from diarization.overlap import (MODEL_DIR, TRAINSET_MODEL_DIR, detect, detector_features,  # noqa: E402
                                 model_name, posterior,
                                 reference_overlap, save_model, train)
from src.analysis_utils import _set_folders, best_lag, setup_console  # noqa: E402
from src.config import DATASET_ROOT, HOLDOUT_SESSIONS, RESULTS_DIR, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference  # noqa: E402

MODEL = "trainset"
LAG_RANGE = (-0.25, 0.05)          # s, accepted position of the correlation peak (10 ms resolution)
MAX_MEDIAN_INTERVAL_S = 4.5        # s, longer median interval = chunked annotation
ENV_FRAME_S = 0.01
MAX_LAG_S = 40.0
THRESHOLDS = np.round(np.arange(0.10, 0.701, 0.05), 2)
ITER_STEP = 25                     # iterations between two validation measurements
VAL_SEED = 0
OUT_CSV = RESULTS_DIR / "overlap_detector.csv"
OUT_MD = RESULTS_DIR / "overlap_detector.md"
OBSERVATIONS = "## Observations"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsample", type=int, default=4, help="Use every N-th speech frame for training")
    p.add_argument("--workers", type=int, default=6, help="Recordings processed in parallel")
    p.add_argument("--evaluate-only", action="store_true", help="Skip training, reuse the saved model")
    p.add_argument("--max-iter", type=int, help="Choose the number of iterations (up to this) on held-out "
                                                 "training sessions; default: the classifier of overlap.py")
    p.add_argument("--val-sessions", type=int, default=6, help="Held-out training sessions for --max-iter")
    return p.parse_args()


def classifier(n_iter: int) -> HistGradientBoostingClassifier:
    """The classifier of diarization/overlap.train() with a fixed number of iterations (no early stop)."""
    return HistGradientBoostingClassifier(max_iter=n_iter, learning_rate=0.1, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def choose_iterations(keys, xs, ys, max_iter: int, n_val: int) -> tuple[int, list[dict], list[str]]:
    """Train on all but n_val sessions, measure AP and log loss on those every ITER_STEP iterations."""
    sessions = sorted({s for s, _ in keys})
    val = sorted(np.random.default_rng(VAL_SEED).choice(sessions, size=n_val, replace=False).tolist())
    fit_keys = [k for k in keys if k[0] not in val]
    val_keys = [k for k in keys if k[0] in val]
    print(f"Choosing the number of iterations: {len(fit_keys)} recordings to fit, {len(val_keys)} held out "
          f"({', '.join(val)}) ...", flush=True)
    t0 = time.time()
    model = classifier(max_iter).fit(np.vstack([xs[k] for k in fit_keys]), np.concatenate([ys[k] for k in fit_keys]))
    xv = np.vstack([xs[k] for k in val_keys])
    yv = np.concatenate([ys[k] for k in val_keys])
    curve = []
    for i, p in enumerate(model.staged_predict_proba(xv), start=1):
        if i % ITER_STEP == 0 or i == max_iter:
            curve.append({"iterations": i, "val_ap": float(average_precision_score(yv, p[:, 1])),
                          "val_log_loss": float(log_loss(yv, p[:, 1]))})
    best = max(curve, key=lambda r: r["val_ap"])
    print(f"  done in {(time.time() - t0) / 60:.1f} min; best AP {best['val_ap']:.4f} at {best['iterations']} "
          f"iterations (AP at 300: {next(r['val_ap'] for r in curve if r['iterations'] == 300):.4f})", flush=True)
    return best["iterations"], curve, val


def training_sessions() -> list[str]:
    folder = next((f for f in _set_folders(DATASET_ROOT) if f.name == "Training set"), None)
    if folder is None:
        raise SystemExit(f"No 'Training set' folder in {DATASET_ROOT}")
    return sorted(p.name for p in folder.iterdir() if p.is_dir())


# ----------------------------------------------------------------------------- per recording

def label_check(audio: np.ndarray, vad, ref: dict) -> dict:
    """Peak position of the correlation of the audio energy with the annotated speech, and the
    median annotated interval."""
    n = int(round(ENV_FRAME_S * SAMPLE_RATE))
    m = len(audio) // n
    env = 10 * np.log10(np.maximum((audio[: m * n].reshape(m, n).astype(np.float64) ** 2).mean(axis=1), 1e-20))
    act = np.zeros(m)
    for s, e in vad:
        act[max(0, int(np.ceil(s / ENV_FRAME_S - 0.5))): max(0, int(np.ceil(e / ENV_FRAME_S - 0.5)))] = 1.0
    lag, corr, _ = best_lag(env, act, ENV_FRAME_S, MAX_LAG_S)
    lengths = [e - s for ivs in ref.values() for s, e in ivs]
    return {"lag_s": lag, "lag_corr": corr, "median_interval_s": float(np.median(lengths)) if lengths else np.nan}


def prepare_training(job):
    """Features and labels of one training recording (every N-th speech frame) plus its label check."""
    session, track, subsample = job
    audio = load_audio(session, track)
    vad = load_vad(session, track)
    ref = load_reference(track, session)
    x = detector_features(audio, vad)
    speech = frame_mask(vad, len(x))
    y = reference_overlap(ref, len(x))
    idx = np.flatnonzero(speech)[::subsample]
    info = {"session": session, "track": track, "speech_min": speech.sum() / 6000,
            "overlap_share": float(y[speech].mean()) if speech.any() else np.nan, **label_check(audio, vad, ref)}
    return info, x[idx], y[idx]


def evaluate_recording(job):
    """Posteriors of both detectors on one development recording, scored over the threshold grid."""
    session, track = job
    audio = load_audio(session, track)
    vad = load_vad(session, track)
    ref = load_reference(track, session)
    x = detector_features(audio, vad)
    speech = frame_mask(vad, len(x))
    y = reference_overlap(ref, len(x))
    info = {"session": session, "track": track, **label_check(audio, vad, ref)}
    models = {MODEL: joblib.load(TRAINSET_MODEL_DIR / f"{MODEL}.joblib"),
              "tune": joblib.load(MODEL_DIR / f"{model_name(session)}.joblib")}
    rows = []
    for name, model in models.items():
        p = posterior(model, x, speech)
        ap = average_precision_score(y[speech], p[speech]) if y[speech].any() else np.nan
        for thr in THRESHOLDS:
            pred = detect(p, speech, float(thr))
            rows.append({"detector": name, "model_file": MODEL if name == MODEL else model_name(session),
                         "session": session, "track": track, "threshold": float(thr),
                         "speech_frames": int(speech.sum()), "ref_frames": int((y & speech).sum()),
                         "pred_frames": int(pred[speech].sum()), "tp_frames": int((pred & y & speech).sum()),
                         "avg_precision": ap})
    return info, rows


# ----------------------------------------------------------------------------- training

def exclusion_reason(row) -> str:
    reasons = []
    if not LAG_RANGE[0] <= row["lag_s"] <= LAG_RANGE[1]:
        reasons.append("annotation does not match the audio")
    if row["session_median_interval_s"] > MAX_MEDIAN_INTERVAL_S:
        reasons.append(f"annotation in long chunks (median interval {row['session_median_interval_s']:.1f} s)")
    return "; ".join(reasons)


def run_training(args) -> None:
    jobs = [(s, t, args.subsample) for s in training_sessions() for t in TRACK_DEVICES]
    print(f"Training set: {len(jobs)} recordings, features with {args.workers} workers ...", flush=True)
    t0 = time.time()
    infos, xs, ys = [], {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for info, x, y in ex.map(prepare_training, jobs):
            infos.append(info)
            xs[(info["session"], info["track"])] = x
            ys[(info["session"], info["track"])] = y
    t_feat = time.time() - t0
    check = pd.DataFrame(infos)
    check["session_median_interval_s"] = check.groupby("session")["median_interval_s"].transform("max")
    check["excluded"] = check.apply(exclusion_reason, axis=1)
    used = check[check["excluded"] == ""]
    print(f"Features done in {t_feat / 60:.1f} min; {len(used)} of {len(check)} recordings pass the label check",
          flush=True)
    for _, r in check[check["excluded"] != ""].iterrows():
        print(f"  excluded {r['session']} {r['track']}: {r['excluded']}", flush=True)

    keys = list(zip(used["session"], used["track"]))
    selection = None
    if args.max_iter:
        n_iter, curve, val = choose_iterations(keys, xs, ys, args.max_iter, args.val_sessions)
        selection = {"max_iter": args.max_iter, "step": ITER_STEP, "val_sessions": val, "chosen": n_iter,
                     "curve": curve}
    x = np.vstack([xs[k] for k in keys])
    y = np.concatenate([ys[k] for k in keys])
    del xs, ys
    print(f"Training on {len(y)} frames ({y.mean():.3f} overlap) ...", flush=True)
    t1 = time.time()
    model = classifier(selection["chosen"]).fit(x, y) if selection else train(x, y)
    t_fit = time.time() - t1
    save_model(model, MODEL)
    info = {"model": f"{MODEL}.joblib", "trained_at": datetime.now().isoformat(timespec="seconds"),
            "subsample": args.subsample, "frames": int(len(y)), "overlap_share_of_frames": float(y.mean()),
            "n_iter": int(model.n_iter_), "feature_minutes": round(t_feat / 60, 2), "fit_minutes": round(t_fit / 60, 2),
            "lag_range_s": list(LAG_RANGE), "max_median_interval_s": MAX_MEDIAN_INTERVAL_S,
            "iteration_selection": selection, "recordings": check.round(3).to_dict(orient="records")}
    (TRAINSET_MODEL_DIR / f"{MODEL}.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    print(f"Saved {MODEL}.joblib ({model.n_iter_} iterations, fit {t_fit / 60:.1f} min)", flush=True)


# ----------------------------------------------------------------------------- evaluation

def scores(df: pd.DataFrame) -> pd.DataFrame:
    g = df.copy()
    g["precision"] = g["tp_frames"] / g["pred_frames"].clip(lower=1)
    g["recall"] = g["tp_frames"] / g["ref_frames"].clip(lower=1)
    g["f1"] = 2 * g["precision"] * g["recall"] / (g["precision"] + g["recall"]).clip(lower=1e-9)
    g["overlap_share"] = g["ref_frames"] / g["speech_frames"]
    g["detected_share"] = g["pred_frames"] / g["speech_frames"]
    return g


def pooled(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["detector", "split", "track", "threshold"]
    s = df.groupby(keys, as_index=False)[["speech_frames", "ref_frames", "pred_frames", "tp_frames"]].sum()
    return scores(s)


def run_evaluation(args) -> pd.DataFrame:
    jobs = [(s, t) for s in list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS) for t in TRACK_DEVICES]
    print(f"Evaluating on {len(jobs)} development recordings ...", flush=True)
    infos, rows = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for info, r in ex.map(evaluate_recording, jobs):
            infos.append(info)
            rows += r
    df = pd.DataFrame(rows)
    df["split"] = np.where(df["session"].isin(TUNE_SESSIONS), "tune", "holdout")
    df = scores(df)
    df.to_csv(OUT_CSV, index=False, float_format="%.4f")
    print(f"Wrote {OUT_CSV}", flush=True)
    return df, pd.DataFrame(infos)


def fmt(v, d=2):
    return "–" if pd.isna(v) else f"{v:.{d}f}"


def iteration_text(info: dict) -> str:
    sel = info.get("iteration_selection")
    times = f"features {info['feature_minutes']:.1f} min, final fit {info['fit_minutes']:.1f} min."
    if not sel:
        return f"- Classifier stopped after {info['n_iter']} iterations; {times}"
    curve = {r["iterations"]: r for r in sel["curve"]}
    marks = sorted({100, 200, 300, 500, 750, sel["chosen"], sel["max_iter"]} & set(curve))
    points = ", ".join(f"{i}: {curve[i]['val_ap']:.3f}" for i in marks)
    return (f"- Iterations: {sel['chosen']}, chosen on {len(sel['val_sessions'])} held-out training sessions "
            f"({', '.join(sel['val_sessions'])}) by average precision, searched up to {sel['max_iter']} "
            f"(AP by iterations: {points}). The held-out sessions share speakers with the rest of the training "
            f"set. Other classifier settings as in `diarization/overlap.py`; {times}")


def build_report(df: pd.DataFrame, dev_check: pd.DataFrame) -> None:
    observations = f"{OBSERVATIONS}\n\n(added after review)\n"
    if OUT_MD.is_file():
        old = OUT_MD.read_text(encoding="utf-8")
        if OBSERVATIONS in old:
            observations = old[old.index(OBSERVATIONS):]
    info = json.loads((TRAINSET_MODEL_DIR / f"{MODEL}.json").read_text(encoding="utf-8"))
    rec = pd.DataFrame(info["recordings"])
    rec["excluded"] = rec.apply(exclusion_reason, axis=1)
    used, excl = rec[rec["excluded"] == ""], rec[rec["excluded"] != ""]
    pool = pooled(df)
    per_rec = df.drop_duplicates(["detector", "session", "track"]).dropna(subset=["avg_precision"])
    ap = (per_rec.groupby(["detector", "split", "track"])[["avg_precision", "speech_frames"]]
          .apply(lambda g: np.average(g["avg_precision"], weights=g["speech_frames"]))
          .rename("ap").reset_index())

    L = ["# Overlap detector trained on the training set", "",
         f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/train_overlap_trainset.py`.", "",
         "## What is measured", "",
         "- **Detectors.** `trainset`: the detector of `diarization/overlap.py` (same features, classifier and "
         "settings) trained on the training set, one model for all development recordings. `tune`: the current "
         "models trained on the tune sessions (`loso_<session>` for a tune session, `all_tune` for the hold-out "
         "sessions).",
         "- **Frame scores** on the speech frames (oracle VAD) of each recording, after the detector's median "
         "filter, threshold and minimum length: precision (share of detected frames that are reference overlap), "
         "recall (share of reference overlap detected) and F1. Reference overlap = two or more reference "
         "speakers. Pooled rows sum the frames of all recordings of the group.",
         "- **AP** (average precision) scores the raw posterior over all thresholds at once (1 = perfect ranking; "
         "a detector that guesses scores the overlap share). Pooled AP is the speech-weighted mean over recordings.",
         "", "## Training data", "",
         f"- {len(used)} of {len(rec)} training recordings ({(used['track'] == 'D1').sum()} D1, "
         f"{(used['track'] == 'R1').sum()} R1), {used['speech_min'].sum() / 60:.1f} h of speech; every "
         f"{info['subsample']}th speech frame: {info['frames']:,} frames, {100 * info['overlap_share_of_frames']:.1f} % "
         "of them overlap.",
         iteration_text(info),
         f"- Label check, rule 1 (the annotation matches the audio): the cross-correlation of the annotated speech "
         f"with the audio's 10 ms energy envelope must peak within {info['lag_range_s'][0]:+.2f}.."
         f"{info['lag_range_s'][1]:+.2f} s. On the development recordings it peaks within "
         f"{dev_check['lag_s'].min():+.2f}..{dev_check['lag_s'].max():+.2f} s; on the training recordings that "
         f"pass, within {used['lag_s'].min():+.2f}..{used['lag_s'].max():+.2f} s.",
         f"- Rule 2: the session's median annotated interval must be at most {info['max_median_interval_s']:.1f} s "
         f"(development sessions {dev_check['median_interval_s'].min():.1f}..{dev_check['median_interval_s'].max():.1f} s).",
         "", "Excluded recordings:", "",
         "| Session | Track | Median interval (s) | Overlap share | Reason |", "|---|---|---|---|---|"]
    for _, r in excl.sort_values(["session", "track"]).iterrows():
        L.append(f"| {r['session']} | {r['track']} | {r['median_interval_s']:.1f} | {r['overlap_share']:.2f} | "
                 f"{r['excluded']} |")

    L += ["", "## Pooled scores at threshold 0.5", "",
          "| Split | Track | Detector | Overlap share | Detected share | Precision | Recall | F1 | AP |",
          "|---|---|---|---|---|---|---|---|---|"]
    for split in ("tune", "holdout"):
        for track in TRACK_DEVICES:
            for det in ("tune", MODEL):
                r = pool[(pool["split"] == split) & (pool["track"] == track) & (pool["detector"] == det)
                         & (pool["threshold"] == 0.5)].iloc[0]
                a = ap[(ap["split"] == split) & (ap["track"] == track) & (ap["detector"] == det)]["ap"].iloc[0]
                L.append(f"| {split} | {track} | {det} | {fmt(r['overlap_share'])} | {fmt(r['detected_share'])} | "
                         f"{fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(a)} |")

    for split in ("tune", "holdout"):
        L += ["", f"## Threshold sweep, pooled {split} sessions", "",
              "Precision / recall / F1 per threshold.", "",
              "| Threshold | D1 tune | D1 trainset | R1 tune | R1 trainset |", "|---|---|---|---|---|"]
        for thr in THRESHOLDS:
            cells = []
            for track in TRACK_DEVICES:
                for det in ("tune", MODEL):
                    r = pool[(pool["split"] == split) & (pool["track"] == track) & (pool["detector"] == det)
                             & (pool["threshold"] == thr)].iloc[0]
                    cells.append(f"{fmt(r['precision'])} / {fmt(r['recall'])} / {fmt(r['f1'])}")
            L.append(f"| {thr:.2f} | " + " | ".join(cells) + " |")

    L += ["", "## Per recording at threshold 0.5", "",
          "| Session | Split | Track | Overlap share | Detector | Detected share | Precision | Recall | F1 | AP |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    at = df[df["threshold"] == 0.5]
    for session in list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS):
        for track in TRACK_DEVICES:
            for det in ("tune", MODEL):
                r = at[(at["session"] == session) & (at["track"] == track) & (at["detector"] == det)].iloc[0]
                L.append(f"| {session} | {r['split']} | {track} | {fmt(r['overlap_share'])} | {det} | "
                         f"{fmt(r['detected_share'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | "
                         f"{fmt(r['avg_precision'])} |")
    L += ["", observations.rstrip(), ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {OUT_MD}", flush=True)


def main():
    setup_console()
    args = parse_args()
    t0 = time.time()
    if not args.evaluate_only:
        run_training(args)
    df, dev_check = run_evaluation(args)
    build_report(df, dev_check)
    print(f"Done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
