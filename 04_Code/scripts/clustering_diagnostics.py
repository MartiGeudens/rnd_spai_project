"""Clustering diagnostics from the saved main.py outputs (no audio is processed again).

For every recording (session, track) and every B2 variant folder under
outputs/pipeline/<session>/<track>/b2/<variant>/, this measures how well the clustering tells the
speakers apart. It looks at the labelled solo pieces only; the separated overlap regions and the gap
stretches are left out:

  speakers      speakers found by the clustering; the number the stop threshold theta alone would
                give; reference speakers (all of them, and those with more than 1 s inside the
                labelled solo pieces); share of the speech held by the two most active speakers
  solo DER      DER of the clustering labels on the labelled solo pieces only, its miss part (reference
                overlap the detector did not find, still inside the pieces) and confusion part, and the
                DER of "one speaker for everything" on the same speech (the floor)
  purity        cluster purity: share of each cluster's time that belongs to its main reference
                speaker; speaker coverage: share of each reference speaker's time that lies in
                that speaker's main cluster. Both weighted by time.
  piece purity  share of the BIC pieces' speech time that belongs to each piece's main speaker
  EER           equal error rate of same / different speaker decisions on all pairs of scored solo
                pieces, with the CLR the clustering uses and with a simple baseline (cosine of the
                pieces' mean MFCCs c1..c19); also on the seed pieces only (>= 2 s, the ones merged)
  GMM           median mean_alpha (how far the piece models moved from the UBM) and median UBM
                log-likelihood per frame

A piece's reference speaker is the one who talks most inside it. Cluster labels are the
clustering's own (spk1..spkK); the DER pairs them one to one with reference speakers.

Writes results/clustering_diagnostics.csv (one row per recording and variant) and
results/clustering_diagnostics.md (pooled per session group, track and variant, then per recording).
A hand-written "## Observations" section in the .md file is kept when the file is rebuilt.

Usage (from the Code folder):
    python scripts/clustering_diagnostics.py
    python scripts/clustering_diagnostics.py --variants V0 V2 V3 V4 --tracks D1
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.analysis_utils import der, merge, setup_console  # noqa: E402
from src.config import HOLDOUT_SESSIONS, OUTPUTS_DIR, RESULTS_DIR, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference  # noqa: E402

PIPELINE_DIR = OUTPUTS_DIR / "pipeline"
OUT_CSV = RESULTS_DIR / "clustering_diagnostics.csv"
OUT_MD = RESULTS_DIR / "clustering_diagnostics.md"
FEATURE_COLUMNS = slice(1, 20)   # c1..c19, the columns the GMM scoring uses
MIN_SOLO_S = 1.0                 # a reference speaker counts as present in the solo speech above this
OBSERVATIONS = "## Observations"
REQUIRED_FILES = ("recording_ahc_pieces.csv", "recording_ahc_settings.json", "recording_bic_pieces.csv",
                  "recording_gmm_pieces.csv", "recording_clr.csv")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline-dir", type=Path, default=PIPELINE_DIR, help="main.py output root")
    p.add_argument("--sessions", nargs="+", default=list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS))
    p.add_argument("--tracks", nargs="+", choices=TRACK_DEVICES, default=list(TRACK_DEVICES))
    p.add_argument("--variants", nargs="+", help="B2 variant folders (default: every folder found)")
    p.add_argument("--out-csv", type=Path, default=OUT_CSV)
    p.add_argument("--out-md", type=Path, default=OUT_MD)
    return p.parse_args()


# ============================================================================ helpers

def group_of(session: str) -> str:
    return "tune" if session in TUNE_SESSIONS else "holdout" if session in HOLDOUT_SESSIONS else "other"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return Path(path).name


def speaker_seconds(starts, ends, ref: dict, names: list[str]) -> np.ndarray:
    """(n_pieces, n_speakers): seconds each reference speaker talks inside each piece."""
    s = np.asarray(starts, dtype=float)[:, None]
    e = np.asarray(ends, dtype=float)[:, None]
    out = np.zeros((len(s), len(names)))
    for j, name in enumerate(names):
        iv = np.asarray(ref[name], dtype=float).reshape(-1, 2)
        if len(iv):
            out[:, j] = np.clip(np.minimum(e, iv[:, 1]) - np.maximum(s, iv[:, 0]), 0.0, None).sum(axis=1)
    return out


def intersect(a, b) -> list[tuple[float, float]]:
    """Parts of the intervals in a that lie inside the intervals in b."""
    a, b = merge(a), merge(b)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def eer(scores, same) -> float:
    """Equal error rate: higher score = more likely the same speaker."""
    s, y = np.asarray(scores, dtype=float), np.asarray(same, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.all() or not y.any():
        return float("nan")
    ys = y[np.argsort(-s, kind="stable")]
    frr = 1 - np.cumsum(ys) / y.sum()          # same-speaker pairs rejected
    far = np.cumsum(~ys) / (~y).sum()          # different-speaker pairs accepted
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2)


def pair_eers(clr: np.ndarray, means: np.ndarray, labels: np.ndarray) -> dict:
    """Pairs of pieces with a known reference speaker: counts and EER of CLR and of the cosine baseline."""
    n = len(labels)
    if n < 2:
        return {"pairs": 0, "same_pairs": 0, "eer_clr": float("nan"), "eer_cosine": float("nan")}
    iu, ju = np.triu_indices(n, k=1)
    known = (labels[iu] != "") & (labels[ju] != "")
    iu, ju = iu[known], ju[known]
    same = labels[iu] == labels[ju]
    unit = means / (np.linalg.norm(means, axis=1, keepdims=True) + 1e-12)
    cosine = (unit @ unit.T)[iu, ju]
    return {"pairs": int(len(same)), "same_pairs": int(same.sum()),
            "eer_clr": eer(clr[iu, ju], same), "eer_cosine": eer(cosine, same)}


# ============================================================================ one recording, one variant

def diagnose(vdir: Path, session: str, track: str, ref: dict, mfcc: np.ndarray) -> dict:
    names = sorted(ref)
    ahc = pd.read_csv(vdir / "recording_ahc_pieces.csv", dtype={"speaker": str}).fillna({"speaker": ""})
    ahc_set = read_json(vdir / "recording_ahc_settings.json").get("settings", {})
    cand_set = read_json(vdir / f"{session}_{track}_candidates_settings.json").get("settings", {})
    bic = pd.read_csv(vdir / "recording_bic_pieces.csv")
    gmm = pd.read_csv(vdir / "recording_gmm_pieces.csv")

    row = {"session": session, "track": track, "group": group_of(session), "variant": vdir.name,
           "bic_lambda": cand_set.get("bic_lambda"), "method": ahc_set.get("method"),
           "theta": ahc_set.get("theta"), "theta_mode": ahc_set.get("theta_mode", "absolute"),
           "threshold": ahc_set.get("threshold", ahc_set.get("theta")),
           "k_min": ahc_set.get("k_min"), "k_max": ahc_set.get("k_max"),
           "stream_mode": cand_set.get("stream_mode"),
           "k_found": ahc_set.get("k"), "k_theta": ahc_set.get("k_theta")}

    # reference speakers
    talk = np.array([sum(e - s for s, e in ref[k]) for k in names])
    row["ref_speakers"] = len(names)
    row["top2_share"] = float(np.sort(talk)[::-1][:2].sum() / talk.sum()) if talk.sum() else float("nan")

    # clustering labels on the solo pieces
    solo = ahc[(ahc["kind"] == "solo") & (ahc["speaker"] != "")]
    sec = speaker_seconds(solo["start_s"], solo["end_s"], ref, names)
    clusters = sorted(solo["speaker"].unique())
    cm = np.array([sec[(solo["speaker"] == c).to_numpy()].sum(axis=0) for c in clusters]).reshape(-1, len(names))
    total = cm.sum()
    row["labelled_solo_s"] = round(float(total), 1)
    row["ref_speakers_in_solo"] = int((cm.sum(axis=0) > MIN_SOLO_S).sum())
    row["purity_num_s"] = float(cm.max(axis=1).sum()) if total else 0.0
    row["coverage_num_s"] = float(cm.max(axis=0).sum()) if total else 0.0
    row["cluster_purity"] = row["purity_num_s"] / total if total else float("nan")
    row["speaker_coverage"] = row["coverage_num_s"] / total if total else float("nan")

    cover = merge(zip(solo["start_s"], solo["end_s"]))
    ref_in = {k: intersect(ref[k], cover) for k in names}
    hyp: dict[str, list] = {}
    for r in solo.itertuples(index=False):
        hyp.setdefault(r.speaker, []).append((r.start_s, r.end_s))
    d = der(ref_in, hyp)
    floor = der(ref_in, {"one": cover})
    row["solo_total_s"] = d["total_s"]
    row["solo_err_s"] = d["miss_s"] + d["fa_s"] + d["conf_s"]
    row["solo_miss_s"] = d["miss_s"]
    row["solo_conf_s"] = d["conf_s"]
    row["floor_err_s"] = floor["miss_s"] + floor["fa_s"] + floor["conf_s"]
    pct = (lambda x: 100.0 * x / d["total_s"]) if d["total_s"] else (lambda x: float("nan"))
    row["solo_der"] = pct(row["solo_err_s"])
    row["solo_miss"] = pct(row["solo_miss_s"])
    row["solo_confusion"] = pct(row["solo_conf_s"])
    row["solo_floor_der"] = pct(row["floor_err_s"])

    # BIC pieces
    psec = speaker_seconds(bic["start_s"], bic["end_s"], ref, names)
    row["piece_purity"] = float(psec.max(axis=1).sum() / psec.sum()) if psec.sum() else float("nan")

    # speaker scores: CLR and the cosine baseline on scored solo pieces
    scored = gmm[(gmm["kind"] == "solo") & gmm["scored"].astype(str).str.lower().eq("true")]
    ids = scored["piece_id"].to_numpy()
    ssec = speaker_seconds(scored["start_s"], scored["end_s"], ref, names)
    labels = np.where(ssec.sum(axis=1) > 0, np.asarray(names, dtype=object)[ssec.argmax(axis=1)], "").astype(str)
    clr_all = pd.read_csv(vdir / "recording_clr.csv", index_col=0)
    clr = clr_all.reindex(index=ids, columns=ids).to_numpy(dtype=float)
    clr = np.where(np.isnan(clr), clr.T, clr)
    frames = bic.set_index("piece_id").loc[ids, ["frame_start", "frame_end"]].to_numpy(dtype=int)
    x = mfcc[:, FEATURE_COLUMNS]
    means = np.array([x[a:b].mean(axis=0) for a, b in frames]).reshape(-1, x.shape[1])
    all_pairs = pair_eers(clr, means, labels)
    seeds = set(ahc.loc[(ahc["kind"] == "solo") & (ahc["role"] == "seed"), "piece_id"])
    m = np.isin(ids, list(seeds))
    seed_pairs = pair_eers(clr[np.ix_(m, m)], means[m], labels[m])
    row.update({"pairs": all_pairs["pairs"], "same_pairs": all_pairs["same_pairs"],
                "eer_clr": all_pairs["eer_clr"], "eer_cosine": all_pairs["eer_cosine"],
                "seed_pairs": seed_pairs["pairs"], "eer_clr_seeds": seed_pairs["eer_clr"],
                "eer_cosine_seeds": seed_pairs["eer_cosine"]})

    row["median_mean_alpha"] = float(scored["mean_alpha"].median())
    row["median_ubm_loglik"] = float(scored["ubm_avg_loglik"].median())
    return row


# ============================================================================ report

def fmt(x, digits=1) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{digits}f}"


def table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    session_rank = {s: i for i, s in enumerate(list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS))}
    return df.assign(_g=df["group"].map({"tune": 0, "holdout": 1}).fillna(2),
                     _s=df["session"].map(session_rank).fillna(99)) \
             .sort_values(["track", "_g", "variant", "_s"]).drop(columns=["_g", "_s"])


def pooled_section(df: pd.DataFrame) -> str:
    rows = []
    for (track, group, variant), g in ordered(df).groupby(["track", "group", "variant"], sort=False):
        tot = g["solo_total_s"].sum()
        lab = g["labelled_solo_s"].sum()
        rows.append([track, group, variant, len(g),
                     ",".join(str(int(k)) for k in g["k_found"]) + " / " + ",".join(str(int(k)) for k in g["ref_speakers"]),
                     fmt(100 * g["solo_err_s"].sum() / tot), fmt(100 * g["solo_miss_s"].sum() / tot),
                     fmt(100 * g["solo_conf_s"].sum() / tot), fmt(100 * g["floor_err_s"].sum() / tot),
                     fmt(g["purity_num_s"].sum() / lab, 3), fmt(g["coverage_num_s"].sum() / lab, 3),
                     fmt(g["eer_clr"].mean(), 3), fmt(g["eer_cosine"].mean(), 3),
                     fmt(g["eer_clr_seeds"].mean(), 3)])
    return "\n".join([
        "## Pooled per session group", "",
        "Solo DER, confusion and floor: summed over the recordings. Purity and coverage: weighted by labelled "
        "solo time. EER: mean over the recordings.", "",
        table(["Track", "Sessions", "Variant", "Recordings", "Speakers found / reference", "Solo DER %", "Miss %",
               "Confusion %", "One-speaker floor %", "Cluster purity", "Speaker coverage", "EER CLR",
               "EER cosine", "EER CLR, seeds"], rows)])


def recording_sections(df: pd.DataFrame) -> str:
    d = ordered(df)
    clu = [[r.session, r.track, r.variant, f"{int(r.k_found)} ({fmt(r.k_theta, 0)}) / {int(r.ref_speakers)}",
            int(r.ref_speakers_in_solo), fmt(100 * r.top2_share, 0), fmt(r.labelled_solo_s, 0), fmt(r.solo_der),
            fmt(r.solo_miss), fmt(r.solo_confusion), fmt(r.solo_floor_der), fmt(r.cluster_purity, 3),
            fmt(r.speaker_coverage, 3)]
           for r in d.itertuples(index=False)]
    sco = [[r.session, r.track, r.variant, fmt(r.piece_purity, 3), f"{r.pairs} ({r.same_pairs})", fmt(r.eer_clr, 3),
            fmt(r.eer_cosine, 3), r.seed_pairs, fmt(r.eer_clr_seeds, 3), fmt(r.eer_cosine_seeds, 3),
            fmt(r.median_mean_alpha, 3), fmt(r.median_ubm_loglik, 2)]
           for r in d.itertuples(index=False)]
    return "\n".join([
        "## Per recording: clustering", "",
        "Speakers: found by the clustering (θ alone) / in the reference. In solo: reference speakers with more "
        f"than {MIN_SOLO_S:g} s inside the labelled solo pieces. Top 2: share of the reference speech held by the "
        "two most active speakers.", "",
        table(["Session", "Track", "Variant", "Speakers", "In solo", "Top 2 (%)", "Solo time (s)", "Solo DER %",
               "Miss %", "Confusion %", "Floor %", "Purity", "Coverage"], clu), "",
        "## Per recording: pieces and speaker scores", "",
        "Pairs: scored solo pieces with a known main speaker (same-speaker pairs in brackets). Seeds: pieces of "
        "at least 2 s, the ones the clustering merges. Median α: how far the piece models moved from the UBM "
        "(0 = not at all, 1 = fully). UBM log-lik: mean UBM log-likelihood per frame (higher = the features "
        "look more like the UBM's training data).", "",
        table(["Session", "Track", "Variant", "Piece purity", "Pairs (same)", "EER CLR", "EER cosine",
               "Seed pairs", "EER CLR, seeds", "EER cosine, seeds", "Median α", "UBM log-lik"], sco)])


def build_report(df: pd.DataFrame, out: Path, pipeline_dir: Path) -> None:
    observations = f"{OBSERVATIONS}\n\n(added after review)\n"
    if out.is_file():
        old = out.read_text(encoding="utf-8")
        if OBSERVATIONS in old:
            observations = old[old.index(OBSERVATIONS):]
    variants = ", ".join(sorted(df["variant"].unique()))
    text = "\n".join([
        "# Clustering diagnostics", "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/clustering_diagnostics.py` from the "
        f"saved outputs in `{relative(pipeline_dir)}` (variants {variants}).", "",
        "## What is measured", "",
        "Everything is measured on the **solo speech only**: the pieces outside the detected overlap regions that "
        "got a clustering label. The separated overlap regions and the gap stretches are left out, so the numbers "
        "show how well the clustering separates the speakers.", "",
        "- **Solo DER**: DER of the clustering labels on the labelled solo pieces, against the reference on the "
        "same stretches. **Miss**: reference overlap that the detector did not find and that is still inside the "
        "solo pieces (one label where two people talk). It is the same for every labelling of the same pieces, "
        "including the floor. **Confusion** is the clustering error. **Floor**: the DER of one label for all of "
        "that speech; floor minus miss is the confusion of one label.",
        "- **Cluster purity**: share of each cluster's time that belongs to its main reference speaker (1 = no "
        "cluster mixes speakers). **Speaker coverage**: share of each reference speaker's time that lies in that "
        "speaker's main cluster (1 = no speaker is split).",
        "- **Piece purity**: the same as cluster purity, for the BIC pieces.",
        "- **EER**: equal error rate when every pair of scored solo pieces is called same or different speaker by "
        "a threshold on a score; 0.5 = no better than chance. *CLR* is the score the clustering uses. *Cosine* is "
        "a simple baseline: cosine similarity of the two pieces' mean MFCCs c1..c19. *Seeds*: pieces of at "
        "least 2 s only, the ones the clustering merges.",
        "- A piece's reference speaker is the one who talks most inside it.", "",
        pooled_section(df), "",
        recording_sections(df), "",
        observations.rstrip() + "\n"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


# ============================================================================ main

def main():
    setup_console()
    args = parse_args()
    rows = []
    for session in args.sessions:
        for track in args.tracks:
            b2 = args.pipeline_dir / session / track / "b2"
            mfcc_path = b2 / "features" / "recording_mfcc.npy"
            if not mfcc_path.is_file():
                print(f"{session} {track}: no saved B2 features, skipped")
                continue
            variants = args.variants or sorted(p.name for p in b2.iterdir() if p.is_dir() and p.name != "features")
            ref = {k: merge(v) for k, v in load_reference(track, session).items() if v}
            mfcc = np.load(mfcc_path)
            for variant in variants:
                vdir = b2 / variant
                missing = [f for f in REQUIRED_FILES if not (vdir / f).is_file()]
                if missing:
                    print(f"{session} {track} {variant}: missing {', '.join(missing)}, skipped")
                    continue
                r = diagnose(vdir, session, track, ref, mfcc)
                rows.append(r)
                print(f"{session} {track} {variant}: K {r['k_found']} / {r['ref_speakers']}, solo DER "
                      f"{r['solo_der']:.1f} % (floor {r['solo_floor_der']:.1f} %), purity {r['cluster_purity']:.3f}, "
                      f"coverage {r['speaker_coverage']:.3f}, EER CLR {r['eer_clr']:.3f} / cosine "
                      f"{r['eer_cosine']:.3f}", flush=True)
    if not rows:
        raise SystemExit("Nothing to diagnose: no saved B2 outputs found.")
    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False, float_format="%.4f")
    build_report(df, args.out_md, args.pipeline_dir)
    print(f"\n{len(df)} row(s): {relative(args.out_csv)}, {relative(args.out_md)}")


if __name__ == "__main__":
    main()
