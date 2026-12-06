"""How well BIC finds changes inside the solo speech of the default system: all 7 development sessions, D1 and R1.

Section 3.2 of the testing report measured BIC on one recording (20260923-2 D1) without overlap detection,
so BIC saw all the speech, overlap included. In the system BIC runs after the overlap detector, on the
solo segments (oracle VAD minus the detected overlap). This script measures it there, from the saved
default runs (V6, trainset detector at 0.5); nothing is re-run.

Definitions (the same as in scripts/pipeline_check/run_pipeline_check.py and bic_lambda_sweep.py):
  change      a time inside a solo segment where the set of active reference speakers changes, with
              speech on both sides
  turn        a change with exactly one speaker before and exactly one other speaker after
  boundary    a BIC cut inside a segment (the start of every piece but the first)
  recall      share of the changes with a boundary within +-0.375 s (half a window hop)
  precision   share of the boundaries with a change within +-0.375 s
  AUC         probability that a window pair with a change within +-0.375 s of its split point has a
              larger BIC statistic (glr / penalty, the lambda at which the pair stops being a boundary)
              than a pair without one; 0.5 = chance, 1 = perfect
  purity      speaker time of the main reference speaker of each piece / all speaker time in the pieces,
              pooled; "no BIC" uses the uncut solo segments (those long enough for a window) as pieces

The reference is the scoring reference (src.evaluation.load_reference). Nothing is chosen from these
numbers; they describe the system.

Writes results/bic_in_pipeline.csv: one row per recording, plus pooled rows per group and track, per
group, and over all 14 recordings (AUC there: median over the recordings, and over all pairs pooled).

Usage (from the Code folder):
    python scripts/bic_in_pipeline_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts" / "pipeline_check"))
from bic_lambda_sweep import auc  # noqa: E402
from run_pipeline_check import TOL, bic_metrics, overlap_time  # noqa: E402
from src.analysis_utils import setup_console  # noqa: E402
from src.config import HOLDOUT_SESSIONS, OUTPUTS_DIR, RESULTS_DIR, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference  # noqa: E402

PIPELINE_DIR = OUTPUTS_DIR / "pipeline_ovl_trainset_t050"
VARIANT = "V6"
TRACKS = ("D1", "R1")
OUT_CSV = RESULTS_DIR / "bic_in_pipeline.csv"


def active(ref: dict, s: float, e: float) -> set:
    return {k for k, v in ref.items() if overlap_time(v, s, e) > 0}


def boundaries(pieces: pd.DataFrame) -> list[float]:
    out = []
    for _, g in pieces.groupby("seg_id"):
        out += g.sort_values("start_s")["start_s"].tolist()[1:]
    return out


def measure(session: str, track: str) -> tuple[dict, pd.DataFrame]:
    d = PIPELINE_DIR / session / track / "b2" / VARIANT
    pieces = pd.read_csv(d / "recording_bic_pieces.csv")
    segs = pd.read_csv(d / "recording_bic_segments.csv")
    pairs = pd.read_csv(d / "recording_bic_pairs.csv")
    ref = {k: v for k, v in load_reference(track, session).items() if v}
    solo = list(zip(segs["start_s"], segs["end_s"]))

    m, _ = bic_metrics(SimpleNamespace(pieces=pieces), ref, solo)
    m0, _ = bic_metrics(SimpleNamespace(pieces=segs[segs["status"] == "ok"]), ref, solo)
    changes = np.asarray(m["changes"], float)
    turns = [b for b in changes if len(active(ref, b - 0.02, b)) == 1 and len(active(ref, b, b + 0.02)) == 1]
    cuts = boundaries(pieces)

    p = pairs.dropna(subset=["glr", "penalty"]).copy()
    p["stat"] = p["glr"] / p["penalty"]
    p["at_change"] = [bool(len(changes)) and bool(np.any(np.abs(changes - s) <= TOL)) for s in p["split_s"]]

    length = pieces["end_s"] - pieces["start_s"]
    row = {
        "session": session, "track": track,
        "group": "tune" if session in TUNE_SESSIONS else "hold-out",
        "solo_s": float((segs["end_s"] - segs["start_s"]).sum()),
        "pieces": len(pieces), "piece_s": float(length.sum()), "pieces_ge2s_s": float(length[length >= 2.0].sum()),
        "median_piece_s": float(length.median()),
        "changes": len(changes), "changes_found": int(round(m["recall"] * len(changes))) if len(changes) else 0,
        "turns": len(turns), "turns_found": sum(any(abs(c - b) <= TOL for c in cuts) for b in turns),
        "boundaries": len(cuts), "boundaries_at_change": int(round(m["precision"] * len(cuts))) if cuts else 0,
        "purity": m["purity"], "purity_no_bic": m0["purity"],
        "auc": auc(p.loc[p["at_change"], "stat"], p.loc[~p["at_change"], "stat"]),
    }
    p["session"], p["track"], p["group"] = session, track, row["group"]
    return row, p


def pooled(rows: pd.DataFrame, pairs: pd.DataFrame, group: str, track: str) -> dict:
    w = rows["piece_s"]
    return {
        "session": "pooled", "track": track, "group": group, "recordings": len(rows),
        "solo_s": rows["solo_s"].sum(), "pieces": rows["pieces"].sum(), "piece_s": w.sum(),
        "pieces_ge2s_s": rows["pieces_ge2s_s"].sum(), "median_piece_s": float(rows["median_piece_s"].median()),
        "changes": rows["changes"].sum(), "changes_found": rows["changes_found"].sum(),
        "turns": rows["turns"].sum(), "turns_found": rows["turns_found"].sum(),
        "boundaries": rows["boundaries"].sum(), "boundaries_at_change": rows["boundaries_at_change"].sum(),
        "purity": float(np.average(rows["purity"], weights=w)),
        "purity_no_bic": float(np.average(rows["purity_no_bic"], weights=w)),
        "auc": float(rows["auc"].median()),
        "auc_pairs_pooled": auc(pairs.loc[pairs["at_change"], "stat"], pairs.loc[~pairs["at_change"], "stat"]),
    }


def main() -> None:
    setup_console()
    rows, pairs = [], []
    for session in TUNE_SESSIONS + HOLDOUT_SESSIONS:
        for track in TRACKS:
            r, p = measure(session, track)
            rows.append(r)
            pairs.append(p)
    df = pd.DataFrame(rows)
    pp = pd.concat(pairs, ignore_index=True)

    out = []
    for group in ("tune", "hold-out"):
        for track in TRACKS:
            sel = (df["group"] == group) & (df["track"] == track)
            out.append(pooled(df[sel], pp[(pp["group"] == group) & (pp["track"] == track)], group, track))
        out.append(pooled(df[df["group"] == group], pp[pp["group"] == group], group, "both"))
    out.append(pooled(df, pp, "all", "both"))
    pool = pd.DataFrame(out)
    for t in (df, pool):
        t["recall"] = t["changes_found"] / t["changes"].replace(0, np.nan)
        t["precision"] = t["boundaries_at_change"] / t["boundaries"].replace(0, np.nan)
        t["share_time_pieces_ge2s"] = t["pieces_ge2s_s"] / t["piece_s"]
    result = pd.concat([df.assign(recordings=1), pool], ignore_index=True)
    cols = ["group", "track", "session", "recordings", "solo_s", "pieces", "median_piece_s", "share_time_pieces_ge2s",
            "changes", "changes_found", "recall", "turns", "turns_found", "boundaries", "boundaries_at_change",
            "precision", "auc", "auc_pairs_pooled", "purity", "purity_no_bic"]
    result = result[cols]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result.round(4).to_csv(OUT_CSV, index=False)

    pd.set_option("display.width", 250)
    show = ["group", "track", "session", "pieces", "median_piece_s", "changes", "turns", "recall", "precision",
            "auc", "purity", "purity_no_bic"]
    print(result[show].round(3).to_string(index=False))
    print(f"\nWritten: {OUT_CSV}")


if __name__ == "__main__":
    main()
