"""D1 against R1 on the development sessions: SNR, speaker scores, lost speakers and DER side by side.

Joins saved results only; no audio is read and nothing is recomputed:
  * SNR per recording and per speaker: outputs/dataset_analysis/noise_dev/
    (written by scripts/dataset_analysis/noise.py and speaker_snr.py);
  * DER and its parts: results/b3_der_results.csv, default setting (V6, overlap detector
    trained on the training set at threshold 0.5, through B3);
  * EER per speaker pair, perfect models and wrong labels per speaker: tables 5 and 7 of
    results/solo_error_check.md, and results/solo_error_check.csv.

A speaker is "lost" when more than 80 % of their solo speech has a wrong label (as in
solo_error_check.py). SNR rank: 1 = lowest SNR among the speakers of the recording that have
SNR values; solo rank: 1 = least solo speech among the speakers of the session.

Outputs:
  results/mic_comparison.csv           one row per session, D1 and R1 side by side
  results/mic_comparison_speakers.csv  one row per session and speaker

Usage (from the Code folder):
    python scripts/mic_comparison.py
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.analysis_utils import setup_console  # noqa: E402
from src.config import ANALYSIS_DIR, HOLDOUT_SESSIONS, RESULTS_DIR, TUNE_SESSIONS  # noqa: E402

CONFIG = "b3_V6_ovl_trainset_t050"
TRACKS = ("D1", "R1")
LOST = 80.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise-dir", type=Path, default=ANALYSIS_DIR / "noise_dev")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return p.parse_args()


def md_table(path: Path, heading: str) -> pd.DataFrame:
    """The first markdown table after the line that starts with `heading`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            break
    header, body = rows[0], [r for r in rows[2:] if len(r) == len(rows[0])]
    return pd.DataFrame(body, columns=header)


def number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace("–", np.nan), errors="coerce")


def exact_spearman(x, y) -> tuple[float, float]:
    """Spearman correlation and its two-sided exact permutation p-value (all orderings of y)."""
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rho = np.corrcoef(rx, ry)[0, 1]
    null = [np.corrcoef(rx, perm)[0, 1] for perm in itertools.permutations(ry)]
    return rho, float(np.mean(np.abs(null) >= abs(rho) - 1e-12))


def main():
    setup_console()
    args = parse_args()
    group = {**{s: "tune" for s in TUNE_SESSIONS}, **{s: "hold-out" for s in HOLDOUT_SESSIONS}}

    # SNR
    noise = pd.read_csv(args.noise_dir / "noise_summary.csv")
    noise = noise[noise["device"].isin(TRACKS)].rename(columns={"device": "track"})
    spk_snr = pd.read_csv(args.noise_dir / "speaker_snr.csv")

    # DER and its parts
    der = pd.read_csv(args.results_dir / "b3_der_results.csv")
    der = der[(der["config"] == CONFIG) & (der["session"] != "ALL")]

    # speaker scores and wrong labels
    md = args.results_dir / "solo_error_check.md"
    rec = md_table(md, "### 7.")
    rec = rec.rename(columns={"Session": "session", "Track": "track", "EER per speaker pair": "eer",
                              "perfect models": "perfect_models", "perfect seeds": "perfect_seeds"})
    for c in ("eer", "perfect_models", "perfect_seeds"):
        rec[c] = number(rec[c])
    solo = pd.read_csv(args.results_dir / "solo_error_check.csv")
    spk = md_table(md, "### 5.").rename(columns={"Session": "session", "Speaker": "speaker", "Solo, s": "solo_s"})
    spk["solo_s"] = number(spk["solo_s"])
    for t in TRACKS:
        spk[f"wrong_{t}"] = number(spk[f"{t} wrong, %"])
        spk[f"lost_{t}"] = spk[f"wrong_{t}"] > LOST

    # one row per session and speaker
    s = spk[["session", "speaker", "solo_s"] + [f"{k}_{t}" for k in ("wrong", "lost") for t in TRACKS]].merge(
        spk_snr[["session", "speaker", "snr_median_db_D1", "snr_median_db_R1", "snr_R1_minus_D1_db",
                 "seconds_D1", "seconds_R1"]], on=["session", "speaker"], how="left")
    s.insert(0, "group", s["session"].map(group))
    for t in TRACKS:
        s[f"snr_rank_{t}"] = s.groupby("session")[f"snr_median_db_{t}"].rank(method="min")
    s["solo_rank"] = s.groupby("session")["solo_s"].rank(method="min")
    s.to_csv(args.results_dir / "mic_comparison_speakers.csv", index=False, float_format="%.2f")

    # one row per session
    rows = []
    for session in TUNE_SESSIONS + HOLDOUT_SESSIONS:
        row = {"group": group[session], "session": session}
        for t in TRACKS:
            d = der[(der["session"] == session) & (der["track"] == t)].iloc[0]
            r = rec[(rec["session"] == session) & (rec["track"] == t)].iloc[0]
            so = solo[(solo["session"] == session) & (solo["track"] == t)].iloc[0]
            x = s[s["session"] == session]
            lost = x[x[f"lost_{t}"]]
            lost_pts = 100 * float((lost["solo_s"] * lost[f"wrong_{t}"] / 100).sum()) / d["total_s"]
            solo_pts = 100 * so["solo_wrong_s"] / d["total_s"]
            row.update({f"snr_{t}": noise[(noise["session"] == session) & (noise["track"] == t)]["snr_median_db"].iloc[0],
                        f"eer_{t}": r["eer"], f"perfect_models_{t}": r["perfect_models"],
                        f"DER_{t}": d["DER"], f"miss_{t}": d["miss"], f"FA_{t}": d["FA"], f"confusion_{t}": d["confusion"],
                        f"lost_points_{t}": lost_pts, f"solo_other_points_{t}": solo_pts - lost_pts,
                        f"conf_outside_solo_{t}": d["confusion"] - solo_pts,
                        f"lost_speakers_{t}": ", ".join(lost["speaker"]), f"total_s_{t}": d["total_s"]})
        row["snr_gain"] = row["snr_R1"] - row["snr_D1"]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(args.results_dir / "mic_comparison.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["group", "session", "snr_D1", "snr_R1", "snr_gain", "eer_D1", "eer_R1", "perfect_models_D1",
            "perfect_models_R1", "DER_D1", "DER_R1", "lost_speakers_D1", "lost_speakers_R1"]
    print("Per session:\n", t[show].round(2).to_string(index=False), "\n")

    print("DER parts pooled per group (points, weighted by speaker time):")
    parts = ["DER", "miss", "FA", "confusion", "lost_points", "solo_other_points", "conf_outside_solo"]
    for g, x in t.groupby("group", sort=False):
        out = {p: [round(float((x[f"{p}_{tr}"] * x[f"total_s_{tr}"]).sum() / x[f"total_s_{tr}"].sum()), 2)
                   for tr in TRACKS] for p in parts}
        print(f"  {g}: " + ", ".join(f"{p} {v[0]} / {v[1]}" for p, v in out.items()))

    print("\nSpearman correlation over the 7 sessions with the SNR gain (R1 - D1), exact permutation p:")
    for name, col in (("EER", "eer"), ("perfect models", "perfect_models"), ("DER", "DER")):
        rho, p = exact_spearman(t["snr_gain"], t[f"{col}_R1"] - t[f"{col}_D1"])
        print(f"  R1 - D1 {name}: rho {rho:+.2f}, p {p:.3f}")

    print("\nLost speakers: SNR rank and solo rank in their recording (1 = lowest / least):")
    for tr in TRACKS:
        x = s[s[f"lost_{tr}"]]
        k = s[~s[f"lost_{tr}"]]
        print(f"  {tr}: {len(x)} lost; lowest SNR in the recording {int((x[f'snr_rank_{tr}'] == 1).sum())}, "
              f"one of the two lowest {int((x[f'snr_rank_{tr}'] <= 2).sum())}, no SNR value {int(x[f'snr_rank_{tr}'].isna().sum())}; "
              f"least speech {int((x['solo_rank'] == 1).sum())}, one of the two least {int((x['solo_rank'] <= 2).sum())}; "
              f"median solo s lost {x['solo_s'].median():.0f} / kept {k['solo_s'].median():.0f}")
    cols = ["group", "session", "speaker", "solo_s", "wrong_D1", "wrong_R1", "snr_median_db_D1", "snr_median_db_R1",
            "snr_rank_D1", "snr_rank_R1", "solo_rank"]
    print("\nPer speaker:\n", s[cols].round(1).to_string(index=False))
    print(f"\n-> {args.results_dir / 'mic_comparison.csv'}, {args.results_dir / 'mic_comparison_speakers.csv'}")


if __name__ == "__main__":
    main()
