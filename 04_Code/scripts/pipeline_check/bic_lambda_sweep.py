"""Sweep of the BIC penalty weight lambda on one real recording: pieces, speaker scores and clustering per lambda.

dBIC = glr - lambda * penalty for each pair of neighbouring windows; a larger lambda keeps fewer boundaries,
so pieces get longer (better piece models) but may hold two voices (lower purity). For every lambda the
script re-runs BIC -> GMM scores -> AHC on the same features and reports:
  - pieces: count, median length, share of solo time in pieces >= 2 s (the seed length), seeds
  - BIC: purity, pieces below 95 % purity, boundary recall / precision (reference changes, +-0.375 s)
  - GMM: median mean_alpha, EER of CLR and of the cosine of mean MFCCs on same/different-speaker piece pairs
  - AHC, per method ("readapt", "average" or both): K and solo DER at theta = 0, and solo DER with K fixed
    to the true number of speakers (an oracle K, to see the effect of lambda apart from the choice of
    theta); the share of the labelled solo time in the largest cluster (near 1 = one cluster swallowed
    the others)
Also, once: lambda_flip = glr / penalty per pair (the lambda above which that pair is no longer a boundary),
for pairs at a reference change vs the others, and the AUC between the two groups (how well the BIC
statistic separates real changes from the rest, whatever lambda is chosen).

Usage (from the Code folder):
    python scripts/pipeline_check/bic_lambda_sweep.py --session 20260923-2 --track D1 --minutes 5
    python scripts/pipeline_check/bic_lambda_sweep.py --session 20260923-2 --track D1 --minutes 0 --method both
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline_check import (CODE, DATA_ROOT, OUT_ROOT, TOL, bic_metrics, eer, intersect,  # noqa: E402
                                load_track, oracle_overlaps, pair_scores, run_tag, solo_der)
from ahc_clustering import AhcClusterer  # noqa: E402
from bic_segmentation import BicSegmenter, solo_segments  # noqa: E402
from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm  # noqa: E402
from speaker_candidates import recording_mfcc  # noqa: E402
from src.analysis_utils import make_out_dir, save_settings, setup_console  # noqa: E402

FS = 16000
LAMBDAS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, float("inf"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True)
    p.add_argument("--track", default="D1", choices=("D1", "R1"))
    p.add_argument("--minutes", type=float, default=5.0, help="first N minutes (0 = whole recording)")
    p.add_argument("--overlaps", default="none", choices=("none", "oracle"),
                   help="oracle: leave the reference overlap regions out of the solo segments (no SepFormer)")
    p.add_argument("--wiener-floor", type=float, default=0.3)
    p.add_argument("--ubm", type=Path, default=CODE / "ubm_512.pkl")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    p.add_argument("--method", default="both", choices=("readapt", "average", "both"), help="AHC merging method")
    return p.parse_args()


def largest_share(cl) -> float:
    """Share of the labelled solo time that is in the largest cluster."""
    lab = cl.pieces[(cl.pieces["kind"] == "solo") & (cl.pieces["speaker"] != "")]
    t = (lab["end_s"] - lab["start_s"]).groupby(lab["speaker"]).sum()
    return float(t.max() / t.sum()) if len(t) else float("nan")


def auc(pos, neg) -> float:
    """Probability that a value from pos is larger than one from neg (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def flip_table(seg, changes) -> pd.DataFrame:
    """Pairs with lambda_flip = glr / penalty and whether a reference change lies within TOL of the split."""
    p = seg.pairs[["seg_id", "win_a", "win_b", "split_s", "glr", "penalty", "peak"]].copy()
    p["lambda_flip"] = p["glr"] / p["penalty"]
    ch = np.asarray(changes, float)
    p["at_change"] = [bool(len(ch)) and bool(np.any(np.abs(ch - s) <= TOL)) for s in p["split_s"]]
    return p


def lam_text(lam: float) -> str:
    return "∞ (no split)" if np.isinf(lam) else f"{lam:g}"


def main():
    setup_console()
    args = parse_args()
    tag = run_tag(args)
    out_dir = make_out_dir(OUT_ROOT / tag / "lambda_sweep")
    cache = make_out_dir(OUT_ROOT / "cache")

    wav, dur, ref, vad, wiener16 = load_track(args, cache, tag)
    overlaps = oracle_overlaps(ref) if args.overlaps == "oracle" else []
    mfcc, _ = recording_mfcc(wiener16, 20)
    solo = solo_segments(vad, overlaps)
    solo_ref = {k: intersect(v, solo) for k, v in ref.items()}
    true_k = sum(1 for v in solo_ref.values() if sum(e - s for s, e in v) > 1.0)
    scorer = GmmSpeakerScorer(load_ubm(args.ubm))
    methods = ["readapt", "average"] if args.method == "both" else [args.method]
    print(f"solo speech {sum(e - s for s, e in solo):.0f} s in {len(solo)} segments; true K = {true_k}; "
          f"methods {methods}")

    rows, flips, floor = [], None, float("nan")
    for lam in args.lambdas:
        t0 = time.time()
        seg = BicSegmenter(lam=lam).segment(mfcc, solo, duration_s=dur)
        m, maj = bic_metrics(seg, ref, solo)
        if flips is None:
            flips = flip_table(seg, m["changes"])
        plen = (seg.pieces["end_s"] - seg.pieces["start_s"]).to_numpy(float)
        scores = scorer.score(mfcc, seg)
        s_clr, s_cos, same, solo_mask, _ = pair_scores(scores, mfcc, scorer, seg, maj)
        row = {"lambda": lam, "pieces": m["pieces"], "median_piece_s": float(np.median(plen)),
               "share_time_ge_2s": float(plen[plen >= 2.0].sum() / plen.sum()),
               "purity": m["purity"], "pieces_below_95pct": m["low"], "boundaries": m["cuts"],
               "recall": m["recall"], "precision": m["precision"],
               "median_mean_alpha": float(np.nanmedian(scores.pieces.loc[solo_mask, "mean_alpha"])),
               "EER_CLR": eer(s_clr, same), "EER_cosine": eer(s_cos, same)}
        print(f"  lambda {lam_text(lam):>12}: {m['pieces']:4d} pieces, purity {m['purity']:.3f}, "
              f"P/R {m['precision']:.2f}/{m['recall']:.2f}, EER {row['EER_CLR']:.3f}  "
              f"[gmm {time.time() - t0:.0f} s]", flush=True)
        for method in methods:
            t1 = time.time()
            cl0 = AhcClusterer(scorer, method=method, theta=0.0, theta_mode="absolute", k_min=2, k_max=8).cluster(
                mfcc, seg, scores)
            clk = AhcClusterer(scorer, method=method, theta=0.0, theta_mode="absolute", k_min=true_k,
                               k_max=true_k).cluster(mfcc, seg, scores)
            d0, dk = solo_der(cl0, ref), solo_der(clk, ref)
            floor = d0["floor_DER"]
            row["seeds"] = int((cl0.pieces["role"] == "seed").sum())
            row.update({f"K_theta0_{method}": cl0.k, f"K_theta0_alone_{method}": cl0.settings.get("k_theta"),
                        f"DER_theta0_{method}": d0["DER"], f"confusion_theta0_{method}": d0["confusion"],
                        f"largest_share_theta0_{method}": largest_share(cl0),
                        f"K_true_{method}": clk.k, f"DER_trueK_{method}": dk["DER"],
                        f"confusion_trueK_{method}": dk["confusion"], f"largest_share_trueK_{method}": largest_share(clk)})
            print(f"      {method:>8}: K(theta 0) {cl0.k} (alone {cl0.settings.get('k_theta')}), DER {d0['DER']:.1f}, "
                  f"largest {largest_share(cl0):.2f} | K {clk.k}: DER {dk['DER']:.1f}, largest "
                  f"{largest_share(clk):.2f}  [{time.time() - t1:.0f} s]", flush=True)
        rows.append(row)

    res = pd.DataFrame(rows)
    res.round(4).to_csv(out_dir / "lambda_sweep.csv", index=False)
    flips.round(4).to_csv(out_dir / "pair_lambda_flip.csv", index=False)

    fc = flips.loc[flips["at_change"], "lambda_flip"].dropna()
    fn = flips.loc[~flips["at_change"], "lambda_flip"].dropna()
    q = (0.1, 0.25, 0.5, 0.75, 0.9)

    rep = [f"# BIC λ sweep: {tag}\n",
           f"Recording {wav.name}, {dur:.0f} s; solo speech {sum(e - s for s, e in solo):.0f} s in {len(solo)} "
           f"segments; overlap regions: {args.overlaps}; reference speakers with > 1 s of solo speech: {true_k}; "
           f"one-speaker floor (solo DER): {floor:.1f} %\n",
           "## λ_flip per window pair (λ above which the pair is no longer a boundary)\n",
           "| pairs | n | " + " | ".join(f"q{int(100 * x)}" for x in q) + " |",
           "| --- | --- | " + " | ".join("---" for _ in q) + " |",
           f"| at a reference change (±{TOL} s) | {len(fc)} | " + " | ".join(f"{fc.quantile(x):.2f}" for x in q) + " |",
           f"| no change | {len(fn)} | " + " | ".join(f"{fn.quantile(x):.2f}" for x in q) + " |",
           "",
           f"AUC (a pair at a change has the larger λ_flip): **{auc(fc, fn):.3f}** (0.5 = no separation, 1 = perfect)\n",
           "## Pieces and speaker scores per λ\n",
           "| λ | pieces | median piece s | time in pieces ≥ 2 s | seeds | purity | < 95 % | recall | precision "
           "| median α | EER CLR | EER cosine |",
           "| " + " | ".join("---" for _ in range(12)) + " |"]
    for _, r in res.iterrows():
        rep.append(f"| {lam_text(r['lambda'])} | {int(r['pieces'])} | {r['median_piece_s']:.2f} | "
                   f"{100 * r['share_time_ge_2s']:.0f} % | {int(r['seeds'])} | {r['purity']:.3f} | "
                   f"{int(r['pieces_below_95pct'])} | {r['recall']:.2f} | {r['precision']:.2f} | "
                   f"{r['median_mean_alpha']:.3f} | {r['EER_CLR']:.3f} | {r['EER_cosine']:.3f} |")
    for method in methods:
        rep += ["", f"## Clustering per λ: {method}\n",
                "| λ | K at θ = 0 (θ alone) | DER θ = 0 | largest cluster θ = 0 | DER at true K | "
                "largest cluster at true K |",
                "| --- | --- | --- | --- | --- | --- |"]
        for _, r in res.iterrows():
            rep.append(f"| {lam_text(r['lambda'])} | {int(r[f'K_theta0_{method}'])} "
                       f"({int(r[f'K_theta0_alone_{method}'])}) | {r[f'DER_theta0_{method}']:.1f} | "
                       f"{r[f'largest_share_theta0_{method}']:.2f} | {r[f'DER_trueK_{method}']:.1f} "
                       f"(K = {int(r[f'K_true_{method}'])}) | {r[f'largest_share_trueK_{method}']:.2f} |")
    shares = {k: sum(e - s for s, e in v) for k, v in solo_ref.items()}
    tot = sum(shares.values())
    rep += ["", "DER = solo DER in % (zero collar); \"DER at true K\" fixes K to the reference count (oracle, "
            "diagnostic only). \"largest cluster\" = share of the labelled solo time in the biggest cluster; "
            "for comparison, the reference speakers' shares of the solo speech are "
            + ", ".join(f"{k} {v / tot:.2f}" for k, v in sorted(shares.items(), key=lambda x: -x[1])) + ". "
            "EER is on same/different-speaker pairs of solo pieces (majority reference speaker); the pairs "
            "differ per λ because the pieces differ."]
    (out_dir / "lambda_sweep_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    save_settings(out_dir, __file__, args)
    print(f"\nReport: {out_dir / 'lambda_sweep_report.md'}")


if __name__ == "__main__":
    main()
