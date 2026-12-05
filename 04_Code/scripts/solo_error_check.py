"""Diagnostic: why does solo speech get the wrong speaker label?

Analyses the solo speech (exactly one reference speaker talks) of a saved run (default: V6, trainset detector 0.5,
through B3). The reference is used, so this is an analysis, not a system result. No setting is chosen here; the
hold-out sessions are shown only to describe how the tune sessions differ from them.

1. Solo confusion by cause. Every wrongly labelled second gets the first cause that applies:
     in a detected region   the second lies in a detected overlap region (false region or its edge)
     speaker without label  the scorer paired no system label with this speaker
     mixed stretch          the speaker is not the main speaker of the piece or gap stretch; one label per
                            stretch cannot be right for everyone
     tracking               the candidate list was right, the tracking changed it
     seed                   main speaker of a seed piece (at least 2 s): the clustering put it in a wrong cluster
     short piece            main speaker of a shorter piece: assigned to a wrong cluster
     gap stretch            main speaker of a stretch outside the pieces: wrong best score

2. Ladder of labellings of the solo pieces (before the tracking). Same pieces, UBM and scoring in every step:
     V6                     the saved labels (the script first reproduces them from the saved seed labels)
     perfect seeds          each seed piece is labelled with its main reference speaker; the speaker models and the
                            assignment of the shorter pieces then run as in the clustering module
     perfect models         one model per reference speaker from all the pieces where that speaker talks most; every piece is
                            labelled by the best-scoring model, its own frames left out of the model
     perfect piece labels   each piece gets its main reference speaker; what remains is mixed pieces
   V6 -> perfect seeds: cost of the clustering. perfect models: what the GMM scoring can do with correct models.
   perfect piece labels: cost of the segmentation.

Fixed before the first run: a cause or step counts as worth working on when it is at least 3 points of DER on D1 and
on R1 (tune).

Added after the first run (it does not enter the criterion): the errors of the "lost" speakers, who have more than
80 % of their solo speech wrongly labelled in the final output. No speaker lies between 33 and 80 %, so the limit is
not critical. The cause "speaker without label" is narrower, because the scorer also pairs leftover labels.

Writes results/solo_error_check.csv (per recording), outputs/solo_error_check/pieces.csv (per piece) and
results/solo_error_check.md (a hand-written "## Observations" section is kept on rebuild).

Usage (from the Code folder):
    python scripts/solo_error_check.py
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
from candidates_to_rttm import candidate_label, load_candidates  # noqa: E402
from clustering_diagnostics import eer, speaker_seconds  # noqa: E402
from gmm_speaker_scoring import GmmSpeakerScorer, adapt_means, llr, load_ubm, map_stats  # noqa: E402
from run_candidate_tests import timeline_path  # noqa: E402
from second_speaker_check import label_matrix, run_b3  # noqa: E402
from src.analysis_utils import der, inside, merge, setup_console  # noqa: E402
from src.config import HOLDOUT_SESSIONS, OUTPUTS_DIR, RESULTS_DIR, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference, load_uem  # noqa: E402
from stopping_rule_study import fmt, table  # noqa: E402

PIPELINE_DIR = OUTPUTS_DIR / "pipeline_ovl_trainset_t050"
OUT_CSV, OUT_MD = RESULTS_DIR / "solo_error_check.csv", RESULTS_DIR / "solo_error_check.md"
OUT_PIECES = OUTPUTS_DIR / "solo_error_check" / "pieces.csv"
OBSERVATIONS = "## Observations"
CAUSES = ("in a detected region", "speaker without label", "mixed stretch", "tracking", "seed", "short piece",
          "gap stretch")
STEPS = ("V6", "perfect seeds", "perfect models", "perfect piece labels")
LENGTHS = [(0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, np.inf)]
GROUPS = [("tune", TUNE_SESSIONS), ("hold-out", HOLDOUT_SESSIONS)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline-dir", type=Path, default=PIPELINE_DIR)
    p.add_argument("--variant", default="V6")
    p.add_argument("--ubm", type=Path, default=PROJECT / "ubm_512.pkl", help="UBM of the saved variant")
    p.add_argument("--workers", type=int, default=3)
    return p.parse_args()


def ladder(b2: Path, variant: str, ubm_path: Path, main: np.ndarray, n_ref: int) -> tuple[pd.DataFrame, dict]:
    """(saved pieces, {step: label per piece}); V6 = system label 0.., the others = reference speaker index."""
    pieces = pd.read_csv(b2 / variant / "recording_ahc_pieces.csv", keep_default_na=False)
    bic = pd.read_csv(b2 / variant / "recording_bic_pieces.csv")
    if pieces["piece_id"].tolist() != bic["piece_id"].tolist():
        raise SystemExit(f"{b2}: piece tables differ")
    sc = GmmSpeakerScorer(load_ubm(ubm_path))
    ubm = sc.ubm
    X = sc.piece_frames(np.load(b2 / "features" / "recording_mfcc.npy"), bic)
    stats = [map_stats(x, ubm) for x in X]
    n, F = np.stack([s[0] for s in stats]), np.stack([s[1] for s in stats])
    scored = (pieces["role"] != "unscored").to_numpy()
    seed = (pieces["role"] == "seed").to_numpy()
    saved = np.array([int(s[3:]) - 1 if s else -1 for s in pieces["speaker"]])
    n[~scored], F[~scored] = 0.0, 0.0

    def assign(seed_labels: np.ndarray, k: int) -> np.ndarray:
        """Clustering module: models from the seeds, then the other scored pieces get the best model."""
        lab = np.where(seed, seed_labels, -1)
        have = [c for c in range(k) if (lab == c).any()]
        mu = np.stack([adapt_means(n[lab == c].sum(axis=0), F[lab == c].sum(axis=0), ubm, sc.relevance)
                       for c in have])
        for i in np.flatnonzero(scored & ~seed):
            lab[i] = have[int(np.argmax(np.atleast_1d(llr(X[i], mu, ubm, sc.top_c))))]
        return lab

    v6 = assign(saved, int(saved.max()) + 1)
    if not np.array_equal(v6, saved):
        raise SystemExit(f"{b2}: {int((v6 != saved).sum())} saved labels not reproduced")
    # leave-one-out models of the reference speakers
    ns = np.stack([n[scored & (main == c)].sum(axis=0) for c in range(n_ref)])
    Fs = np.stack([F[scored & (main == c)].sum(axis=0) for c in range(n_ref)])
    full = np.stack([adapt_means(ns[c], Fs[c], ubm, sc.relevance) for c in range(n_ref)])
    loo = np.full(len(pieces), -1)
    for i in np.flatnonzero(scored):
        mu, c = full.copy(), main[i]
        mu[c] = adapt_means(np.maximum(ns[c] - n[i], 0.0), Fs[c] - F[i], ubm, sc.relevance)
        loo[i] = int(np.argmax(np.atleast_1d(llr(X[i], mu, ubm, sc.top_c))))
    return pieces, {"V6": saved, "perfect seeds": assign(main, n_ref), "perfect models": loo,
                    "perfect piece labels": np.where(scored, main, -1)}


def one(job) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pipeline_dir, variant, ubm_path, group, session, track = job
    ident = {"group": group, "session": session, "track": track}
    cands = load_candidates(pipeline_dir, session, track, variant)
    k = len(cands[0]["speaker_scores"])
    _, tracked, _ = run_b3(cands)
    final = {c["segment_id"]: int(c["tracked_speaker"]) for c in tracked}
    ref = {m: merge(v) for m, v in load_reference(track, session).items() if v}
    names = sorted(ref)
    uem = load_uem(track, session)
    b1 = pd.read_csv(pipeline_dir / session / track / "b1" / "overlap_regions.csv")
    regions = merge(list(zip(b1["start"], b1["end"])))
    hyp_items = [(int(ln.split()[2].split("_")[1]), float(ln.split()[0]), float(ln.split()[1])) for ln in
                 timeline_path(pipeline_dir, session, track, variant).read_text(encoding="utf-8").splitlines() if ln.strip()]

    # pieces of constant activity, as in the scorer
    cuts = {*uem, *(b for v in ref.values() for iv in v for b in iv), *(b for iv in regions for b in iv),
            *(b for _, s, e in hyp_items for b in (s, e)),
            *(float(c[f]) for c in cands for f in ("start_time", "end_time"))}
    t = np.array(sorted(c for c in cuts if uem[0] <= c <= uem[1]))
    mid, w = 0.5 * (t[:-1] + t[1:]), np.diff(t)
    R = np.array([inside(mid, ref[m]) for m in names], dtype=float)
    H = label_matrix(mid, k, hyp_items)
    det = np.asarray(inside(mid, regions), dtype=bool) if regions else np.zeros(len(mid), dtype=bool)
    pair = {int(h): int(r) for r, h in zip(*linear_sum_assignment((R * w) @ H.T, maximize=True))
            if ((R[r] * H[h]) * w).sum() > 0}                # system label -> reference speaker
    solo = R.sum(axis=0) == 1
    who = np.where(solo, R.argmax(axis=0), -1)
    ok = np.zeros(len(mid), dtype=bool)
    for h, r in pair.items():
        ok |= (H[h] > 0) & (who == r)
    wrong = solo & (H.sum(axis=0) > 0) & ~ok

    # candidate that covers each solo piece of time (outside the regions)
    mix = [c for c in cands if c["overlap_group"] is None]
    cs, ce = np.array([c["start_time"] for c in mix]), np.array([c["end_time"] for c in mix])
    order = np.argsort(cs)
    at = order[np.clip(np.searchsorted(cs[order], mid, side="right") - 1, 0, len(mix) - 1)]
    covered = (mid >= cs[at]) & (mid < ce[at])
    main_c = speaker_seconds(cs, ce, ref, names).argmax(axis=1)
    first = np.array([pair.get(candidate_label(c), -2) for c in mix])
    last = np.array([pair.get(final[c["segment_id"]], -2) for c in mix])
    pieces = pd.read_csv(pipeline_dir / session / track / "b2" / variant / "recording_ahc_pieces.csv",
                         keep_default_na=False)
    role = dict(zip(pieces["piece_id"], pieces["role"]))
    kind = np.array(["gap stretch" if c["kind"] == "gap" else
                     "seed" if role[c["segment_id"]] == "seed" else "short piece" for c in mix], dtype=object)
    cause = np.full(len(mid), "", dtype=object)
    for i in np.flatnonzero(wrong):
        j = at[i]
        cause[i] = ("in a detected region" if det[i] else "speaker without label" if who[i] not in pair.values() else
                    "mixed stretch" if not covered[i] or main_c[j] != who[i] else
                    "tracking" if first[j] == who[i] else kind[j])
    total_s = float((w * R.sum(axis=0)).sum())
    row = {**ident, "n_ref_speakers": len(names), "n_labels": k, "total_s": total_s, "solo_s": float(w[solo].sum()),
           "solo_wrong_s": float(w[wrong].sum())}
    row |= {f"cause_{c}": float(w[cause == c].sum()) for c in CAUSES}
    out = ~det & solo & covered
    row["tracking_fixed_s"] = float(w[out & (first[at] != who) & (last[at] == who)].sum())
    row["tracking_broke_s"] = float(w[out & (first[at] == who) & (last[at] != who)].sum())
    d = der(ref, {h: [(s, e) for x, s, e in hyp_items if x == h] for h in range(k)}, uem=uem)
    row["der_s"] = d["miss_s"] + d["fa_s"] + d["conf_s"]

    # who is mistaken for whom
    given = np.full(len(mid), -1)
    for h in range(k):
        given[(H[h] > 0) & wrong] = pair.get(h, -1)
    speakers = pd.DataFrame([{**ident, "speaker": m, "solo_s": float(w[who == r].sum()),
                              "wrong_s": float(w[(who == r) & wrong].sum()),
                              **{f"as_{names[q] if q >= 0 else 'unpaired label'}": float(w[(who == r) & wrong & (given == q)].sum())
                                 for q in (-1, *range(len(names)))}} for r, m in enumerate(names)])

    # ladder on the solo pieces
    ps, pe = pieces["start_s"].to_numpy(float), pieces["end_s"].to_numpy(float)
    sec_all = speaker_seconds(ps, pe, ref, names)
    solo_ref = {m: [(t[i], t[i + 1]) for i in np.flatnonzero(who == r)] for r, m in enumerate(names)}
    sec_solo = speaker_seconds(ps, pe, {m: merge(v) for m, v in solo_ref.items()}, names)
    main_p = sec_all.argmax(axis=1)
    pieces, labels = ladder(pipeline_dir / session / track / "b2", variant, ubm_path, main_p, len(names))
    idx = np.arange(len(pieces))
    tab = pd.DataFrame({**ident, "piece_id": pieces["piece_id"], "role": pieces["role"], "dur": pe - ps,
                        "main": np.array(names, dtype=object)[main_p], "solo_s": sec_solo.sum(axis=1),
                        "main_solo_s": sec_solo[idx, main_p],
                        "overlap_share": 1 - sec_solo.sum(axis=1) / np.maximum(pe - ps, 1e-9)})
    for step in STEPS:
        lab = labels[step]
        if step == "V6":
            lab = np.array([pair.get(int(x), -2) for x in lab])
        right = np.where(lab >= 0, sec_solo[idx, np.maximum(lab, 0)], 0.0)
        tab[f"wrong_{step}"] = np.where(tab["role"] != "unscored", tab["solo_s"] - right, np.nan)
        tab[f"main_wrong_{step}"] = lab != main_p

    # separability of every speaker pair (CLR of the saved run, pieces of at least 1 s)
    clr = pd.read_csv(pipeline_dir / session / track / "b2" / variant / "recording_clr.csv", index_col=0)
    use = np.flatnonzero((tab["role"] != "unscored").to_numpy() & (tab["dur"] >= 1.0 - 1e-9).to_numpy())
    C = clr.reindex(index=pieces["piece_id"], columns=pieces["piece_id"]).to_numpy(float)
    rows = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            q = use[np.isin(main_p[use], (a, b))]
            na, nb = int((main_p[q] == a).sum()), int((main_p[q] == b).sum())
            if min(na, nb) < 8:
                continue
            iu, ju = np.triu_indices(len(q), k=1)
            rows.append({**ident, "pair": f"{names[a]}–{names[b]}", "pieces_a": na, "pieces_b": nb,
                         "eer": eer(C[np.ix_(q, q)][iu, ju], main_p[q][iu] == main_p[q][ju])})
    return row, speakers, tab, pd.DataFrame(rows)


def main():
    setup_console()
    args = parse_args()
    jobs = [(args.pipeline_dir, args.variant, args.ubm, g, s, t) for g, ss in GROUPS for s in ss for t in TRACK_DEVICES]
    parts_ = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(one, jobs):
            parts_.append(r)
            print(f"{r[0]['session']} {r[0]['track']}: V6 labels reproduced", flush=True)
    df = pd.DataFrame([r[0] for r in parts_])
    spk, pc, prs = (pd.concat([r[i] for r in parts_], ignore_index=True) for i in (1, 2, 3))
    df.to_csv(OUT_CSV, index=False, float_format="%.4f")
    OUT_PIECES.parent.mkdir(parents=True, exist_ok=True)
    pc.to_csv(OUT_PIECES, index=False, float_format="%.4f")
    cols = [(g, t) for g, _ in GROUPS for t in TRACK_DEVICES]
    heads = [f"{g} {t}" for g, t in cols]
    pick = lambda d, g, t: d[(d["group"] == g) & (d["track"] == t)]  # noqa: E731

    t1 = []
    for c in CAUSES:
        t1.append([c, *(fmt(100 * pick(df, *x)[f"cause_{c}"].sum() / pick(df, *x)["total_s"].sum()) for x in cols)])
    t1.append(["**solo confusion**", *(f"**{fmt(100 * pick(df, *x)['solo_wrong_s'].sum() / pick(df, *x)['total_s'].sum())}**" for x in cols)])
    t1.append(["wrong, % of the solo speech", *(fmt(100 * pick(df, *x)["solo_wrong_s"].sum() / pick(df, *x)["solo_s"].sum()) for x in cols)])
    t1.append(["tracking: fixed / broke, points", *(
        f"{fmt(100 * pick(df, *x)['tracking_fixed_s'].sum() / pick(df, *x)['total_s'].sum())} / "
        f"{fmt(100 * pick(df, *x)['tracking_broke_s'].sum() / pick(df, *x)['total_s'].sum())}" for x in cols)])

    scored = pc[pc["role"] != "unscored"]
    t2 = []
    for step in STEPS:
        t2.append([step, *(f"{fmt(100 * pick(scored, *x)[f'wrong_{step}'].sum() / pick(df, *x)['total_s'].sum())} "
                           f"({fmt(100 * pick(scored, *x)[f'wrong_{step}'].sum() / pick(scored, *x)['solo_s'].sum())})"
                           for x in cols)])

    t3 = []
    for lo, hi in LENGTHS:
        name = f"{lo:g}–{hi:g} s" if np.isfinite(hi) else f"{lo:g} s and longer"
        for g, _ in GROUPS:
            b = scored[(scored["group"] == g) & (scored["dur"] >= lo - 1e-9) & (scored["dur"] < hi - 1e-9)]
            a = scored[scored["group"] == g]
            t3.append([name, g, fmt(100 * b["solo_s"].sum() / a["solo_s"].sum()),
                       fmt(100 * b["overlap_share"].mean()),
                       *(fmt(100 * b[f"wrong_{s}"].sum() / b["solo_s"].sum()) for s in STEPS),
                       fmt(100 * b["wrong_V6"].sum() / a["wrong_V6"].sum())])
    t4 = []
    for name, lo, hi in (("no overlap", -1, 0.01), ("up to 25 %", 0.01, 0.25), ("more than 25 %", 0.25, 2)):
        for g, _ in GROUPS:
            b = scored[(scored["group"] == g) & (scored["overlap_share"] > lo) & (scored["overlap_share"] <= hi)]
            a = scored[scored["group"] == g]
            t4.append([name, g, fmt(100 * b["solo_s"].sum() / a["solo_s"].sum()),
                       *(fmt(100 * b[f"wrong_{s}"].sum() / b["solo_s"].sum()) for s in STEPS)])

    as_cols = [c for c in spk if c.startswith("as_")]
    t5 = []
    for (g, s, m), x in spk.groupby(["group", "session", "speaker"], sort=False):
        cells, tops = [], []
        for t in TRACK_DEVICES:
            y = x[x["track"] == t]
            solo_s, bad_s = y["solo_s"].sum(), y["wrong_s"].sum()
            cells.append(fmt(100 * bad_s / solo_s) if solo_s else "–")
            best = y[as_cols].sum()
            tops.append(f"{best.idxmax()[3:]} ({100 * best.max() / bad_s:.0f} %)" if bad_s > 0 else "–")
        share = x["solo_s"].sum() / spk[(spk["group"] == g) & (spk["session"] == s)]["solo_s"].sum()
        t5.append([g, s, m, fmt(x["solo_s"].mean(), 0), fmt(100 * share), *cells, *tops])

    t6 = []
    for p, x in prs.groupby("pair"):
        if x["group"].nunique() < 2 and x["session"].nunique() < 2:
            continue
        for (g, s), y in x.groupby(["group", "session"], sort=False):
            t6.append([p, g, s, *(f"{y[y['track'] == t]['eer'].iloc[0]:.3f} ({y[y['track'] == t]['pieces_a'].iloc[0]}, "
                                  f"{y[y['track'] == t]['pieces_b'].iloc[0]})" if (y["track"] == t).any() else "–"
                                  for t in TRACK_DEVICES)])
    t7 = []
    for r in df.to_dict("records"):
        a = scored[(scored["session"] == r["session"]) & (scored["track"] == r["track"])]
        e = prs[(prs["session"] == r["session"]) & (prs["track"] == r["track"])]["eer"]
        t7.append([r["group"], r["session"], r["track"], r["n_ref_speakers"], r["n_labels"],
                   fmt(100 * r["solo_wrong_s"] / r["solo_s"]), fmt(a["dur"].median(), 2), fmt(100 * a["overlap_share"].mean()),
                   *(fmt(100 * a[f"wrong_{s}"].sum() / a["solo_s"].sum()) for s in STEPS), fmt(e.mean(), 3)])

    # added after the first run: lost speakers
    spk["lost"] = spk["wrong_s"] > 0.8 * spk["solo_s"]
    lost = set(spk.loc[spk["lost"], ["session", "track", "speaker"]].itertuples(index=False, name=None))
    scored = scored.assign(lost=[x in lost for x in zip(scored["session"], scored["track"], scored["main"])])
    n_seed = scored[scored["role"] == "seed"].groupby(["session", "track", "main"]).size()
    spk["seeds"] = [int(n_seed.get((a, b, c), 0)) for a, b, c in zip(spk["session"], spk["track"], spk["speaker"])]
    t8 = []
    for name, flag in (("lost", True), ("the others", False)):
        for g, t in cols:
            x, q = pick(spk, g, t), pick(scored, g, t)
            a, b = x[x["lost"] == flag], q[q["lost"] == flag]
            tot, main_s = pick(df, g, t)["total_s"].sum(), b["main_solo_s"].sum()
            t8.append([name, f"{g} {t}", f"{len(a)} of {len(x)}", fmt(100 * a["solo_s"].sum() / x["solo_s"].sum()),
                       f"{fmt(100 * a['wrong_s'].sum() / tot)} ({fmt(100 * a['wrong_s'].sum() / x['wrong_s'].sum(), 0)} %)",
                       f"{int((a['seeds'] == 0).sum())} / {int(a['seeds'].between(1, 3).sum())} / {int((a['seeds'] > 3).sum())}",
                       *(fmt(100 * b.loc[b[f"main_wrong_{s}"], "main_solo_s"].sum() / main_s) for s in STEPS[:3])])
    t9 = [[r["group"], r["session"], r["track"], r["speaker"], fmt(r["solo_s"], 0), r["seeds"], fmt(100 * r["wrong_s"] / r["solo_s"])]
          for r in spk[spk["lost"] & (spk["solo_s"] > 5)].to_dict("records")]

    parts = ["### 1. Solo confusion by cause (points of DER, final B3 output)", "", table(["Cause", *heads], t1), "",
             "### 2. Ladder: wrongly labelled solo speech in the solo pieces", "",
             "Points of DER; in brackets % of the solo speech in the scored pieces. Before the tracking, so V6 differs from table 1.",
             "", table(["Labels", *heads], t2), "",
             "### 3. By piece length (D1 and R1 together)", "",
             "*Share*: of the solo speech in the scored pieces. *Overlap*: mean part of a piece that is not solo speech. "
             "Steps: wrong, % of the solo speech in these pieces. *Share of errors*: of all V6 errors of the group.", "",
             table(["Length", "Sessions", "Share, %", "Overlap, %", *STEPS, "Share of errors, %"], t3), "",
             "### 4. By overlap left inside the piece (D1 and R1 together)", "",
             table(["Overlap in the piece", "Sessions", "Share of solo speech, %", *STEPS], t4), "",
             "### 5. By speaker (final B3 output)", "",
             "Share: of the solo speech of the session. *Mostly labelled as*: the speaker whose label the errors get most often, with its part "
             "of this speaker's errors.", "",
             table(["Sessions", "Session", "Speaker", "Solo, s", "Share, %", "D1 wrong, %", "R1 wrong, %", "D1 mostly labelled as",
                    "R1 mostly labelled as"], t5), "",
             "### 6. Same two speakers in different sessions: EER of the CLR", "",
             "Pieces of at least 1 s of these two speakers only (number of pieces in brackets; at least 8 each). "
             "Same voices, different recording.", "", table(["Pair", "Sessions", "Session", "D1", "R1"], t6), "",
             "### 7. Per recording", "",
             "Wrong: % of the solo speech, final output. Steps: wrong, % of the solo speech in the scored pieces. EER: mean over the speaker pairs.", "",
             table(["Sessions", "Session", "Track", "Ref. speakers", "Labels", "Wrong, %", "Median piece, s", "Overlap in the pieces, %",
                    *STEPS, "EER per speaker pair"], t7), "",
             "### 8. Added after the first run: lost speakers", "",
             "*Points*: their part of the solo confusion in points of DER (final output), in brackets % of it. *Seeds*: number of these speakers "
             "with no / 1–3 / more than 3 seed pieces. Steps: main-speaker time with a wrong label, % (pieces, before the tracking).", "",
             table(["Speakers", "Sessions", "Number", "Share of solo speech, %", "Points", "Seeds 0 / 1–3 / >3", *STEPS[:3]], t8), "",
             "Lost speakers with more than 5 s of solo speech:", "",
             table(["Sessions", "Session", "Track", "Speaker", "Solo, s", "Seed pieces", "Wrong, % (final)"], t9)]
    obs = f"{OBSERVATIONS}\n\n(added after review)\n"
    if OUT_MD.is_file() and OBSERVATIONS in (old := OUT_MD.read_text(encoding="utf-8")):
        obs = old[old.index(OBSERVATIONS):]
    OUT_MD.write_text("\n".join([
        "# Why solo speech gets the wrong label", "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/solo_error_check.py` (variant {args.variant} "
        f"through B3, D1 and R1). An analysis that uses the reference, not a system result.", "",
        "```", __doc__.split("Writes results/")[0].strip(), "```", "", "## Results", "", *parts, "", obs.rstrip(), ""]),
        encoding="utf-8")
    print("\n" + "\n".join(parts))


if __name__ == "__main__":
    main()
