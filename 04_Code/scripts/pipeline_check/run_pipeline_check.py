"""Test run of the chain on one real recording, up to the speaker-clustering output (the candidate list).

Order: load the track (48 kHz) -> first N minutes -> 16 kHz -> oracle VAD -> Wiener filter ->
(overlap regions -> SepFormer on them) -> MFCC -> BIC pieces -> GMM scores -> AHC -> candidate list.
The next block (overlap assignment, tracking, timeline) is NOT run here.

Overlap regions:
  --overlaps none    no overlap information (only the oracle VAD, a valid system input); no SepFormer
  --overlaps oracle  where two or more TextGrid tiers are active (development only, an upper bound, never
                     a system result) + SepFormer (speechbrain/sepformer-whamr16k) on those regions.
                     Needs torchaudio + speechbrain (separate environment) and, on first use, internet.

Checks written to checks_report.md / checks.csv (reference = the speaker tiers of the same TextGrid):
  - BIC pieces: purity, boundary recall/precision (reference changes inside solo segments, +-0.375 s)
  - CLR: EER on same/different-speaker piece pairs, with the cosine of mean MFCCs as baseline; histogram
  - AHC: K vs true K, cluster purity / speaker coverage, DER on solo speech vs the one-speaker floor
  - theta sweep (K and solo DER), merge CLR per step
  - candidate list: required fields, scores, streams per region, coverage of the VAD speech per kind
  - streams (oracle run): is each stream's label one of the speakers active in its region; stream checks
    of the clustering; cluster vs score mode (agreement of the solo labels)

Usage (from the Code folder):
    python scripts/pipeline_check/run_pipeline_check.py --session 20260923-2 --track D1 --minutes 5
    <venv python> scripts/pipeline_check/run_pipeline_check.py --session 20260923-2 --track D1 --minutes 5 --overlaps oracle
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from ahc_clustering import AhcClusterer, cut  # noqa: E402
from bic_segmentation import BicSegmenter, solo_segments  # noqa: E402
from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm  # noqa: E402
from speaker_candidates import (REQUIRED, CandidateBuilder, extend_with_streams, recording_mfcc,  # noqa: E402
                                stream_features, streams_from_regions)
from src.analysis_utils import (count_profile, der, der_percent, find_file, make_out_dir, merge,  # noqa: E402
                                read_textgrid, save_settings, setup_console, speaker_intervals, union)
from wiener_filter import adaptive_wiener_filter  # noqa: E402

FS = 16000
from src.config import DATASET_ROOT as DATA_ROOT  # noqa: E402  (--data-root, EAR1_DATASET_ROOT or src/config.py)
from src.config import SET_FOLDERS  # noqa: E402
OUT_ROOT = CODE / "outputs" / "pipeline_check"
THETAS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
# This check was designed for the first clustering setting; it is passed explicitly, so a change of
# the module defaults does not change the check.
FIRST_LAMBDA = 1.0
FIRST_AHC = dict(method="readapt", theta_mode="absolute", k_min=2, k_max=8)
TOL = 0.375                # boundary tolerance in s (half a window hop)
MODEL = "speechbrain/sepformer-whamr16k"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True)
    p.add_argument("--track", default="D1", choices=("D1", "R1"))
    p.add_argument("--minutes", type=float, default=5.0, help="first N minutes (0 = whole recording)")
    p.add_argument("--overlaps", default="none", choices=("none", "oracle"))
    p.add_argument("--stream-mode", default="both", choices=("cluster", "score", "both"))
    p.add_argument("--wiener-floor", type=float, default=0.3, help="Wiener gain floor (team's value 0.3)")
    p.add_argument("--ubm", type=Path, default=CODE / "ubm_512.pkl")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--no-sweep", action="store_true", help="skip the theta sweep")
    return p.parse_args()


# ============================================================================ helpers

def session_folder(root: Path, session: str) -> Path:
    for name in SET_FOLDERS:
        if (root / name / session).is_dir():
            return root / name / session
    raise SystemExit(f"Session {session} not found under {root} ({', '.join(SET_FOLDERS)})")


def clip(intervals, end):
    return [(max(0.0, s), min(e, end)) for s, e in intervals if min(e, end) > max(0.0, s)]


def overlap_time(intervals, s, e) -> float:
    if not intervals:
        return 0.0
    a = np.asarray(intervals, dtype=float)
    return float(np.clip(np.minimum(a[:, 1], e) - np.maximum(a[:, 0], s), 0, None).sum())


def speaker_times(ref: dict, s: float, e: float) -> dict:
    return {spk: overlap_time(ivs, s, e) for spk, ivs in ref.items()}


def intersect(intervals, cover):
    """Parts of `intervals` inside `cover` (both lists of (start, end))."""
    out = []
    for s, e in intervals:
        for a, b in cover:
            lo, hi = max(s, a), min(e, b)
            if hi > lo:
                out.append((lo, hi))
    return merge(out)


def eer(scores, same) -> float:
    s, y = np.asarray(scores, float), np.asarray(same, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.all() or not y.any():
        return float("nan")
    ys = y[np.argsort(-s)]
    frr = 1 - np.cumsum(ys) / y.sum()                   # same-speaker pairs rejected
    far = np.cumsum(~ys) / (~y).sum()                   # different-speaker pairs accepted
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2)


def solo_der(clusters, ref: dict) -> dict:
    """DER of the clustering labels on the solo pieces only, and the one-speaker floor on the same time."""
    lab = [(s, e, spk) for s, e, spk in clusters.segments_list()]
    cover = merge((s, e) for s, e, _ in lab)
    ref_in = {k: intersect(v, cover) for k, v in ref.items()}
    hyp = {}
    for s, e, spk in lab:
        hyp.setdefault(spk, []).append((s, e))
    res = der_percent(der(ref_in, hyp))
    floor = der_percent(der(ref_in, {"one": cover}))
    return {"DER": res["DER"], "miss": res["miss"], "FA": res["FA"], "confusion": res["confusion"],
            "floor_DER": floor["DER"], "scored_s": sum(e - s for s, e in cover)}


def run_tag(args) -> str:
    return f"{args.session}_{args.track}_{'full' if not args.minutes else f'{args.minutes:g}min'}_{args.overlaps}"


def load_track(args, cache: Path, tag: str):
    """Track audio (first N minutes) at 16 kHz, reference + oracle VAD from its TextGrid, Wiener output.

    Returns (wav path, duration in s, reference {speaker: intervals}, VAD intervals, Wiener audio).
    The Wiener output is cached; the reference is used for the checks only.
    """
    sdir = session_folder(args.data_root, args.session)
    wav = find_file(sdir, args.track, ".wav")
    info = sf.info(str(wav))
    frames = int(args.minutes * 60 * info.samplerate) if args.minutes else -1
    audio, fs = sf.read(str(wav), dtype="float32", frames=frames)
    g = np.gcd(fs, FS)
    audio16 = resample_poly(audio, FS // g, fs // g).astype(np.float32)
    dur = len(audio16) / FS
    print(f"{tag}: {wav.name} {fs} Hz -> {FS} Hz, {dur:.1f} s")

    tg = read_textgrid(find_file(sdir, args.track, ".TextGrid"))
    ref = {k: v for k, v in speaker_intervals(tg, end=dur).items() if v}
    vad = clip(union(ref), dur)

    wpath = cache / f"{tag.rsplit('_', 1)[0]}_wiener{args.wiener_floor:g}.npy"
    if wpath.is_file():
        wiener16 = np.load(wpath)
    else:
        wiener16, _ = adaptive_wiener_filter(audio16, FS, vad, minimum_gain=args.wiener_floor)
        np.save(wpath, wiener16)
    return wav, dur, ref, vad, wiener16


def oracle_overlaps(ref: dict) -> list:
    """Where two or more reference speakers are active (development only, an upper bound)."""
    bounds, counts = count_profile(ref)
    return merge((a, b) for a, b, c in zip(bounds[:-1], bounds[1:], counts) if c >= 2)


def plot(path, fn):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        fn(ax)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
    except Exception as exc:                            # plots are a convenience only
        print(f"  (plot {path.name} skipped: {exc})")


# ============================================================================ checks

def bic_metrics(seg, ref, solo):
    """Purity and boundary recall/precision of the BIC pieces; also the majority speaker per piece."""
    pieces = seg.pieces
    maj, pure_t, speech_t, low = [], 0.0, 0.0, 0
    for r in pieces.itertuples(index=False):
        st = speaker_times(ref, r.start_s, r.end_s)
        best = max(st, key=st.get) if st else ""
        tot = sum(st.values())
        maj.append(best)
        pure_t += st.get(best, 0.0)
        speech_t += tot
        low += int(tot > 0 and st[best] / tot < 0.95)
    purity = pure_t / speech_t if speech_t else float("nan")

    # reference speaker changes inside solo segments, and piece boundaries inside solo segments
    changes = []
    for s, e in solo:
        bounds = sorted({b for ivs in ref.values() for iv in ivs for b in iv if s + 1e-3 < b < e - 1e-3})
        for b in bounds:
            before = {k for k, v in ref.items() if overlap_time(v, b - 0.02, b) > 0}
            after = {k for k, v in ref.items() if overlap_time(v, b, b + 0.02) > 0}
            if before and after and before != after:
                changes.append(b)
    cuts = []
    for sid, g in pieces.groupby("seg_id"):
        cuts += g.sort_values("start_s")["start_s"].tolist()[1:]
    recall = np.mean([any(abs(c - b) <= TOL for c in cuts) for b in changes]) if changes else float("nan")
    precision = np.mean([any(abs(c - b) <= TOL for b in changes) for c in cuts]) if cuts else float("nan")
    m = {"pieces": len(pieces), "purity": purity, "low": low, "changes": changes, "cuts": len(cuts),
         "recall": recall, "precision": precision}
    return m, maj


def bic_checks(seg, ref, solo, rows, report):
    m, maj = bic_metrics(seg, ref, solo)
    rows += [("bic", "pieces", m["pieces"]), ("bic", "purity_time_weighted", m["purity"]),
             ("bic", "pieces_below_95pct_purity", m["low"]), ("bic", "ref_changes_in_solo", len(m["changes"])),
             ("bic", "boundary_recall_0.375s", m["recall"]), ("bic", "boundary_precision_0.375s", m["precision"])]
    report.append("## BIC pieces\n")
    report.append(f"- pieces: {m['pieces']} in {len(solo)} solo segments "
                  f"(short segments: {int((seg.segments['status'] == 'short').sum())})")
    report.append(f"- purity (time of the majority reference speaker / speech time): **{m['purity']:.3f}**; "
                  f"pieces below 95 %: {m['low']}")
    report.append(f"- reference speaker changes inside solo segments: {len(m['changes'])}; "
                  f"piece boundaries: {m['cuts']}")
    report.append(f"- boundary recall (within ±{TOL} s): **{m['recall']:.3f}**; precision: {m['precision']:.3f}\n")
    return maj


def pair_scores(scores, mfcc, scorer, seg, maj):
    """CLR and cosine of mean MFCCs for every pair of scored solo pieces, and same/different speaker."""
    pcs = scores.pieces
    solo = (pcs["kind"] == "solo").to_numpy() & pcs["scored"].to_numpy(bool)
    idx = np.flatnonzero(solo)
    clr = scores.clr.to_numpy(float)
    x = mfcc[:, scorer.columns]
    means = np.array([x[int(r.frame_start):int(r.frame_end)].mean(axis=0)
                      for r in seg.pieces.itertuples(index=False)])
    s_clr, s_cos, same = [], [], []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if not maj[i] or not maj[j]:
                continue
            s_clr.append(clr[i, j])
            mi, mj = means[i], means[j]
            s_cos.append(float(mi @ mj / (np.linalg.norm(mi) * np.linalg.norm(mj) + 1e-12)))
            same.append(maj[i] == maj[j])
    return s_clr, s_cos, same, solo, idx


def clr_checks(scores, mfcc, scorer, seg, maj, out_dir, rows, report):
    pcs = scores.pieces
    s_clr, s_cos, same, solo, idx = pair_scores(scores, mfcc, scorer, seg, maj)
    e_clr, e_cos = eer(s_clr, same), eer(s_cos, same)
    rows += [("clr", "pairs", len(same)), ("clr", "same_pairs", int(np.sum(same))),
             ("clr", "EER_CLR", e_clr), ("clr", "EER_cosine_mean_mfcc", e_cos),
             ("gmm", "median_mean_alpha", float(np.nanmedian(pcs.loc[solo, "mean_alpha"]))),
             ("gmm", "median_ubm_loglik_per_frame", float(np.nanmedian(pcs.loc[solo, "ubm_avg_loglik"])))]
    report.append("## Speaker comparison (GMM, CLR)\n")
    report.append(f"- scored solo pieces: {len(idx)}; pairs: {len(same)} ({int(np.sum(same))} same speaker)")
    report.append(f"- EER of CLR: **{e_clr:.3f}**; baseline EER, cosine of mean MFCCs: {e_cos:.3f} (lower is better)")
    report.append(f"- median mean_alpha (how far piece models moved from the UBM): "
                  f"{np.nanmedian(pcs.loc[solo, 'mean_alpha']):.3f}; median UBM log-likelihood per frame: "
                  f"{np.nanmedian(pcs.loc[solo, 'ubm_avg_loglik']):.2f}\n")
    s_arr, y_arr = np.asarray(s_clr), np.asarray(same, bool)
    plot(out_dir / "clr_histogram.png", lambda ax: (
        ax.hist(s_arr[y_arr], bins=40, alpha=0.6, density=True, label="same speaker"),
        ax.hist(s_arr[~y_arr], bins=40, alpha=0.6, density=True, label="different speakers"),
        ax.set_xlabel("CLR"), ax.set_ylabel("density"), ax.legend(), ax.set_title("CLR of solo piece pairs")))


def ahc_checks(clusters, ref, mode, rows, report):
    pcs = clusters.pieces
    solo = pcs[(pcs["kind"] == "solo") & (pcs["speaker"] != "")]
    spk_names = sorted(ref)
    M = np.zeros((clusters.k, len(spk_names)))
    for r in solo.itertuples(index=False):
        st = speaker_times(ref, r.start_s, r.end_s)
        c = int(r.speaker[3:]) - 1
        for j, k in enumerate(spk_names):
            M[c, j] += st[k]
    purity = M.max(axis=1).sum() / M.sum() if M.sum() else float("nan")
    coverage = M.max(axis=0).sum() / M.sum() if M.sum() else float("nan")
    true_k = sum(1 for k in spk_names if M[:, spk_names.index(k)].sum() > 1.0)
    d = solo_der(clusters, ref)
    rows += [(f"ahc_{mode}", "K", clusters.k), (f"ahc_{mode}", "true_K_in_solo_speech", true_k),
             (f"ahc_{mode}", "cluster_purity", purity), (f"ahc_{mode}", "speaker_coverage", coverage)]
    rows += [(f"ahc_{mode}", f"solo_{k}", v) for k, v in d.items()]
    report.append(f"## Clustering ({mode})\n")
    report.append(f"- K = **{clusters.k}** (θ alone: {clusters.settings.get('k_theta')}); reference speakers with "
                  f"> 1 s of solo speech: {true_k}")
    report.append(f"- cluster purity: {purity:.3f}; speaker coverage: {coverage:.3f}")
    report.append(f"- DER on solo speech: **{d['DER']:.1f} %** (miss {d['miss']:.1f}, FA {d['FA']:.1f}, "
                  f"confusion {d['confusion']:.1f}); one-speaker floor on the same speech: {d['floor_DER']:.1f} % "
                  f"({d['scored_s']:.0f} s scored)")
    report.append(f"- pieces: seed {int((pcs['role'] == 'seed').sum())}, assigned "
                  f"{int((pcs['role'] == 'assigned').sum())}, unscored {int((pcs['role'] == 'unscored').sum())}\n")
    return M


def sweep(scorer, mfcc, seg, scores, ref, mode, out_dir, rows, report, history):
    res = []
    for th in THETAS:
        cl = AhcClusterer(scorer, theta=th, **FIRST_AHC).cluster(mfcc, seg, scores)
        d = solo_der(cl, ref)
        res.append((th, cl.k, d["DER"], d["confusion"]))
        rows.append((f"sweep_{mode}", f"theta={th:g}", f"K={cl.k} DER={d['DER']:.1f}"))
    report.append(f"## θ sweep ({mode})\n")
    report.append("| θ | K | solo DER % | confusion % |\n| --- | --- | --- | --- |")
    report += [f"| {th:g} | {k} | {dd:.1f} | {cf:.1f} |" for th, k, dd, cf in res]
    report.append("")
    grid = np.linspace(-3, 3, 121)
    ks = [cut(history, g, n_items=len(history) + 1) for g in grid] if len(history) else []
    plot(out_dir / f"theta_K_{mode}.png", lambda ax: (ax.plot(grid, ks), ax.set_xlabel("θ"), ax.set_ylabel("K"),
                                                      ax.set_title("speakers vs stop threshold")))
    plot(out_dir / f"merge_clr_{mode}.png", lambda ax: (ax.plot(history["step"], history["clr"], ".-"),
                                                        ax.axhline(0, color="grey", lw=0.8),
                                                        ax.set_xlabel("merge step"), ax.set_ylabel("CLR at merge"),
                                                        ax.set_title("merge history")))


def candidate_checks(cands, clusters, vad, mode, rows, report):
    c = cands.candidates
    k = clusters.k
    ok = all(all(f in x for f in REQUIRED) and len(x["speaker_scores"]) == k
             and np.all(np.isfinite(x["speaker_scores"])) and x["end_time"] > x["start_time"] >= 0 for x in c)
    groups = pd.Series([x["overlap_group"] for x in c if x["overlap_group"] is not None]).value_counts()
    max_group = int(groups.max()) if len(groups) else 0
    vad_s = sum(e - s for s, e in vad)
    covered = intersect(merge((x["start_time"], x["end_time"]) for x in c), vad)
    cov_s = sum(e - s for s, e in covered)
    kinds = pd.DataFrame([{"kind": x["kind"], "dur": x["end_time"] - x["start_time"]} for x in c])
    per = kinds.groupby("kind")["dur"].agg(["count", "sum"]) if len(kinds) else pd.DataFrame()
    rows += [(f"cand_{mode}", "structure_ok", ok), (f"cand_{mode}", "max_streams_per_region", max_group),
             (f"cand_{mode}", "vad_coverage", cov_s / vad_s if vad_s else float("nan"))]
    rows += [(f"cand_{mode}", f"{kd}_count_seconds", f"{int(r['count'])} / {r['sum']:.1f}") for kd, r in per.iterrows()]
    report.append(f"## Candidate list ({mode}) — the speaker-clustering output\n")
    report.append(f"- structure (required fields, {k} finite scores each, valid times): **{'OK' if ok else 'FAIL'}**; "
                  f"max streams per overlap region: {max_group} (K = {k})")
    report.append(f"- VAD speech covered by candidates: **{100 * cov_s / vad_s:.1f} %** of {vad_s:.0f} s")
    report.append("- per kind: " + ", ".join(f"{kd} {int(r['count'])} ({r['sum']:.1f} s)" for kd, r in per.iterrows()))
    if cands.warnings:
        report.append("- warnings: " + "; ".join(cands.warnings))
    report.append("")


def stream_checks(cands, clusters, M, ref, mode, rows, report):
    spk_names = sorted(ref)
    to_ref = {f"spk{c + 1}": spk_names[int(np.argmax(M[c]))] for c in range(clusters.k) if M[c].sum() > 0}
    right, n, both, groups = 0, 0, 0, {}
    for x in cands.candidates:
        if x["kind"] != "stream":
            continue
        lab = x["cluster_speaker"] if x.get("cluster_speaker") is not None else int(np.argmax(x["speaker_scores"]))
        mapped = to_ref.get(f"spk{lab + 1}")
        active = {k for k, v in ref.items() if overlap_time(v, x["start_time"], x["end_time"]) > 0.05}
        n += 1
        right += int(mapped in active)
        groups.setdefault(x["overlap_group"], []).append((mapped, active))
    for g, members in groups.items():
        if len(members) == 2:
            both += int(members[0][0] != members[1][0] and all(m in a for m, a in members))
    two = sum(1 for m in groups.values() if len(m) == 2)
    rows += [(f"streams_{mode}", "streams", n), (f"streams_{mode}", "label_is_active_speaker", right / n if n else np.nan),
             (f"streams_{mode}", "regions_both_streams_right", both / two if two else np.nan)]
    diag = clusters.settings.get("streams") or {}
    report.append(f"## Streams ({mode})\n")
    report.append(f"- streams with a candidate: {n}; label maps to a reference speaker active in the region: "
                  f"**{right}/{n}**; regions where both streams are right and different: {both}/{two}")
    if diag:
        report.append(f"- clustering stream checks: {json.dumps(diag)}")
    report.append("")


def agreement(cl_a, cl_b) -> float:
    a = cl_a.pieces[(cl_a.pieces["kind"] == "solo") & (cl_a.pieces["speaker"] != "")].set_index("piece_id")
    b = cl_b.pieces[(cl_b.pieces["kind"] == "solo") & (cl_b.pieces["speaker"] != "")].set_index("piece_id")
    common = a.index.intersection(b.index)
    if not len(common):
        return float("nan")
    la, lb = a.loc[common, "speaker"], b.loc[common, "speaker"]
    dur = (a.loc[common, "end_s"] - a.loc[common, "start_s"]).to_numpy()
    ua, ub = sorted(la.unique()), sorted(lb.unique())
    C = np.zeros((len(ua), len(ub)))
    for x, y, d in zip(la, lb, dur):
        C[ua.index(x), ub.index(y)] += d
    r, c = linear_sum_assignment(C, maximize=True)
    return float(C[r, c].sum() / C.sum())


# ============================================================================ main

def main():
    setup_console()
    args = parse_args()
    tag = run_tag(args)
    out_dir = make_out_dir(OUT_ROOT / tag)
    cache = make_out_dir(OUT_ROOT / "cache")
    timing, rows, report = {}, [], [f"# Pipeline check: {tag}\n"]
    t0 = time.time()

    def lap(name):
        nonlocal t0
        timing[name] = round(time.time() - t0, 1)
        print(f"  {name}: {timing[name]} s", flush=True)
        t0 = time.time()

    # 1-3. audio at 16 kHz, oracle VAD + reference, Wiener filter
    wav, dur, ref, vad, wiener16 = load_track(args, cache, tag)
    lap("load_wiener")

    # 4-5. overlap regions and SepFormer
    overlaps, regions = [], None
    if args.overlaps == "oracle":
        overlaps = oracle_overlaps(ref)
        spath = cache / f"{tag.rsplit('_', 1)[0]}_sepformer_oracle.npz"
        if spath.is_file():
            with np.load(spath) as z:
                regions = [{"start": float(s), "end": float(e), "fs": FS, "sources": z[f"r{i}"]}
                           for i, (s, e) in enumerate(zip(z["starts"], z["ends"]))]
        else:
            from sepformer_separation import SepformerSeparator
            sep = SepformerSeparator(MODEL, savedir=str(CODE / "data" / "pretrained_models"))
            regions = sep.separate_regions(wiener16, FS, overlaps, context=0.5)
            np.savez(spath, starts=[r["start"] for r in regions], ends=[r["end"] for r in regions],
                     **{f"r{i}": r["sources"] for i, r in enumerate(regions)})
        lap("sepformer")

    # 6. features
    mfcc, stats = recording_mfcc(wiener16, 20)
    lap("mfcc")

    # 7. BIC
    solo = solo_segments(vad, overlaps)
    seg = BicSegmenter(lam=FIRST_LAMBDA).segment(mfcc, solo, duration_s=dur)
    seg.save(out_dir / "bic", tag)
    lap("bic")
    for w in seg.warnings:
        print("  warning (bic):", w)

    # 8. streams
    sset = None
    if regions is not None:
        sset = stream_features(streams_from_regions(regions), stats)
        for w in sset.warnings:
            print("  warning (streams):", w)

    # 9-10. GMM, AHC, candidates per stream mode
    ubm = load_ubm(args.ubm)
    scorer = GmmSpeakerScorer(ubm)
    modes = ["solo"] if sset is None else (["cluster", "score"] if args.stream_mode == "both" else [args.stream_mode])
    results = {}
    maj = None
    for mode in modes:
        if mode == "cluster":
            xm, sm = extend_with_streams(mfcc, seg, sset)
        else:
            xm, sm = mfcc, seg
        scores = scorer.score(xm, sm)
        lap(f"gmm_{mode}")
        clusters = AhcClusterer(scorer, theta=0.0, **FIRST_AHC).cluster(xm, sm, scores)
        lap(f"ahc_{mode}")
        cands = CandidateBuilder(scorer, stream_mode="cluster" if mode == "cluster" else "score").build(
            clusters, sm, xm, vad, sset)
        lap(f"candidates_{mode}")
        mdir = out_dir / mode
        scores.save(mdir, tag)
        clusters.save(mdir, tag)
        cands.save(mdir, tag)
        for w in scores.warnings + clusters.warnings:
            print(f"  warning ({mode}):", w)
        results[mode] = (xm, sm, scores, clusters, cands)

    # checks
    first = modes[0]
    xm, sm, scores, clusters, cands = results[first]
    report.append(f"Recording: {wav.name}, {dur:.0f} s; VAD speech {sum(e - s for s, e in vad):.0f} s; "
                  f"overlap regions: {args.overlaps} ({len(overlaps)}); Wiener floor {args.wiener_floor}; "
                  f"UBM {args.ubm.name} (K = {ubm.n_components}, D = {ubm.dim})\n")
    maj = bic_checks(seg, ref, solo, rows, report)
    clr_checks(results[first][2], mfcc, scorer, seg, maj, out_dir, rows, report)
    for mode in modes:
        xm, sm, scores, clusters, cands = results[mode]
        M = ahc_checks(clusters, ref, mode, rows, report)
        if not args.no_sweep:
            sweep(scorer, xm, sm, scores, ref, mode, out_dir, rows, report, clusters.history)
        candidate_checks(cands, clusters, vad, mode, rows, report)
        if sset is not None:
            stream_checks(cands, clusters, M, ref, mode, rows, report)
    if len(modes) == 2:
        a = agreement(results["cluster"][3], results["score"][3])
        rows.append(("modes", "solo_label_agreement_cluster_vs_score", a))
        report.append(f"## cluster vs score\n\n- solo labels agree (after matching names, time-weighted): **{a:.3f}**\n")
    lap("checks")

    report.append("## Run time (s)\n\n" + ", ".join(f"{k} {v}" for k, v in timing.items()))
    (out_dir / "checks_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    pd.DataFrame(rows, columns=["section", "check", "value"]).to_csv(out_dir / "checks.csv", index=False)
    save_settings(out_dir, __file__, args)
    print(f"\nReport: {out_dir / 'checks_report.md'}")


if __name__ == "__main__":
    main()
