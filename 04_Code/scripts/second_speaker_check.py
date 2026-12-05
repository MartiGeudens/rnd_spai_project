"""Diagnostic: where does the second speaker get lost?

Splits the DER of a saved run (default: V6, trainset detector 0.5, through B3) by cause, on the tune sessions.
The reference is used to sort the errors, so this is an analysis, not a system result. Nothing is re-run except
the B3 functions on the saved candidate lists; their timeline must equal the saved one, and the error seconds
must add up to the DER scorer's, otherwise the script stops.

The timeline is cut wherever a reference speaker, a system label or a detected overlap region starts or stops.
N_ref / N_hyp = number of reference speakers / system labels in a piece. "Detected" = inside a detected region.

Error causes (they add up to the DER):
  miss        overlap not detected         N_ref >= 2 outside the detected regions: the second speaker
              one label in the region      N_ref >= 2 in a detected region, but both streams carry the same label
              third and further speakers   N_ref >= 3: the pipeline gives at most two labels
              no label                     speech without any label
  confusion   solo speech / solo speech inside a detected region / undetected overlap / detected overlap
              each split into: the speaker has a cluster of their own (wrong label chosen), or has none
  false alarm in detected regions with one speaker / elsewhere

Labels inside detected overlap are compared with simple rules that use no separated streams:
  random pair       two different clusters at random (expected value)
  most talkative    the two clusters with the most solo speech
  neighbours        the two different speakers who talk nearest in time to the region (final labels)
  attainable        the reference speakers of the piece who have a cluster (upper limit)

What each cause can give, in DER points (the label pairing of the scorer stays fixed):
  labels            detected overlap gets the attainable labels
  detection         every overlap is detected with exact boundaries, and its labels are as often right as in the
                    detected regions today (an estimate: the missed overlaps may be harder)
  both              every overlap gets the attainable labels
  solo labels       solo speech gets the attainable labels

Fixed before the first run: a cause counts as worth working on when its value is at least 3 points on D1 and R1.

Added after the first run (it does not enter the criterion): the DER when the labels inside the detected regions are
replaced by a rule and everything else stays as B3 gives it, also on the saved candidate lists of the lower detector
thresholds. The rules use no reference. "One label" gives a region only the speaker who talks nearest in time, so it
shows what the overlap handling adds at all; "Hungarian kept" keeps the assignment of B3's first step.

Writes results/second_speaker_check.csv (per recording), results/second_speaker_check_rules.csv (the added table) and results/second_speaker_check.md (a hand-written
"## Observations" section is kept on rebuild).

Usage (from the Code folder):
    python scripts/second_speaker_check.py
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
from candidates_to_rttm import candidate_label, load_candidates  # noqa: E402
from overlap_assignment import assign_overlap_speakers  # noqa: E402
from run_candidate_tests import timeline_path  # noqa: E402
from speaker_tracking import track_speakers_over_time  # noqa: E402
from src.analysis_utils import der, der_percent, inside, merge, setup_console  # noqa: E402
from src.config import OUTPUTS_DIR, RESULTS_DIR, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference, load_uem  # noqa: E402
from stopping_rule_study import fmt, table  # noqa: E402
from timeline_builder import build_speaker_timeline  # noqa: E402

PIPELINE_DIR = OUTPUTS_DIR / "pipeline_ovl_trainset_t050"
OUT_CSV, OUT_MD = RESULTS_DIR / "second_speaker_check.csv", RESULTS_DIR / "second_speaker_check.md"
OUT_RULES = RESULTS_DIR / "second_speaker_check_rules.csv"
THRESHOLD_DIRS = {0.5: "pipeline_ovl_trainset_t050", 0.35: "pipeline_ovl_trainset_t035",
                  0.25: "pipeline_ovl_trainset_t025"}
REGION_RULES = ("B3 final", "one label", "Hungarian kept", "most talkative", "neighbours")
OBSERVATIONS = "## Observations"
BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, np.inf)]
RULES = ("candidate list", "Hungarian", "B3 final", "random pair", "most talkative", "neighbours", "attainable")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline-dir", type=Path, default=PIPELINE_DIR)
    p.add_argument("--variant", default="V6")
    return p.parse_args()


def run_b3(cands: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """B3 with the settings of main.py: (assigned, tracked, timeline)."""
    assigned = assign_overlap_speakers(cands, minimum_score=None, minimum_margin=None)
    tracked = track_speakers_over_time(assigned, switch_penalty=0.25, temperature=1.0,
                                       use_hungarian_hint=True, hungarian_hint_strength=0.10)
    return assigned, tracked, build_speaker_timeline(tracked, merge_gap_seconds=0.0, label_prefix="SPEAKER",
                                                     include_rejected=False)


def label_matrix(mid: np.ndarray, k: int, items) -> np.ndarray:
    """(k, n_pieces) 0/1: label active in the piece; items = (label, start, end)."""
    iv = defaultdict(list)
    for lab, s, e in items:
        iv[int(lab)].append((float(s), float(e)))
    return np.array([inside(mid, merge(iv[j])) if iv[j] else np.zeros(len(mid)) for j in range(k)], dtype=float)


def neighbour_pairs(regions, tracked, n: int = 2) -> list[tuple]:
    """Per region the n different labels whose solo speech is nearest in time: (label, start, end)."""
    solo = [(int(c["tracked_speaker"]), float(c["start_time"]), float(c["end_time"]))
            for c in tracked if c["overlap_group"] is None]
    out = []
    for s, e in regions:
        near = sorted(solo, key=lambda x: max(s - x[2], x[1] - e, 0.0))
        found = []
        for lab, _, _ in near:
            if lab not in found:
                found.append(lab)
            if len(found) == n:
                break
        out += [(lab, s, e) for lab in found]
    return out


def one(pipeline_dir: Path, variant: str, session: str, track: str) -> tuple[dict, list[dict]]:
    cands = load_candidates(pipeline_dir, session, track, variant)
    k = len(cands[0]["speaker_scores"])
    assigned, tracked, timeline = run_b3(cands)
    saved = [ln.split() for ln in timeline_path(pipeline_dir, session, track, variant)
             .read_text(encoding="utf-8").splitlines() if ln.strip()]
    ours = [[f"{t['start_time']:.3f}", f"{t['end_time']:.3f}", t["speaker_label"]] for t in timeline]
    if ours != [ln[:3] for ln in saved]:
        raise SystemExit(f"{session} {track}: the recomputed B3 timeline differs from the saved one")

    ref = {n: merge(v) for n, v in load_reference(track, session).items() if v}
    names = sorted(ref)
    uem = load_uem(track, session)
    b1 = pd.read_csv(pipeline_dir / session / track / "b1" / "overlap_regions.csv")
    regions = merge(list(zip(b1["start"], b1["end"])))
    hyp_items = [(int(ln[2].split("_")[1]), float(ln[0]), float(ln[1])) for ln in saved]
    streams = [c for c in cands if c["overlap_group"] is not None]

    cuts = {*uem, *(b for v in ref.values() for iv in v for b in iv), *(b for iv in regions for b in iv),
            *(b for _, s, e in hyp_items for b in (s, e)),
            *(float(c[f]) for c in cands for f in ("start_time", "end_time"))}
    t = np.array(sorted(c for c in cuts if uem[0] <= c <= uem[1]))
    mid, w = 0.5 * (t[:-1] + t[1:]), np.diff(t)
    R = np.array([inside(mid, ref[n]) for n in names], dtype=float)
    H = label_matrix(mid, k, hyp_items)
    det = np.asarray(inside(mid, regions), dtype=bool) if regions else np.zeros(len(mid), dtype=bool)
    nr, nh = R.sum(axis=0), H.sum(axis=0)

    # the scorer's pairing of labels and reference speakers; everything below keeps it fixed
    pair = {int(h): int(r) for r, h in zip(*linear_sum_assignment((R * w) @ H.T, maximize=True))
            if ((R[r] * H[h]) * w).sum() > 0}
    P = np.zeros((k, len(names)))                       # label h stands for reference speaker r
    for h, r in pair.items():
        P[h, r] = 1.0
    right = lambda M: np.minimum((P.T @ M) * R, 1.0).sum(axis=0)  # noqa: E731  correct labels per piece
    ok = right(H)
    has_cluster = (R * P.sum(axis=0)[:, None]).sum(axis=0)        # active reference speakers with a cluster

    ov, solo = nr >= 2, nr == 1
    sec = lambda x: float((w * x).sum())  # noqa: E731
    row = {"session": session, "track": track, "n_ref_speakers": len(names), "n_labels": k, "n_paired": len(pair),
           "total_s": sec(nr), "solo_s": sec(solo), "overlap_s": sec(ov), "overlap_detected_s": sec(ov & det),
           "regions_s": sec(det), "n_regions": len(regions), "n_streams": len(streams)}
    no_label = (nr >= 1) & (nh == 0)
    second = np.where(ov, np.maximum(2 - np.maximum(nh, 1), 0), 0)
    row |= {"miss_undetected": sec(second * ~det), "miss_one_label": sec(second * det),
            "miss_third": sec(np.maximum(nr - np.maximum(nh, 2), 0)), "miss_no_label": sec(no_label)}
    conf = np.minimum(nr, nh) - ok
    wrong_choice = np.maximum(np.minimum(np.minimum(nr, nh), has_cluster) - ok, 0)
    for key, where in (("solo", solo & ~det), ("solo_in_region", solo & det),
                       ("undetected", ov & ~det), ("detected", ov & det)):
        row[f"conf_{key}"] = sec(conf * where)
        row[f"conf_{key}_wrong_choice"] = sec(wrong_choice * where)
    fa = np.maximum(nh - nr, 0)
    row |= {"fa_region": sec(fa * det), "fa_other": sec(fa * ~det)}
    d = der(ref, {h: [(s, e) for x, s, e in hyp_items if x == h] for h in range(k)}, uem=uem)
    for name, ours_s in (("miss_s", sum(row[c] for c in row if c.startswith("miss_"))),
                         ("conf_s", sec(conf)), ("fa_s", row["fa_region"] + row["fa_other"])):
        if abs(ours_s - d[name]) > 1e-6 * max(1.0, d["total_s"]):
            raise SystemExit(f"{session} {track}: {name} {ours_s:.4f} s here, {d[name]:.4f} s from the scorer")
    row |= {"der_s": d["miss_s"] + d["fa_s"] + d["conf_s"]}

    # labels inside detected true overlap: correct ones out of two
    inside_ov = ov & det
    a = has_cluster
    top = talkative(tracked, k)
    items = {"candidate list": [(candidate_label(c), c["start_time"], c["end_time"]) for c in streams],
             "Hungarian": [(c["assigned_speaker"], c["start_time"], c["end_time"]) for c in assigned
                           if c["overlap_group"] is not None],
             "most talkative": [(int(h), s, e) for h in top for s, e in regions],
             "neighbours": neighbour_pairs(regions, tracked)}
    for rule in RULES:
        if rule == "B3 final":
            c, n = ok, nh
        elif rule == "random pair":
            c, n = (2.0 * a / k if k >= 2 else a), np.full(len(w), min(2.0, k))
        elif rule == "attainable":
            c, n = np.minimum(a, 2), np.minimum(a, 2)
        else:
            M = label_matrix(mid, k, items[rule])
            c, n = right(M), M.sum(axis=0)
        row[f"right_{rule}"] = sec(c * inside_ov)
        row[f"two_labels_{rule}"] = sec((n >= 2) * inside_ov)
    row["ok_undetected"] = sec(ok * (ov & ~det))
    row["ok_detected"] = sec(ok * inside_ov)
    row["attainable_undetected"] = sec(np.minimum(a, 2) * (ov & ~det))
    row["ok_solo"], row["attainable_solo"] = sec(ok * solo), sec(np.minimum(a, 1) * solo)

    # reference overlap stretches by length
    stretches = merge([(t[i], t[i + 1]) for i in np.flatnonzero(ov)])
    st = []
    for s, e in stretches:
        sel = (mid >= s) & (mid < e)
        st.append({"session": session, "track": track, "dur": e - s, "found": float((w * (sel & det)).sum())})
    return row, st


def talkative(tracked, k: int) -> np.ndarray:
    """The (up to) two labels with the most solo speech."""
    solo_s = np.zeros(k)
    for c in tracked:
        if c["overlap_group"] is None:
            solo_s[int(c["tracked_speaker"])] += float(c["end_time"]) - float(c["start_time"])
    return np.argsort(-solo_s, kind="stable")[:2]


def region_rules(variant: str) -> pd.DataFrame:
    """DER parts per threshold, recording and labelling rule of the detected regions."""
    rows = []
    for thr, name in THRESHOLD_DIRS.items():
        for session in TUNE_SESSIONS:
            for track in TRACK_DEVICES:
                base = OUTPUTS_DIR / name
                cands = load_candidates(base, session, track, variant)
                assigned, tracked, _ = run_b3(cands)
                b1 = pd.read_csv(base / session / track / "b1" / "overlap_regions.csv")
                regions = merge(list(zip(b1["start"], b1["end"])))
                ref, uem = load_reference(track, session), load_uem(track, session)
                t = [(int(c["tracked_speaker"]), c["start_time"], c["end_time"]) for c in tracked
                     if c["overlap_group"] is None]
                inner = {"B3 final": [(c["tracked_speaker"], c["start_time"], c["end_time"]) for c in tracked
                                      if c["overlap_group"] is not None],
                         "Hungarian kept": [(c["assigned_speaker"], c["start_time"], c["end_time"])
                                            for c in assigned if c["overlap_group"] is not None],
                         "one label": neighbour_pairs(regions, tracked, 1),
                         "neighbours": neighbour_pairs(regions, tracked, 2),
                         "most talkative": [(int(h), s, e) for h in
                                            talkative(tracked, len(cands[0]["speaker_scores"])) for s, e in regions]}
                for rule in REGION_RULES:
                    hyp = defaultdict(list)
                    for lab, s, e in t + inner[rule]:
                        hyp[int(lab)].append((float(s), float(e)))
                    rows.append({"threshold": thr, "session": session, "track": track, "rule": rule,
                                 **der(ref, hyp, uem=uem)})
    return pd.DataFrame(rows)


def main():
    setup_console()
    args = parse_args()
    rows, stretches = [], []
    for s in TUNE_SESSIONS:
        for tr in TRACK_DEVICES:
            r, st = one(args.pipeline_dir, args.variant, s, tr)
            rows.append(r)
            stretches += st
            print(f"{s} {tr}: B3 timeline and DER reproduced ({100 * r['der_s'] / r['total_s']:.2f} %)", flush=True)
    df, sf = pd.DataFrame(rows), pd.DataFrame(stretches)
    df.to_csv(OUT_CSV, index=False, float_format="%.4f")
    scopes = [(tr, df[df["track"] == tr], sf[sf["track"] == tr]) for tr in TRACK_DEVICES]
    pts = lambda g, x: 100 * x / g["total_s"].sum()  # noqa: E731

    def line(label, f):
        return [label, *(f(g) for _, g, _ in scopes)]

    causes = [("**Miss**", None), ("overlap not detected", "miss_undetected"),
              ("detected, both streams with the same label", "miss_one_label"),
              ("third and further speakers", "miss_third"), ("no label", "miss_no_label"), ("**Confusion**", None),
              ("solo speech", "conf_solo"), ("solo speech inside a detected region", "conf_solo_in_region"),
              ("undetected overlap (the one label)", "conf_undetected"), ("detected overlap", "conf_detected"),
              ("**False alarm**", None), ("second label in a detected region with one speaker", "fa_region"),
              ("elsewhere", "fa_other")]
    prefix = {"**Miss**": "miss_", "**False alarm**": "fa_"}
    t1 = []
    for label, key in causes:
        if key:
            def f(g, key=key):
                x = fmt(pts(g, g[key].sum()))
                wc = f"{key}_wrong_choice"
                return f"{x} ({fmt(pts(g, g[wc].sum()))})" if wc in g else x
        elif label == "**Confusion**":
            def f(g):
                cols = ["conf_solo", "conf_solo_in_region", "conf_undetected", "conf_detected"]
                return (f"**{fmt(pts(g, g[cols].sum().sum()))}** "
                        f"({fmt(pts(g, g[[c + '_wrong_choice' for c in cols]].sum().sum()))})")
        else:
            def f(g, p=prefix[label]):
                return f"**{fmt(pts(g, g[[c for c in g if c.startswith(p)]].sum().sum()))}**"
        t1.append(line(label, f))
    t1.append(line("**DER**", lambda g: f"**{fmt(pts(g, g['der_s'].sum()))}**"))

    t2 = [line("overlap, % of the speech time", lambda g: fmt(100 * g["overlap_s"].sum() / (g["solo_s"] + g["overlap_s"]).sum())),
          line("overlap detected (recall), %", lambda g: fmt(100 * g["overlap_detected_s"].sum() / g["overlap_s"].sum())),
          line("detected time that is overlap (precision), %", lambda g: fmt(100 * g["overlap_detected_s"].sum() / g["regions_s"].sum()))]
    t3 = []
    for lo, hi in BINS:
        r = [f"{lo:g}–{hi:g} s" if np.isfinite(hi) else f"{lo:g} s and longer"]
        for _, _, s in scopes:
            b = s[(s["dur"] >= lo) & (s["dur"] < hi)]
            lost = b["dur"].sum() - b["found"].sum()
            all_lost = s["dur"].sum() - s["found"].sum()
            whole = b.loc[b["found"] < 1e-9, "dur"].sum()
            r += [len(b), fmt(100 * b["dur"].sum() / s["dur"].sum()), fmt(100 * b["found"].sum() / b["dur"].sum()),
                  fmt(100 * lost / all_lost), fmt(100 * whole / all_lost)]
        t3.append(r)
    t4 = [[rule] + [x for _, g, _ in scopes for x in
                    (fmt(100 * g[f"right_{rule}"].sum() / (2 * g["overlap_detected_s"].sum())),
                     "–" if rule in ("random pair", "attainable") else
                     fmt(100 * g[f"two_labels_{rule}"].sum() / g["overlap_detected_s"].sum()))] for rule in RULES]

    def detection(g):
        q = g["ok_detected"].sum() / g["overlap_detected_s"].sum()
        return pts(g, q * (g["overlap_s"] - g["overlap_detected_s"]).sum() - g["ok_undetected"].sum())

    labels = lambda g: pts(g, (g["right_attainable"] - g["ok_detected"]).sum())  # noqa: E731
    values = [("labels in detected overlap", labels), ("detection of all overlap, labels as good as today", detection),
              ("both: every overlap detected and labelled", lambda g: labels(g) + pts(
                  g, (g["attainable_undetected"] - g["ok_undetected"]).sum())),
              ("labels of solo speech", lambda g: pts(g, (g["attainable_solo"] - g["ok_solo"]).sum()))]
    t5 = [[n, *(fmt(f(g)) for _, g, _ in scopes), "yes" if all(f(g) >= 3 for _, g, _ in scopes) else "no"]
          for n, f in values]
    t6 = [[r["session"], r["track"], r["n_ref_speakers"], f"{r['n_labels']} ({r['n_paired']})",
           fmt(100 * r["der_s"] / r["total_s"]), fmt(100 * r["overlap_s"] / (r["solo_s"] + r["overlap_s"])),
           fmt(100 * r["overlap_detected_s"] / r["overlap_s"]),
           fmt(100 * r["miss_undetected"] / r["total_s"]), fmt(100 * r["miss_one_label"] / r["total_s"]),
           *(fmt(100 * r[f"right_{x}"] / (2 * r["overlap_detected_s"])) for x in
             ("B3 final", "Hungarian", "random pair", "most talkative", "neighbours", "attainable"))] for r in rows]

    parts = ["### 1. DER by cause (points of DER)", "",
             "In brackets, for confusion: the part where the speaker has a cluster but another label was chosen; "
             "the rest belongs to speakers without a cluster of their own.", "",
             table(["Cause", *(s for s, _, _ in scopes)], t1), "",
             "### 2. Overlap detection", "", table(["", *(s for s, _, _ in scopes)], t2), "",
             "Reference overlap stretches by length. *Share*: of all overlap time. *Found*: part of their time inside "
             "detected regions. *Lost*: their part of all undetected overlap time; *whole*: the part of it in "
             "stretches that no region touches.", "",
             table(["Length", *(f"{s} {c}" for s, _, _ in scopes for c in
                                ("stretches", "share, %", "found, %", "lost, %", "whole, %"))], t3), "",
             "### 3. Labels inside detected overlap", "",
             "*Right*: correct labels out of two, in % of the detected overlap time × 2. *Two labels*: part of that "
             "time with two different labels.", "",
             table(["Rule", *(f"{s} {c}" for s, _, _ in scopes for c in ("right, %", "two labels, %"))], t4), "",
             "### 4. What each cause can give (points of DER, tune)", "",
             table(["Cause", *(s for s, _, _ in scopes), "At least 3 points on both"], t5), "",
             "### 5. Per recording", "", "Labels: number of system labels (paired with a reference speaker by the scorer). "
             "The last six columns are *right, %* inside detected overlap.", "",
             table(["Session", "Track", "Ref. speakers", "Labels", "DER %", "Overlap, %", "Detected, %",
                    "Miss: not detected", "Miss: one label", "B3 final", "Hungarian", "Random pair", "Most talkative",
                    "Neighbours", "Attainable"], t6)]
    rules = region_rules(args.variant)
    rules.to_csv(OUT_RULES, index=False, float_format="%.4f")
    t7 = []
    for thr in THRESHOLD_DIRS:
        for rule in REGION_RULES:
            cells = []
            for tr in TRACK_DEVICES:
                g = rules[(rules["threshold"] == thr) & (rules["rule"] == rule) & (rules["track"] == tr)]
                d = der_percent({c: g[c].sum() for c in ("total_s", "miss_s", "fa_s", "conf_s")})
                cells.append(f"**{fmt(d['DER'])}** ({fmt(d['miss'])} / {fmt(d['FA'])} / {fmt(d['confusion'])})")
            t7.append([f"{thr:g}", rule, *cells])
    parts += ["", "### 6. Added after the first run: DER with other labels inside the detected regions", "",
              "Pooled tune DER, % (miss / false alarm / confusion).", "",
              table(["Detector threshold", "Labels in the detected regions", *TRACK_DEVICES], t7)]
    obs = f"{OBSERVATIONS}\n\n(added after review)\n"
    if OUT_MD.is_file() and OBSERVATIONS in (old := OUT_MD.read_text(encoding="utf-8")):
        obs = old[old.index(OBSERVATIONS):]
    OUT_MD.write_text("\n".join([
        "# Where the second speaker gets lost", "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/second_speaker_check.py` (variant "
        f"{args.variant} through B3, tune sessions). An analysis that uses the reference, not a system result.", "",
        "```", __doc__.split("Writes results/")[0].strip(), "```", "", "## Results", "", *parts, "",
        obs.rstrip(), ""]), encoding="utf-8")
    print("\n" + "\n".join(parts))


if __name__ == "__main__":
    main()
