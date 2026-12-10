"""Development-set checks for the evaluation run.

Part "partial": do the partial scores from the oracle-VAD rows (src/vad_scores.py) agree with the real scorer?
  The saved V6 timelines (trainset detector 0.5, through B3; outputs/pipeline_ovl_trainset_t050/.../b3/V6/)
  of all 14 development recordings are scored twice: with the reference, as every development result
  (analysis_utils.der with the reference RTTM and UEM), and with the VAD rows only (the TextGrid intervals
  with the names removed, the development replica of the evaluation table). Missed speech and false alarm
  must agree to 0.01 points; the confusion lower bound must not exceed the real confusion.

Part "conditions": main.py through B3 on the 14 recordings, four conditions (B2 defaults = V6 in all):
  frozen      the frozen system; B1 reused from outputs/pipeline_ovl_trainset_t050 (never recomputed)
  count       frozen + the reference speaker count (--k-min = --k-max = number of reference speakers)
  vad         overlap regions from the VAD rows (main.py --overlap-source vad); B1 in outputs/pipeline_ovlvad
  vad_count   vad + the reference speaker count
  The evaluation set gives both inputs (speaker_counts.tsv; overlapping VAD rows), so these are the
  development versions of what the evaluation run can use.

Part "decide": the rule fixed before the run (2026-12-09):
  a condition is adopted if its pooled tune DER is at least 1 point below frozen on BOTH D1 and R1, and its
  pooled hold-out DER is not more than 1 point above frozen on either track. Among the adopted conditions the
  lowest mean tune DER (D1, R1) wins; if none is adopted, the frozen system stays.

Writes results/eval_dev_check.md and .csv, results/eval_dev_check_partial.csv and the decision file
results/eval_dev_decision.json (read by scripts/run_evaluation.py --from-decision).

The development data is read from --data-root (default: the environment variable EAR1_DATASET_ROOT, else the
path in src/config.py), as in main.py.

Usage (from the folder with main.py):
    python scripts/eval_dev_check.py --part partial
    python scripts/eval_dev_check.py --part conditions
    python scripts/eval_dev_check.py --part decide
    python scripts/eval_dev_check.py --part all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
for p in (PROJECT, PROJECT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.analysis_utils import der, find_file, session_dir, setup_console  # noqa: E402
from src.config import DATASET_ROOT, HOLDOUT_SESSIONS, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference, load_uem  # noqa: E402
from src.vad_scores import check_against_reference, partial_scores, percent, textgrid_rows  # noqa: E402
from run_evaluation import log_tail, run_main, say, timeline_hyp  # noqa: E402

OUTPUTS = PROJECT / "outputs"
RESULTS = PROJECT / "results"
UBM = PROJECT / "ubm_512.pkl"
FROZEN_PIPELINE = "pipeline_ovl_trainset_t050"
SAVED_VARIANT = "V6"
GROUPS = {"tune": list(TUNE_SESSIONS), "hold-out": list(HOLDOUT_SESSIONS)}

# name: (pipeline folder, overlap source, reference speaker count, B1 may be recomputed)
CONDITIONS = {
    "frozen": (FROZEN_PIPELINE, "detector", False, False),
    "count": (FROZEN_PIPELINE, "detector", True, False),
    "vad": ("pipeline_ovlvad", "vad", False, True),
    "vad_count": ("pipeline_ovlvad", "vad", True, True),
}
DECISION_SETTINGS = {"frozen": ("detector", "estimate"), "count": ("detector", "given"),
                     "vad": ("vad", "estimate"), "vad_count": ("vad", "given")}
MARGIN_TUNE, MARGIN_HOLDOUT = 1.0, 1.0


def recordings():
    return [(s, t) for s in GROUPS["tune"] + GROUPS["hold-out"] for t in TRACK_DEVICES]


def group_of(session: str) -> str:
    return "tune" if session in GROUPS["tune"] else "hold-out"


def textgrid(data_root: Path, session: str, track: str) -> Path:
    folder = session_dir(data_root, session)
    path = find_file(folder, track, ".TextGrid")
    if path is None:
        raise FileNotFoundError(f"No {track} TextGrid in {folder}")
    return path


def variant_name(condition: str) -> str:
    return f"evaldev_{condition}"


def timeline(condition_or_saved: str, session: str, track: str) -> Path:
    if condition_or_saved == "saved":
        return OUTPUTS / FROZEN_PIPELINE / session / track / "b3" / SAVED_VARIANT / "speaker_timeline.txt"
    pipeline = CONDITIONS[condition_or_saved][0]
    return OUTPUTS / pipeline / session / track / "b3" / variant_name(condition_or_saved) / "speaker_timeline.txt"


def score(args, name: str, session: str, track: str) -> dict | None:
    """Full DER (reference) and partial scores (VAD rows) of one timeline."""
    path = timeline(name, session, track)
    if not path.is_file():
        return None
    hyp = timeline_hyp(path)
    ref, uem = load_reference(track, session), load_uem(track, session)
    rows = textgrid_rows(textgrid(args.data_root, session, track), end=uem[1])
    real = der(ref, hyp, uem=uem)
    part = partial_scores(rows, hyp, uem)
    return {"condition": name, "group": group_of(session), "track": track, "session": session,
            "n_ref": sum(1 for v in ref.values() if v), "n_labels": len(hyp),
            "total_s": real["total_s"], "miss_s": real["miss_s"], "fa_s": real["fa_s"], "conf_s": real["conf_s"],
            "conf_lb_s": part["conf_lb_s"], "miss_rows_s": part["miss_s"], "fa_rows_s": part["fa_s"],
            "total_rows_s": part["total_s"]}


# ------------------------------------------------------------------------------------------- part 1

def part_partial(args) -> bool:
    rows, ok = [], True
    for session, track in recordings():
        path = timeline("saved", session, track)
        if not path.is_file():
            print(f"  {session} {track}: no saved {SAVED_VARIANT} timeline")
            ok = False
            continue
        hyp = timeline_hyp(path)
        ref, uem = load_reference(track, session), load_uem(track, session)
        vad_rows = textgrid_rows(textgrid(args.data_root, session, track), end=uem[1])
        c = check_against_reference(vad_rows, ref, hyp, uem)
        tot = c["total_s"]
        r = {"session": session, "track": track, **c,
             "miss_diff_pts": 100 * (c["miss_rows_s"] - c["miss_s"]) / tot,
             "fa_diff_pts": 100 * (c["fa_rows_s"] - c["fa_s"]) / tot,
             "total_diff_pts": 100 * (c["total_rows_s"] - c["total_s"]) / tot,
             "conf_pct": 100 * c["conf_s"] / tot, "conf_lb_pct": 100 * c["conf_lb_s"] / tot}
        r["pass"] = (abs(r["miss_diff_pts"]) <= 0.01 and abs(r["fa_diff_pts"]) <= 0.01
                     and c["conf_lb_s"] <= c["conf_s"] + 1e-6)
        ok &= r["pass"]
        rows.append(r)
        print(f"  {session} {track}: miss {100 * c['miss_s'] / tot:.2f} vs {100 * c['miss_rows_s'] / tot:.2f}, "
              f"FA {100 * c['fa_s'] / tot:.2f} vs {100 * c['fa_rows_s'] / tot:.2f}, confusion {r['conf_pct']:.2f} "
              f"(bound {r['conf_lb_pct']:.2f}) -> {'PASS' if r['pass'] else 'FAIL'}")
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "eval_dev_check_partial.csv", index=False, float_format="%.4f")
    print(f"Partial-score check: {'PASS' if ok else 'FAIL'} ({sum(r['pass'] for r in rows)} of {len(rows)})")
    return ok


# ------------------------------------------------------------------------------------------- part 2

def run_chain(args, session: str, track: str, names: list[str]) -> list[dict]:
    """The conditions of one pipeline folder for one recording, one after the other (they share b3/)."""
    out = []
    k = sum(1 for v in load_reference(track, session).values() if v)
    for name in names:
        pipeline, source, use_count, may_recompute = CONDITIONS[name]
        pipeline_dir = OUTPUTS / pipeline
        if timeline(name, session, track).is_file() and not args.force:
            say(f"  {session} {track} {name}: done before, skipped")
            out.append({"condition": name, "session": session, "track": track, "ok": True, "minutes": None})
            continue
        cmd = ["--data-root", str(args.data_root), "--ubm", str(args.ubm), "--overlap-source", source]
        if use_count:
            cmd += ["--k-min", str(k), "--k-max", str(k)]
        b1_saved = (pipeline_dir / session / track / "b1" / "b1_settings.json").is_file()
        if not b1_saved and not may_recompute:
            say(f"  {session} {track} {name}: no saved B1 results in {pipeline}, skipped")
            out.append({"condition": name, "session": session, "track": track, "ok": False, "minutes": None})
            continue
        log_path = RESULTS / "eval_dev_logs" / f"{session}_{track}_{name}.log"
        say(f"  {session} {track} {name}: started ({'reusing B1' if b1_saved else 'B1 + B2 + B3'})")
        ok, minutes = run_main(cmd, pipeline_dir, session, track, variant_name(name), log_path, args.threads,
                               b1_saved, recompute_if_refused=may_recompute)
        say(f"  {session} {track} {name}: {'done' if ok else 'FAILED'} in {minutes:.1f} min"
            + ("" if ok else f"; log {log_path}\n{log_tail(log_path)}"))
        out.append({"condition": name, "session": session, "track": track, "ok": ok, "minutes": round(minutes, 1)})
    return out


def part_conditions(args) -> bool:
    chains = []
    for session, track in recordings():
        by_pipeline: dict[str, list[str]] = {}
        for name in args.conditions:
            by_pipeline.setdefault(CONDITIONS[name][0], []).append(name)
        chains += [(session, track, names) for names in by_pipeline.values()]
    chains.sort(key=lambda c: CONDITIONS[c[2][0]][3], reverse=True)   # long B1 chains first
    started = time.perf_counter()
    print(f"Conditions {', '.join(args.conditions)}: {len(chains)} chains, {args.jobs} in parallel "
          f"x {args.threads} threads")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        status = [r for f in [pool.submit(run_chain, args, s, t, n) for s, t, n in chains] for r in f.result()]
    failed = [r for r in status if not r["ok"]]
    print(f"Conditions done in {(time.perf_counter() - started) / 60:.1f} min, {len(failed)} failed")
    return not failed


# ------------------------------------------------------------------------------------------- part 3

def pooled_table(scores: pd.DataFrame) -> pd.DataFrame:
    sums = ["total_s", "miss_s", "fa_s", "conf_s", "conf_lb_s", "miss_rows_s", "fa_rows_s"]
    g = scores.groupby(["condition", "group", "track"], sort=False)[sums].sum().reset_index()
    n = scores.groupby(["condition", "group", "track"], sort=False).size().reset_index(name="recordings")
    g = g.merge(n, on=["condition", "group", "track"])
    for k in ("miss", "fa", "conf", "conf_lb"):
        g[f"{k}_pct"] = 100 * g[f"{k}_s"] / g["total_s"]
    g["der_pct"] = g["miss_pct"] + g["fa_pct"] + g["conf_pct"]
    g["der_lb_pct"] = 100 * (g["miss_rows_s"] + g["fa_rows_s"] + g["conf_lb_s"]) / g["total_s"]
    return g


def part_decide(args) -> dict:
    names = ["saved"] + list(CONDITIONS)
    scores = [r for n in names for s, t in recordings() if (r := score(args, n, s, t)) is not None]
    df = pd.DataFrame(scores)
    df.to_csv(RESULTS / "eval_dev_check.csv", index=False, float_format="%.3f")
    pool = pooled_table(df)
    expected = 2 * (len(GROUPS["tune"]) + len(GROUPS["hold-out"]))

    def der_of(cond, group, track):
        row = pool[(pool.condition == cond) & (pool.group == group) & (pool.track == track)]
        return float(row["der_pct"].iloc[0]) if len(row) else float("nan")

    complete = {c: int((df.condition == c).sum()) == expected for c in names}
    verdicts = {}
    for c in CONDITIONS:
        if c == "frozen":
            continue
        if not (complete.get(c) and complete.get("frozen")):
            verdicts[c] = {"adopted": False, "reason": "incomplete runs"}
            continue
        tune_gain = {t: der_of("frozen", "tune", t) - der_of(c, "tune", t) for t in TRACK_DEVICES}
        hold_loss = {t: der_of(c, "hold-out", t) - der_of("frozen", "hold-out", t) for t in TRACK_DEVICES}
        adopted = (all(v >= MARGIN_TUNE for v in tune_gain.values())
                   and all(v <= MARGIN_HOLDOUT for v in hold_loss.values()))
        verdicts[c] = {"adopted": adopted, "tune_gain_pts": tune_gain, "holdout_loss_pts": hold_loss,
                       "mean_tune_der": sum(der_of(c, "tune", t) for t in TRACK_DEVICES) / len(TRACK_DEVICES)}
    adopted = [c for c, v in verdicts.items() if v["adopted"]]
    winner = min(adopted, key=lambda c: verdicts[c]["mean_tune_der"]) if adopted else "frozen"
    decision = {"winner": winner, "overlap_source": DECISION_SETTINGS[winner][0],
                "speaker_count": DECISION_SETTINGS[winner][1], "verdicts": verdicts,
                "rule": f"tune DER at least {MARGIN_TUNE:g} point below frozen on both tracks, hold-out not more "
                        f"than {MARGIN_HOLDOUT:g} point above frozen on either track; lowest mean tune DER wins",
                "written": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
    (RESULTS / "eval_dev_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    write_report(df, pool, decision, complete)
    print(f"Decision: {winner} (adopted: {', '.join(adopted) or 'none'})")
    return decision


def write_report(df: pd.DataFrame, pool: pd.DataFrame, decision: dict, complete: dict) -> None:
    labels = {"saved": "frozen, saved timelines (30 Nov)", "frozen": "frozen, rerun now",
              "count": "frozen + reference speaker count", "vad": "overlap from the VAD rows",
              "vad_count": "overlap from the VAD rows + reference speaker count"}
    lines = ["# Development check for the evaluation run", "",
             f"Written {datetime.now():%Y-%m-%d %H:%M} by `scripts/eval_dev_check.py`. 14 development recordings "
             "(4 tune + 3 hold-out sessions, D1 and R1), main.py through B3, B2 defaults (V6) in every condition.", ""]
    part = RESULTS / "eval_dev_check_partial.csv"
    if part.is_file():
        p = pd.read_csv(part)
        lines += ["## 1. Partial scores from the VAD rows against the real scorer", "",
                  "Saved V6 timelines; the VAD rows are the TextGrid intervals with the names removed. Largest "
                  "difference over the recordings, in points of DER:", "",
                  "| Miss | False alarm | Reference speaker time | Confusion bound above real confusion | Recordings passing |",
                  "|---|---|---|---|---|",
                  f"| {p['miss_diff_pts'].abs().max():.3f} | {p['fa_diff_pts'].abs().max():.3f} "
                  f"| {p['total_diff_pts'].abs().max():.3f} | {int((p['conf_lb_s'] > p['conf_s'] + 1e-6).sum())} "
                  f"| {int(p['pass'].sum())} of {len(p)} |", "",
                  f"Confusion lower bound vs real confusion, mean over recordings: {p['conf_lb_pct'].mean():.1f} % "
                  f"vs {p['conf_pct'].mean():.1f} %.", ""]
    lines += ["## 2. DER per condition (pooled, %)", "",
              "Full DER with the reference; 'DER at least' = the partial score the evaluation run reports "
              "(miss + false alarm from the VAD rows + confusion lower bound).", "",
              "| Condition | Sessions | Track | DER | Miss | False alarm | Confusion | DER at least | Recordings |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name in ["saved"] + list(CONDITIONS):
        for group in GROUPS:
            for track in TRACK_DEVICES:
                r = pool[(pool.condition == name) & (pool.group == group) & (pool.track == track)]
                if not len(r):
                    continue
                r = r.iloc[0]
                lines.append(f"| {labels[name]} | {group} | {track} | **{r.der_pct:.1f}** | {r.miss_pct:.1f} "
                             f"| {r.fa_pct:.1f} | {r.conf_pct:.1f} | {r.der_lb_pct:.1f} | {int(r.recordings)} |")
    lines += ["", "## 3. Rule fixed before the run (2026-12-09) and its outcome", "",
              f"Rule: {decision['rule']}.", "",
              "| Condition | Tune gain D1 / R1, points | Hold-out change D1 / R1, points | Meets the rule |",
              "|---|---|---|---|"]
    for c, v in decision["verdicts"].items():
        if "tune_gain_pts" in v:
            tg, hl = v["tune_gain_pts"], v["holdout_loss_pts"]
            lines.append(f"| {labels[c]} | {tg['D1']:+.1f} / {tg['R1']:+.1f} | {hl['D1']:+.1f} / {hl['R1']:+.1f} "
                         f"| {'yes' if v['adopted'] else 'no'} |")
        else:
            lines.append(f"| {labels[c]} | – | – | no ({v['reason']}) |")
    lines += ["", f"Outcome: **{labels[decision['winner']]}** (overlap source {decision['overlap_source']}, "
                  f"speaker count {decision['speaker_count']}).", "",
              "## 4. Per recording", "",
              "| Condition | Session | Track | Reference speakers | Labels | DER % | Miss | False alarm | Confusion |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        t = r.total_s
        lines.append(f"| {r.condition} | {r.session} | {r.track} | {r.n_ref} | {r.n_labels} "
                     f"| {100 * (r.miss_s + r.fa_s + r.conf_s) / t:.1f} | {100 * r.miss_s / t:.1f} "
                     f"| {100 * r.fa_s / t:.1f} | {100 * r.conf_s / t:.1f} |")
    (RESULTS / "eval_dev_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["partial", "conditions", "decide", "all"], required=True)
    p.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT,
                   help="Dataset root (default: the environment variable EAR1_DATASET_ROOT, else src/config.py)")
    p.add_argument("--ubm", type=Path, default=UBM)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--force", action="store_true", help="Run conditions again whose timeline exists")
    return p.parse_args()


def main() -> int:
    setup_console()
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    ok = True
    if args.part in ("partial", "all"):
        ok &= part_partial(args)
    if args.part in ("conditions", "all"):
        ok &= part_conditions(args)
    if args.part in ("decide", "all"):
        part_decide(args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
