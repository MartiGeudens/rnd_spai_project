"""Run main.py up to the candidate list (B2) for several recordings and B2 settings, then score them.

For each recording, B1 (overlap detection, Wiener filter, SepFormer) runs once, together with the
first variant. Every other variant reuses the saved B1 results (main.py --reuse-b1), so all variants
of a recording start from exactly the same B1 output. Each variant's candidate lists are then
written as RTTM (candidates_to_rttm.py), scored with evaluate.py into results/b2_der_results.csv,
and the report results/b2_test_report.md is rebuilt (candidate_test_report.py).

Variants (B2 settings; each passes all of them to main.py, so a variant does not depend on the
module defaults; everything else as in main.py):
  V0  the first setting: BIC lambda 1, clustering "readapt", fixed theta 0, 2-8 speakers, streams clustered
  V1  as V0, clustering "average"
  V2  as V1, BIC lambda 2
  V3  as V2, but the streams are only scored (stream mode "score")
  V4  as V2, with the reference speaker count (k-min = k-max = true count): a diagnostic, not a
      valid system, because the speaker count is not known at evaluation
  V5  as V2, with the stop threshold set per recording (theta-mode relative, theta -0.1, 1-10 speakers)
  V6  as V3, with the same stop threshold: the module defaults since 30 Nov

Phases:
  smoke    20260923-2 D1, 3 SepFormer regions, V0; own output folders; scored, not logged
  session  20260923-2 D1 and R1, V0-V4
  all      all dev sessions (tune and hold-out), D1 and R1, the variants given (default: V0 V2)

Finished runs are skipped, so an interrupted phase continues where it stopped (--force reruns the
variants, --redo-b1 recomputes B1 as well). One log file per main.py run: outputs/candidate_tests/logs/.

Overlap detector: --overlap-model (default "trainset", as in main.py) and --overlap-threshold
(default 0.5) are always passed to main.py. The first detector models at 0.5 (--overlap-model tune)
write to the folders of the first test series: outputs/pipeline/, outputs/systems/candidates_<variant>/,
results/b2_der_results.csv and its report. Every other detector or threshold gets its own tag, e.g.
"ovl_trainset_t050": main.py output in outputs/pipeline_<tag>/, RTTM files in
outputs/systems/candidates_<tag>_<variant>/, config name cand_<variant>_<tag> in the results CSV
(default results/overlap_detector_der.csv), and <tag> in the log names; results/b2_der_results.csv
and its report are then left as they are.

Prerequisites: the overlap-detector model (python scripts/train_overlap_trainset.py; for
--overlap-model tune: python scripts/train_overlap.py), the UBM file, and the dataset root
(--data-root or EAR1_DATASET_ROOT).

Through B3 (--through-b3): main.py runs to the end (overlap assignment, tracking, timeline) instead of
stopping after B2, on the saved B1 results when they exist. main.py writes the timeline to
<recording>/b3/speaker_timeline.txt for whichever variant ran last, so each run's timeline is copied
to <recording>/b3/<variant>/speaker_timeline.txt. The timelines are written as RTTM in
outputs/systems/b3[_<tag>]_<variant>/ and scored with config name b3_<variant>[_<tag>] into
results/b3_der_results.csv (default); results/b2_der_results.csv and its report are left as they are.

Usage (from the project folder, with the project's virtual environment):
    python scripts/run_candidate_tests.py smoke --ubm ubm_512.pkl
    python scripts/run_candidate_tests.py all --ubm ubm_512.pkl --variants V6 --through-b3
    python scripts/run_candidate_tests.py session --ubm ubm_512.pkl --overlap-model tune   # first test series
    python scripts/run_candidate_tests.py all --ubm ubm_512.pkl --variants V0 V2 --overlap-model tune
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.analysis_utils import merge, recording_id, session_dir, setup_console, write_rttm  # noqa: E402
from src.config import (DATASET_ROOT, HOLDOUT_SESSIONS, OUTPUTS_DIR, REFERENCE_DIR,  # noqa: E402
                        RESULTS_DIR, TRACK_DEVICES, TUNE_SESSIONS)
from src.evaluation import load_reference  # noqa: E402

from candidates_to_rttm import candidates_path, convert, system_dir  # noqa: E402

MODEL_DIR = OUTPUTS_DIR / "models" / "overlap"          # tune-split models, as in diarization/overlap.py
TRAINSET_MODEL_DIR = OUTPUTS_DIR / "models" / "overlap_full_training"   # the training-set model
RESULTS_CSV = RESULTS_DIR / "b2_der_results.csv"
DETECTOR_RESULTS_CSV = RESULTS_DIR / "overlap_detector_der.csv"
B3_RESULTS_CSV = RESULTS_DIR / "b3_der_results.csv"
LOG_DIR = OUTPUTS_DIR / "candidate_tests" / "logs"

def b2_settings(lam="1", method="readapt", theta_mode="absolute", theta="0", k_min="2", k_max="8",
                streams="cluster") -> list[str]:
    """All B2 options of main.py; the defaults here are the first setting (V0)."""
    return ["--bic-lambda", lam, "--ahc-method", method, "--ahc-theta-mode", theta_mode, f"--ahc-theta={theta}",
            "--k-min", k_min, "--k-max", k_max, "--stream-mode", streams]


RELATIVE = dict(theta_mode="relative", theta="-0.1", k_min="1", k_max="10")

# name: (main.py arguments, description, uses the reference speaker count)
VARIANTS = {
    "V0": (b2_settings(), "first B2 setting (BIC lambda 1, readapt, theta 0, 2-8 speakers, streams clustered)",
           False),
    "V1": (b2_settings(method="average"), "average-linkage clustering", False),
    "V2": (b2_settings(method="average", lam="2"), "average-linkage clustering, BIC lambda 2", False),
    "V3": (b2_settings(method="average", lam="2", streams="score"), "as V2, streams scored only", False),
    "V4": (b2_settings(method="average", lam="2"),
           "as V2 with the reference speaker count (diagnostic, not a valid system)", True),
    "V5": (b2_settings(method="average", lam="2", **RELATIVE),
           "as V2, stop threshold relative to the recording (theta -0.1), 1-10 speakers", False),
    "V6": (b2_settings(method="average", lam="2", streams="score", **RELATIVE),
           "as V3, stop threshold relative to the recording (theta -0.1), 1-10 speakers", False),
}

PHASES = {
    "smoke": dict(sessions=["20260923-2"], tracks=["D1"], variants=["V0"],
                  main_args=["--max-regions", "3"], pipeline="pipeline_smoke", prefix="candidates_smoke", log=False),
    "session": dict(sessions=["20260923-2"], tracks=list(TRACK_DEVICES), variants=list(VARIANTS),
                    main_args=[], pipeline="pipeline", prefix="candidates", log=True),
    "all": dict(sessions=list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS), tracks=list(TRACK_DEVICES),
                variants=["V0", "V2"], main_args=[], pipeline="pipeline", prefix="candidates", log=True),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=sorted(PHASES))
    p.add_argument("--ubm", type=Path, required=True, help="UBM file for the GMM speaker scoring")
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT, help="Dataset root (default: EAR1_DATASET_ROOT)")
    p.add_argument("--sessions", nargs="+", help="Override the phase's sessions")
    p.add_argument("--tracks", nargs="+", choices=TRACK_DEVICES, help="Override the phase's tracks")
    p.add_argument("--variants", nargs="+", choices=sorted(VARIANTS), help="Override the phase's variants")
    p.add_argument("--force", action="store_true", help="Rerun variants whose candidate list exists")
    p.add_argument("--redo-b1", action="store_true", help="Recompute B1 even when saved results exist")
    p.add_argument("--results-csv", type=Path, help=f"Default: {RESULTS_CSV.name}; {DETECTOR_RESULTS_CSV.name} "
                                                    f"for another overlap detector or threshold; "
                                                    f"{B3_RESULTS_CSV.name} with --through-b3")
    p.add_argument("--no-report", action="store_true", help="Do not rebuild results/b2_test_report.md")
    p.add_argument("--overlap-model", choices=["tune", "trainset"], default="trainset",
                   help="Overlap-detector model passed to main.py (default: trainset, as in main.py; "
                        "tune = the first models, folders of the first test series)")
    p.add_argument("--overlap-threshold", type=float, default=0.5,
                   help="Overlap-detector threshold passed to main.py (default: 0.5)")
    p.add_argument("--through-b3", action="store_true",
                   help="Run main.py to the end (B3) and score the B3 timeline instead of the candidate list")
    return p.parse_args()


def timeline_path(pipeline_dir: Path, session: str, track: str, variant: str) -> Path:
    """Copy of the B3 timeline of one recording and variant."""
    return Path(pipeline_dir) / session / track / "b3" / variant / "speaker_timeline.txt"


def timeline_to_rttm(timeline: Path, out_dir: Path, session: str, track: str) -> Path:
    """B3 timeline lines 'start end speaker confidence' -> <out_dir>/<track>/<session>.rttm."""
    speakers = defaultdict(list)
    for line in timeline.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            speakers[parts[2]].append((float(parts[0]), float(parts[1])))
    out = Path(out_dir) / track / f"{session}.rttm"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = write_rttm(out, recording_id(session, track), {k: merge(v) for k, v in speakers.items()})
    print(f"{session} {track}: {len(speakers)} speaker label(s), {n} RTTM lines from the B3 timeline")
    return out


def detector_tag(args) -> str:
    """Empty for the first detector models at 0.5 (the folders of the first test series), otherwise
    e.g. 'ovl_trainset_t050'."""
    if args.overlap_model == "tune" and args.overlap_threshold == 0.5:
        return ""
    return f"ovl_{args.overlap_model}_t{int(round(100 * args.overlap_threshold)):03d}"


def true_speaker_count(session: str, track: str) -> int:
    return sum(1 for ivs in load_reference(track, session).values() if ivs)


def check_prerequisites(args, sessions, tracks) -> None:
    """Stop early, with a clear message, when something a run needs is missing."""
    problems = []
    if not args.ubm.is_file():
        problems.append(f"UBM not found: {args.ubm}")
    for s in sessions:
        if args.overlap_model == "trainset":
            model, script = TRAINSET_MODEL_DIR / "trainset.joblib", "scripts/train_overlap_trainset.py"
        else:
            model = MODEL_DIR / (f"loso_{s}.joblib" if s in TUNE_SESSIONS else "all_tune.joblib")
            script = "scripts/train_overlap.py"
        if not model.is_file():
            problems.append(f"overlap-detector model missing: {model.name} (run {script})")
        try:
            session_dir(args.data_root, s)
        except SystemExit as error:
            problems.append(str(error))
        for t in tracks:
            if not (REFERENCE_DIR / t / f"{s}.rttm").is_file():
                problems.append(f"reference RTTM missing: {t}/{s}.rttm")
    if problems:
        raise SystemExit("Cannot start:\n  " + "\n  ".join(dict.fromkeys(problems)))


def run_main(args, phase: dict, pipeline_dir: Path, session: str, track: str, variant: str,
             reuse_b1: bool, log_name: str) -> bool:
    """One main.py run up to B2 (or to the end with --through-b3); output in a log file.
    Returns True on success."""
    variant_args, _, oracle_k = VARIANTS[variant]
    cmd = [sys.executable, str(PROJECT / "main.py"),
           "--data-root", str(args.data_root), "--session", session, "--track", track,
           "--out-dir", str(pipeline_dir), "--ubm", str(args.ubm),
           "--stop-after", "b3" if args.through_b3 else "b2",
           "--variant", variant, *variant_args, *phase["main_args"]]
    if oracle_k:
        k = true_speaker_count(session, track)
        cmd += ["--k-min", str(k), "--k-max", str(k)]
    if reuse_b1:
        cmd.append("--reuse-b1")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{log_name}_{session}_{track}_{variant}.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
    started = time.perf_counter()
    print(f"  {session} {track} {variant}: {'reusing B1' if reuse_b1 else 'B1 + B2'} ...", end="", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        result = subprocess.run(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, env=env)
    minutes = (time.perf_counter() - started) / 60
    if result.returncode == 0:
        if args.through_b3:                       # main.py's b3/ folder is shared by all variants
            target = timeline_path(pipeline_dir, session, track, variant)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pipeline_dir / session / track / "b3" / "speaker_timeline.txt", target)
        print(f" done in {minutes:.1f} min")
        return True
    print(f" FAILED after {minutes:.1f} min (exit code {result.returncode}); log: {log_path}")
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
    print("    " + "\n    ".join(tail))
    return False


def run_recordings(args, phase: dict, pipeline_dir: Path, sessions, tracks, variants, log_name: str):
    """All main.py runs of the phase; returns {(session, track, variant): ok}."""
    status = {}
    for session in sessions:
        for track in tracks:
            b1_saved = (pipeline_dir / session / track / "b1" / "b1_settings.json").is_file()
            if args.through_b3 and not b1_saved and not args.redo_b1:   # B3 runs only on saved B1 results
                print(f"  {session} {track}: no saved B1 results; run without --through-b3 first (or --redo-b1)")
                status.update({(session, track, v): False for v in variants})
                continue
            redo_b1 = args.redo_b1 or not b1_saved
            for i, variant in enumerate(variants):
                done = (timeline_path(pipeline_dir, session, track, variant) if args.through_b3
                        else candidates_path(pipeline_dir, session, track, variant)).is_file()
                if i == 0 and redo_b1:
                    ok = run_main(args, phase, pipeline_dir, session, track, variant, False, log_name)
                    if not ok:                                   # no B1: skip the other variants
                        status.update({(session, track, v): False for v in variants})
                        break
                elif done and not args.force and not redo_b1:
                    print(f"  {session} {track} {variant}: already done, skipped")
                    ok = True
                else:
                    ok = run_main(args, phase, pipeline_dir, session, track, variant, True, log_name)
                status[(session, track, variant)] = ok
    return status


def score_variants(args, phase: dict, pipeline_dir: Path, sessions, tracks, variants, status) -> None:
    """RTTM per recording, then evaluate.py per variant, track and session group."""
    groups = ([("tune", [s for s in sessions if s in TUNE_SESSIONS]),
               ("holdout", [s for s in sessions if s in HOLDOUT_SESSIONS])]
              if len(sessions) > 1 else [(sessions[0], sessions)])
    for variant in variants:
        prefix = phase["prefix"].replace("candidates", "b3", 1) if args.through_b3 else phase["prefix"]
        hyp_dir = system_dir(variant, prefix)
        description = VARIANTS[variant][1] + ("; through B3" if args.through_b3 else "")
        for track in tracks:
            for group, group_sessions in groups:
                ok = [s for s in group_sessions if status.get((s, track, variant))]
                missing = sorted(set(group_sessions) - set(ok))
                if missing:
                    print(f"  {variant} {track} ({group}): not scored for {', '.join(missing)} (run failed)")
                if not ok:
                    continue
                for s in ok:
                    if args.through_b3:
                        timeline_to_rttm(timeline_path(pipeline_dir, s, track, variant), hyp_dir, s, track)
                    else:
                        convert(pipeline_dir, hyp_dir, variant, s, track)
                tag = phase.get("tag", "")
                config = ("b3_" if args.through_b3 else "cand_") + variant + (f"_{tag}" if tag else "")
                cmd = [sys.executable, str(PROJECT / "evaluate.py"), str(hyp_dir), "--sessions", *ok,
                       "--tracks", track, "--config", config,
                       "--desc", f"{description}{phase.get('detector_desc', '')} ({group})",
                       "--results-csv", str(args.results_csv)]
                if not phase["log"]:
                    cmd.append("--no-log")
                subprocess.run(cmd, cwd=PROJECT, check=True,
                               env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))


def main():
    setup_console()
    sys.stdout.reconfigure(line_buffering=True)    # keep our lines in order with evaluate.py's output
    args = parse_args()
    args.ubm = args.ubm.resolve()                 # main.py runs with the project folder as working folder
    args.data_root = Path(args.data_root).resolve()
    phase = dict(PHASES[args.phase])
    tag = detector_tag(args)
    default_csv = B3_RESULTS_CSV if args.through_b3 else DETECTOR_RESULTS_CSV if tag else RESULTS_CSV
    args.results_csv = (args.results_csv or default_csv).resolve()
    # always explicit, so the runs never depend on main.py's default detector
    phase["main_args"] = [*phase["main_args"], "--overlap-model", args.overlap_model,
                          "--overlap-threshold", str(args.overlap_threshold)]
    if tag:
        phase.update(pipeline=f"{phase['pipeline']}_{tag}", prefix=f"{phase['prefix']}_{tag}", tag=tag,
                     detector_desc=f"; overlap detector {args.overlap_model}, threshold {args.overlap_threshold:g}")
    sessions = args.sessions or phase["sessions"]
    tracks = args.tracks or phase["tracks"]
    variants = args.variants or phase["variants"]
    pipeline_dir = OUTPUTS_DIR / phase["pipeline"]

    check_prerequisites(args, sessions, tracks)
    print(f"Phase {args.phase}: {len(sessions)} session(s) x {len(tracks)} track(s) x {len(variants)} "
          f"variant(s); main.py output in {pipeline_dir.relative_to(PROJECT)}")
    started = time.perf_counter()

    status = run_recordings(args, phase, pipeline_dir, sessions, tracks, variants,
                            f"{args.phase}_{tag}" if tag else args.phase)
    print("\nScoring")
    score_variants(args, phase, pipeline_dir, sessions, tracks, variants, status)

    if phase["log"] and not args.no_report and not tag and not args.through_b3:
        from candidate_test_report import build_report
        path = build_report(args.results_csv, pipeline_dir)
        print(f"Report: {path.relative_to(PROJECT)}")

    failed = [k for k, ok in status.items() if not ok]
    print(f"\nTotal time {(time.perf_counter() - started) / 60:.1f} min; "
          f"{len(status) - len(failed)} run(s) ok, {len(failed)} failed")
    if failed:
        print("Failed: " + ", ".join(" ".join(k) for k in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
