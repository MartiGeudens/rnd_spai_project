"""Run the pipeline (main.py through B3) on the evaluation set: RTTM files plus partial scores.

The reference of the evaluation set is hidden, so there is no full DER here. Each recording gets partial
scores against the oracle-VAD rows (src/vad_scores.py): missed speech and false alarm exactly, and a lower
bound on confusion. Their sum is a lower bound on the DER.

Settings (everything else is main.py's defaults, the frozen configuration):
  --overlap-source detector|vad    overlap regions from the trained detector (default) or from the VAD rows
  --speaker-count estimate|given   number of speakers found by the clustering (default) or the count in
                                   speaker_counts.tsv (main.py --k-min = --k-max = that count)
  --from-decision FILE             both settings from the decision file of scripts/eval_dev_check.py; exits
                                   without running when the decision keeps the frozen system

Inputs:
  --eval-root DIR                  the evaluation-set folder (EAR1_Test_<track>_audio/ and EAR1_Test_oracle_vad/);
                                   default: the environment variable EAR1_EVAL_ROOT
  --ubm FILE                       the UBM (default: ubm_512.pkl next to main.py)

Outputs (outputs/evaluation/ or --out-root):
  pipeline_<overlap source>/<session>/<track>/   main.py outputs; B1 is shared by the systems with the same
                                                 overlap source, B2 is in b2/<system>/, the B3 timeline is
                                                 copied to b3/<system>/speaker_timeline.txt
  <system>/rttm/<track>/<session>.rttm          one RTTM per recording (file ID: --rttm-id)
  <system>/<system>_<track>.rttm                all recordings of a track in one file
  <system>/summary.csv, <system>/summary.md     partial scores per recording and pooled per track
  <system>/logs/<session>_<track>.log           main.py output
  <system>/settings.json

A recording whose RTTM exists is not run again unless --force, so an interrupted run resumes where it stopped.
Several recordings run in parallel (--jobs), each with --threads CPU threads.

Usage (from the folder with main.py):
    python scripts/run_evaluation.py --system A_frozen --eval-root <evaluation set folder>
    python scripts/run_evaluation.py --system B --from-decision results/eval_dev_decision.json \
        --eval-root <evaluation set folder>
    python scripts/run_evaluation.py --system smoke --sessions 20261120-3 --tracks R1 --max-regions 3 \
        --eval-root <evaluation set folder> --out-root outputs/evaluation_smoke
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import soundfile as sf

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.analysis_utils import merge, read_rttm, setup_console, write_rttm  # noqa: E402
from src.vad_scores import partial_scores, percent, tsv_rows  # noqa: E402

TRACKS = ("D1", "R1")
EVAL_ROOT = os.environ.get("EAR1_EVAL_ROOT")
OUT_ROOT = PROJECT / "outputs" / "evaluation"
UBM = PROJECT / "ubm_512.pkl"
VAD_DIR, AUDIO_DIR = "EAR1_Test_oracle_vad", "EAR1_Test_{track}_audio"
PRINT_LOCK = threading.Lock()


def say(text: str) -> None:
    with PRINT_LOCK:
        print(text, flush=True)


# ------------------------------------------------------------------------------------------- inputs

def vad_table(eval_root: Path, track: str) -> Path:
    return eval_root / VAD_DIR / track / "oracle_vad.tsv"


def speaker_counts(eval_root: Path, track: str) -> dict[str, int]:
    table = pd.read_csv(eval_root / VAD_DIR / track / "speaker_counts.tsv", sep="\t", dtype={"session_id": str})
    return dict(zip(table["session_id"].str.strip(), table["speaker_count"].astype(int)))


def sessions_in(eval_root: Path, track: str) -> list[str]:
    table = pd.read_csv(vad_table(eval_root, track), sep="\t", dtype={"session_id": str})
    return sorted(table["session_id"].str.strip().unique())


def audio_duration(eval_root: Path, track: str, session: str) -> float:
    return float(sf.info(str(eval_root / AUDIO_DIR.format(track=track) / f"{session}.wav")).duration)


def timeline_hyp(path: Path) -> dict[str, list[tuple[float, float]]]:
    """B3 timeline lines 'start end speaker confidence' -> {speaker: merged intervals}."""
    out: dict[str, list] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            out.setdefault(parts[2], []).append((float(parts[0]), float(parts[1])))
    return {k: merge(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------- main.py runs

def run_main(cmd_args: list[str], pipeline_dir: Path, session: str, track: str, variant: str, log_path: Path,
             threads: int, reuse_b1: bool, recompute_if_refused: bool = True) -> tuple[bool, float]:
    """One main.py run through B3; on success the B3 timeline is copied to b3/<variant>/. If reusing the saved
    B1 results is refused (other settings), B1 is recomputed once, unless recompute_if_refused is False.
    Returns (ok, minutes)."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_DISABLE_SYMLINKS_WARNING="1", OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    base = [sys.executable, str(PROJECT / "main.py"), "--session", session, "--track", track,
            "--out-dir", str(pipeline_dir), "--variant", variant, "--stop-after", "b3", *cmd_args]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    attempts = ([True, False] if recompute_if_refused else [True]) if reuse_b1 else [False]
    for reuse in attempts:
        cmd = base + (["--reuse-b1"] if reuse else [])
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S}\n{' '.join(cmd)}\n\n")
            log.flush()
            result = subprocess.run(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode == 0:
            target = pipeline_dir / session / track / "b3" / variant / "speaker_timeline.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pipeline_dir / session / track / "b3" / "speaker_timeline.txt", target)
            return True, (time.perf_counter() - started) / 60
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if not (reuse and "run without --reuse-b1 to recompute them" in text[-3000:]):
            break
        say(f"  {session} {track}: saved B1 results have other settings, recomputing B1")
    return False, (time.perf_counter() - started) / 60


def log_tail(log_path: Path, n: int = 12) -> str:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    return "    " + "\n    ".join(lines)


# ------------------------------------------------------------------------------------------- one system

def system_settings(args) -> tuple[str, str]:
    """(overlap source, speaker count) from the options or the decision file."""
    if args.from_decision is None:
        return args.overlap_source, args.speaker_count
    decision = json.loads(Path(args.from_decision).read_text(encoding="utf-8"))
    return decision["overlap_source"], decision["speaker_count"]


def run_recording(args, session: str, track: str, k: int | None, pipeline_dir: Path, system_dir: Path,
                  overlap_source: str) -> dict:
    rttm = system_dir / "rttm" / track / f"{session}.rttm"
    log_path = system_dir / "logs" / f"{session}_{track}.log"
    status = {"session": session, "track": track, "ok": True, "minutes": None}
    if rttm.is_file() and not args.force:
        say(f"  {session} {track}: RTTM exists, skipped")
        return status
    cmd = ["--eval-root", str(args.eval_root), "--ubm", str(args.ubm), "--overlap-source", overlap_source]
    if k is not None:
        cmd += ["--k-min", str(k), "--k-max", str(k)]
    if args.max_regions is not None:
        cmd += ["--max-regions", str(args.max_regions)]
    b1_saved = (pipeline_dir / session / track / "b1" / "b1_settings.json").is_file()
    say(f"  {session} {track}: started ({'reusing B1' if b1_saved else 'B1 + B2 + B3'})")
    ok, minutes = run_main(cmd, pipeline_dir, session, track, args.system, log_path, args.threads, b1_saved)
    status.update(ok=ok, minutes=round(minutes, 1))
    if not ok:
        say(f"  {session} {track}: FAILED after {minutes:.1f} min; log {log_path}\n{log_tail(log_path)}")
        return status
    hyp = timeline_hyp(pipeline_dir / session / track / "b3" / args.system / "speaker_timeline.txt")
    rttm.parent.mkdir(parents=True, exist_ok=True)
    file_id = session if args.rttm_id == "session" else f"{session}_{track}"
    write_rttm(rttm, file_id, hyp)
    say(f"  {session} {track}: done in {minutes:.1f} min, {len(hyp)} labels")
    return status


def score_recording(args, session: str, track: str, k: int | None, system_dir: Path) -> dict | None:
    rttm = system_dir / "rttm" / track / f"{session}.rttm"
    if not rttm.is_file():
        return None
    files = read_rttm(rttm)
    hyp = next(iter(files.values())) if files else {}
    duration = audio_duration(args.eval_root, track, session)
    rows = tsv_rows(vad_table(args.eval_root, track), session, end=duration)
    res = partial_scores(rows, hyp, (0.0, duration))
    return {"track": track, "session": session, "speakers_given": k, "minutes": round(duration / 60, 1), **res}


def pooled(rows: list[dict]) -> dict:
    keys = ("total_s", "miss_s", "fa_s", "conf_lb_s", "speech_s", "overlap_s", "labelled_s", "two_labels_s",
            "overlap_two_labels_s")
    return {k: sum(r.get(k, 0.0) for r in rows) for k in keys}


def write_summary(args, system_dir: Path, scores: list[dict], status: list[dict], overlap_source: str,
                  speaker_count: str) -> None:
    run_minutes = {(s["session"], s["track"]): s["minutes"] for s in status}
    table = []
    for r in scores:
        table.append({**r, **percent(r), "run_min": run_minutes.get((r["session"], r["track"]))})
    for track in args.tracks:
        mine = [r for r in scores if r["track"] == track]
        if mine:
            p = pooled(mine)
            table.append({"track": track, "session": "ALL", **p, **percent(p),
                          "n_labels": "", "speakers_given": "", "minutes": round(sum(r["minutes"] for r in mine), 1)})
    df = pd.DataFrame(table)
    df.to_csv(system_dir / "summary.csv", index=False, float_format="%.3f")

    lines = [f"# Evaluation run: {args.system}", "",
             f"Written {datetime.now():%Y-%m-%d %H:%M}. Overlap regions: {overlap_source}; "
             f"speaker count: {speaker_count}. The reference is hidden: miss and false alarm are exact "
             "(from the oracle-VAD rows), confusion is a lower bound, so 'DER at least' is a lower bound "
             "on the DER.", "",
             "| Track | Session | Speakers given | Labels | Speech, min | Overlap, % of speech | Two labels in "
             "overlap, % | Miss, % | False alarm, % | Confusion at least, % | DER at least, % | Run, min |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        sp = r.get("speech_s", 0.0) or float("nan")
        ov = r.get("overlap_s", 0.0) or float("nan")
        bold = "**" if r["session"] == "ALL" else ""
        given = r.get("speakers_given")
        given = "–" if given is None or given == "" else given
        lines.append(
            f"| {r['track']} | {bold}{r['session']}{bold} | {given} | {r.get('n_labels', '')} "
            f"| {r.get('speech_s', 0.0) / 60:.1f} | {100 * r.get('overlap_s', 0.0) / sp:.1f} "
            f"| {100 * r.get('overlap_two_labels_s', 0.0) / ov:.1f} | {r['miss_pct']:.1f} | {r['fa_pct']:.1f} "
            f"| {r['conf_lb_pct']:.1f} | {bold}{r['der_lb_pct']:.1f}{bold} | {r.get('run_min') or ''} |")
    failed = [f"{s['session']} {s['track']}" for s in status if not s["ok"]]
    if failed:
        lines += ["", "**Failed recordings:** " + ", ".join(failed)]
    (system_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for track in args.tracks:                                  # all recordings of a track in one file
        parts = sorted((system_dir / "rttm" / track).glob("*.rttm"))
        if parts:
            text = "".join(p.read_text(encoding="utf-8") for p in parts)
            (system_dir / f"{args.system}_{track}.rttm").write_text(text, encoding="utf-8", newline="\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, help="Name of the run: output folder and B2 variant folder")
    p.add_argument("--overlap-source", choices=["detector", "vad"], default="detector")
    p.add_argument("--speaker-count", choices=["estimate", "given"], default="estimate")
    p.add_argument("--from-decision", type=Path, help="Decision file of scripts/eval_dev_check.py")
    p.add_argument("--eval-root", type=Path, default=Path(EVAL_ROOT) if EVAL_ROOT else None,
                   help="Evaluation-set folder (default: the environment variable EAR1_EVAL_ROOT)")
    p.add_argument("--ubm", type=Path, default=UBM)
    p.add_argument("--tracks", nargs="+", choices=TRACKS, default=list(TRACKS))
    p.add_argument("--sessions", nargs="+", help="Default: every session in the oracle-VAD table")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--rttm-id", choices=["session", "session_track"], default="session",
                   help="File ID inside the RTTM files: 20261120-1 (default) or 20261120-1_D1")
    p.add_argument("--jobs", type=int, default=3, help="Recordings processed in parallel (default 3)")
    p.add_argument("--threads", type=int, default=5, help="CPU threads per recording (default 5)")
    p.add_argument("--max-regions", type=int, help="Smoke test: passed to main.py")
    p.add_argument("--force", action="store_true", help="Run again recordings whose RTTM exists")
    p.add_argument("--score-only", action="store_true", help="Only rebuild the summary from the RTTM files")
    return p.parse_args()


def main() -> int:
    setup_console()
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    if args.eval_root is None:
        raise SystemExit("Give the evaluation-set folder: --eval-root or the environment variable EAR1_EVAL_ROOT.")
    if not (args.eval_root / VAD_DIR).is_dir():
        raise SystemExit(f"No {VAD_DIR} folder in the evaluation-set folder: {args.eval_root}")
    overlap_source, speaker_count = system_settings(args)
    if args.from_decision is not None:
        decision = json.loads(Path(args.from_decision).read_text(encoding="utf-8"))
        if decision.get("winner") == "frozen":
            print("The decision keeps the frozen system: nothing to run.")
            return 0
    if not args.ubm.is_file():
        raise SystemExit(f"UBM not found: {args.ubm}")
    system_dir = args.out_root / args.system
    pipeline_dir = args.out_root / f"pipeline_{overlap_source}"
    system_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for track in args.tracks:
        counts = speaker_counts(args.eval_root, track)
        for session in args.sessions or sessions_in(args.eval_root, track):
            k = counts[session] if speaker_count == "given" else None
            jobs.append((session, track, k))
    (system_dir / "settings.json").write_text(json.dumps({
        "system": args.system, "overlap_source": overlap_source, "speaker_count": speaker_count,
        "from_decision": str(args.from_decision) if args.from_decision else None,
        "ubm": args.ubm.name, "rttm_id": args.rttm_id, "max_regions": args.max_regions,
        "recordings": [f"{s}_{t}" for s, t, _ in jobs], "started": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "main_py": "defaults (frozen configuration) plus the two settings above"}, indent=2), encoding="utf-8")
    print(f"{args.system}: {len(jobs)} recordings, overlap {overlap_source}, speaker count {speaker_count}, "
          f"{args.jobs} in parallel x {args.threads} threads")
    started = time.perf_counter()
    status = []
    if not args.score_only:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_recording, args, s, t, k, pipeline_dir, system_dir, overlap_source)
                       for s, t, k in jobs]
            status = [f.result() for f in futures]
    scores = [r for r in (score_recording(args, s, t, k, system_dir) for s, t, k in jobs) if r is not None]
    write_summary(args, system_dir, scores, status, overlap_source, speaker_count)
    failed = [s for s in status if not s["ok"]]
    print(f"{args.system}: {len(scores)} of {len(jobs)} recordings scored, {len(failed)} failed, "
          f"{(time.perf_counter() - started) / 60:.1f} min. Summary: {system_dir / 'summary.md'}")
    return 1 if failed or len(scores) < len(jobs) else 0


if __name__ == "__main__":
    sys.exit(main())
