"""Run the diarization pipeline on a set of sessions and tracks, write RTTMs, score them.

Writes outputs/systems/<name>/<track>/<session>.rttm and config.json, prints DER per session
and track, and appends the rows to results/der_results.csv (unless --no-log).

Usage (from 04_Code/):
    python run_pipeline.py --name baseline --split tune --max-minutes 5 --desc "MFCC + AHC"
    python run_pipeline.py --name base_t08 --split tune --set threshold=0.8 --no-log
    python run_pipeline.py --name base --split holdout --set threshold=0.8 --desc "held-out"
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from diarization.pipeline import Config, diarize
from src.analysis_utils import recording_id, setup_console, write_rttm
from src.config import OUTPUTS_DIR, SPLITS, TRACK_DEVICES
from src.evaluation import RESULTS_CSV, append_results, format_table, hyp_path, score_system


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="System name: outputs/systems/<name>/")
    p.add_argument("--split", choices=sorted(SPLITS), default="tune")
    p.add_argument("--sessions", nargs="*", help="Explicit sessions (overrides --split)")
    p.add_argument("--tracks", nargs="*", default=list(TRACK_DEVICES), choices=TRACK_DEVICES)
    p.add_argument("--max-minutes", type=float, help="Process and score only the first N minutes")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Config overrides")
    p.add_argument("--desc", default="", help="Short description for the results CSV")
    p.add_argument("--jobs", type=int, default=7, help="Recordings processed in parallel")
    p.add_argument("--results-csv", type=Path, default=RESULTS_CSV)
    p.add_argument("--no-log", action="store_true", help="Do not append to the results CSV")
    return p.parse_args()


def run_one(session: str, track: str, cfg: Config, max_minutes, out_dir: Path) -> tuple[str, str, float]:
    t0 = time.time()
    hyp = diarize(session, track, cfg, max_minutes)
    path = hyp_path(out_dir, track, session)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_rttm(path, recording_id(session, track), hyp)
    return session, track, time.time() - t0


def main():
    setup_console()
    args = parse_args()
    cfg = Config.from_overrides(args.set)
    sessions = args.sessions or list(SPLITS[args.split])
    out_dir = OUTPUTS_DIR / "systems" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"config": cfg.as_dict(), "sessions": sessions,
                                                     "tracks": args.tracks, "max_minutes": args.max_minutes},
                                                    indent=2), encoding="utf-8")
    jobs = [(s, t) for t in args.tracks for s in sessions]
    # Share the CPU cores between the worker processes (torch/BLAS read this at import).
    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // max(1, min(args.jobs, len(jobs))))))
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(jobs)))) as pool:
        for session, track, sec in pool.map(run_one, *zip(*[(s, t, cfg, args.max_minutes, out_dir)
                                                             for s, t in jobs])):
            print(f"  {track} {session}: {sec:.0f} s", flush=True)

    rows = score_system(out_dir, sessions, args.tracks, args.max_minutes)
    print(format_table(rows))
    if not args.no_log:
        changed = {k: v for k, v in cfg.as_dict().items() if v != getattr(Config(), k)}
        desc = args.desc + (f" [{', '.join(f'{k}={v}' for k, v in changed.items())}]" if changed else "")
        append_results(rows, args.name, desc.strip(), args.max_minutes, 0.0, args.results_csv)
        print(f"Appended {len(rows)} rows to {args.results_csv}")


if __name__ == "__main__":
    main()
