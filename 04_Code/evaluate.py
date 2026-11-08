"""Score a system's RTTM files: DER (miss / false alarm / confusion) per session and per track.

Expects <hyp-dir>/<track>/<session>.rttm, scores against the reference RTTMs in
outputs/dataset_analysis/reference/ (zero collar, overlap scored), prints a table and
appends the rows to results/der_results.csv with the config name and a description.

Usage (from 04_Code/):
    python evaluate.py outputs/systems/baseline --split tune --config baseline --desc "MFCC + AHC"
    python evaluate.py outputs/systems/baseline --sessions 20260908-1 --tracks D1 --max-minutes 5
"""
import argparse
from pathlib import Path

from src.analysis_utils import setup_console
from src.config import SPLITS, TRACK_DEVICES
from src.evaluation import RESULTS_CSV, append_results, format_table, score_system


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("hyp_dir", type=Path, help="Folder with <track>/<session>.rttm")
    p.add_argument("--split", choices=sorted(SPLITS), default="tune", help="Session list from src/config.py")
    p.add_argument("--sessions", nargs="*", help="Explicit sessions (overrides --split)")
    p.add_argument("--tracks", nargs="*", default=list(TRACK_DEVICES), choices=TRACK_DEVICES)
    p.add_argument("--max-minutes", type=float, help="Score only the first N minutes")
    p.add_argument("--collar", type=float, default=0.0, help="Challenge: 0")
    p.add_argument("--config", help="Config name for the results CSV (default: hyp_dir name)")
    p.add_argument("--desc", default="", help="Short description of the config")
    p.add_argument("--results-csv", type=Path, default=RESULTS_CSV)
    p.add_argument("--no-log", action="store_true", help="Print only, do not append to the CSV")
    return p.parse_args()


def main():
    setup_console()
    args = parse_args()
    sessions = args.sessions or list(SPLITS[args.split])
    rows = score_system(args.hyp_dir, sessions, args.tracks, args.max_minutes, args.collar)
    print(format_table(rows))
    if not args.no_log:
        path = append_results(rows, args.config or args.hyp_dir.name, args.desc, args.max_minutes,
                              args.collar, args.results_csv)
        print(f"Appended {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
