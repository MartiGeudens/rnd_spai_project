"""Write the speaker labelling of saved candidate lists as RTTM files that evaluate.py can score.

main.py --stop-after b2 saves, for each recording and B2 variant,
    <pipeline-dir>/<session>/<track>/b2/<variant>/<session>_<track>_candidates.json

Each candidate gets one speaker label:
  - its clustering label ("cluster_speaker"): solo pieces, and streams in stream mode "cluster";
  - otherwise the speaker model with the highest score: gap stretches, and streams in stream mode "score".
The streams of one overlap region are not assigned jointly and labels are not smoothed over time
(both happen later in the pipeline), so two streams of one region can get the same label; the
scorer then counts one speaker there.

Output: <out-dir>/<track>/<session>.rttm with file ID <session>_<track>, as evaluate.py expects.

Usage (from the project folder):
    python scripts/candidates_to_rttm.py --variant V2 --sessions 20260923-2 --tracks D1 R1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project folder
from src.analysis_utils import merge, recording_id, setup_console, write_rttm  # noqa: E402
from src.config import OUTPUTS_DIR, TRACK_DEVICES  # noqa: E402

PIPELINE_DIR = OUTPUTS_DIR / "pipeline"


def candidates_path(pipeline_dir, session: str, track: str, variant: str) -> Path:
    """Where main.py saves the candidate list of one recording and variant."""
    return Path(pipeline_dir) / session / track / "b2" / variant / f"{session}_{track}_candidates.json"


def system_dir(variant: str, prefix: str = "candidates") -> Path:
    """Default folder of the RTTM files of one variant: outputs/systems/<prefix>_<variant>/."""
    return OUTPUTS_DIR / "systems" / f"{prefix}_{variant}"


def candidate_label(candidate: dict) -> int:
    """Clustering label when there is one, otherwise the best-scoring speaker (0-based)."""
    if candidate.get("cluster_speaker") is not None:
        return int(candidate["cluster_speaker"])
    return int(np.argmax(candidate["speaker_scores"]))


def labelling(candidates: list[dict]) -> tuple[dict[str, list[tuple[float, float]]], Counter]:
    """({speaker: merged intervals}, number of candidates per (kind, labelling rule))."""
    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    counts: Counter = Counter()
    for c in candidates:
        rule = "cluster label" if c.get("cluster_speaker") is not None else "best score"
        counts[(c["kind"], rule)] += 1
        intervals[f"spk{candidate_label(c) + 1:02d}"].append((float(c["start_time"]), float(c["end_time"])))
    return {spk: merge(ivs) for spk, ivs in intervals.items()}, counts


def load_candidates(pipeline_dir, session: str, track: str, variant: str) -> list[dict]:
    path = candidates_path(pipeline_dir, session, track, variant)
    if not path.is_file():
        raise FileNotFoundError(f"No candidate list: {path} (run main.py --stop-after b2 --variant {variant})")
    return json.loads(path.read_text(encoding="utf-8"))


def convert(pipeline_dir, out_dir, variant: str, session: str, track: str) -> Path:
    """Write one recording's labelling as <out_dir>/<track>/<session>.rttm; return the path."""
    speakers, counts = labelling(load_candidates(pipeline_dir, session, track, variant))
    out = Path(out_dir) / track / f"{session}.rttm"
    out.parent.mkdir(parents=True, exist_ok=True)
    n_lines = write_rttm(out, recording_id(session, track), speakers)
    summary = ", ".join(f"{kind}/{rule} {n}" for (kind, rule), n in sorted(counts.items()))
    print(f"{session} {track} {variant}: {len(speakers)} speaker label(s), {n_lines} RTTM lines ({summary})")
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, help="B2 variant folder name (main.py --variant)")
    p.add_argument("--sessions", nargs="+", required=True)
    p.add_argument("--tracks", nargs="+", default=list(TRACK_DEVICES), choices=TRACK_DEVICES)
    p.add_argument("--pipeline-dir", type=Path, default=PIPELINE_DIR, help="main.py --out-dir")
    p.add_argument("--out-dir", type=Path, help="RTTM folder (default: outputs/systems/candidates_<variant>)")
    return p.parse_args()


def main():
    setup_console()
    args = parse_args()
    out_dir = args.out_dir or system_dir(args.variant)
    for session in args.sessions:
        for track in args.tracks:
            convert(args.pipeline_dir, out_dir, args.variant, session, track)
    print(f"RTTM folder: {out_dir}")


if __name__ == "__main__":
    main()
