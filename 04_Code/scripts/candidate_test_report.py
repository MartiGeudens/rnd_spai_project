"""Build results/b2_test_report.md from results/b2_der_results.csv and the files main.py saved.

Tables:
  1. DER per recording and pooled, next to the team's systems in results/der_results.csv
  2. pooled error breakdown (miss / false alarm / confusion) of each variant
  3. per recording and variant: errors, speakers found vs reference, share of the largest speaker
     label, candidates per kind, B2 run time
  4. per recording: detected overlap vs reference overlap, separated regions, B1 run times

A section "## Observations" written by hand in an existing report is kept when the report is rebuilt.

Usage (from the project folder):
    python scripts/candidate_test_report.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.analysis_utils import count_profile, merge, setup_console  # noqa: E402
from src.config import HOLDOUT_SESSIONS, OUTPUTS_DIR, RESULTS_DIR, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference  # noqa: E402

from candidates_to_rttm import candidates_path, labelling  # noqa: E402

RESULTS_CSV = RESULTS_DIR / "b2_der_results.csv"
TEAM_CSV = RESULTS_DIR / "der_results.csv"
REPORT = RESULTS_DIR / "b2_test_report.md"
PIPELINE_DIR = OUTPUTS_DIR / "pipeline"

TEAM_CONFIGS = {                       # team systems shown for comparison (results/der_results.csv)
    "r0_one_speaker": "row 0",
    "r1_mfcc_ahc": "row 1",
    "r3_wiener": "row 3",
    "r4a_ov_second": "row 4a",
    "r4b_ov_sepformer": "row 4b",
}
TEAM_DESCRIPTIONS = {
    "r0_one_speaker": "all speech labelled as one speaker",
    "r1_mfcc_ahc": "MFCC windows (1.5 s), AHC",
    "r3_wiener": "row 1 + GMM resegmentation (Viterbi) + Wiener filter (gain floor 0.3)",
    "r4a_ov_second": "row 3 + overlap detector, second-best GMM as the second speaker",
    "r4b_ov_sepformer": "row 3 + overlap detector + SepFormer + Hungarian assignment",
}
OUR_PREFIX = "cand_"
SESSION_ORDER = list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS)


# ============================================================================ reading

def read_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group_of(row: dict) -> str:
    """'tune', 'holdout' or a session ID, from the '(...)' tag in the description."""
    tags = re.findall(r"\((tune|holdout|\d{8}-\d+)\)", row.get("description", ""))
    return tags[-1] if tags else "?"


def latest(rows: list[dict]) -> dict:
    """{(config, group, track, session): newest full-recording, zero-collar row}."""
    out = {}
    for r in rows:
        if r.get("max_minutes") or float(r.get("collar") or 0) != 0:
            continue
        key = (r["config"], group_of(r), r["track"], r["session"])
        if key not in out or r["run_at"] >= out[key]["run_at"]:
            out[key] = r
    return out


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def recording_dir(pipeline_dir: Path, session: str, track: str) -> Path:
    return Path(pipeline_dir) / session / track


def detected_overlap(pipeline_dir: Path, session: str, track: str) -> list[tuple[float, float]] | None:
    path = recording_dir(pipeline_dir, session, track) / "b1" / "overlap_regions.csv"
    if not path.is_file():
        return None
    return [(float(r["start"]), float(r["end"])) for r in read_rows(path)]


def reference_overlap(session: str, track: str) -> list[tuple[float, float]]:
    bounds, counts = count_profile(load_reference(track, session))
    return merge([(s, e) for s, e, c in zip(bounds[:-1], bounds[1:], counts) if c >= 2])


def length(intervals) -> float:
    return sum(e - s for s, e in intervals)


def intersection(a, b) -> float:
    """Total length of the intersection of two sorted, non-overlapping interval lists."""
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        total += max(0.0, hi - lo)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


# ============================================================================ formatting

def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def num(value, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "–"


def session_sort(session: str) -> tuple:
    return (SESSION_ORDER.index(session) if session in SESSION_ORDER else len(SESSION_ORDER), session)


# ============================================================================ sections

def setup_section(pipeline_dir: Path, recordings, variants: list[str], ours: dict) -> str:
    b1 = [read_json(recording_dir(pipeline_dir, s, t) / "b1" / "b1_settings.json") for s, t in recordings]
    b1 = [x for x in b1 if x]

    def values(key):
        return ", ".join(sorted({str(x.get(key)) for x in b1})) or "–"

    ubms = set()
    for s, t in recordings:
        for v in variants:
            path = candidates_path(pipeline_dir, s, t, v).with_name(f"{s}_{t}_candidates_settings.json")
            if path.is_file():                     # not every variant ran on every recording
                ubms.add(read_json(path).get("settings", {}).get("ubm", "–"))
    descriptions = {}
    for (config, _, _, _), row in ours.items():
        descriptions[config] = re.sub(r"\s*\((tune|holdout|\d{8}-\d+)\)\s*$", "", row["description"])
    variant_rows = [[c.removeprefix(OUR_PREFIX), d] for c, d in sorted(descriptions.items())]
    return "\n".join([
        "## Setup",
        "",
        "- `main.py` runs up to the candidate list (`--stop-after b2`); the assignment, tracking and "
        "timeline steps after it are not run.",
        "- Input: the D1 or R1 recording resampled to 16 kHz, and the Oracle VAD from the track's TextGrid.",
        f"- B1: overlap detector threshold {values('overlap_threshold')}; Wiener filter at 16 kHz, gain floor "
        f"{values('wiener_floor')}; SepFormer `{values('separator_model')}` on every detected overlap region, "
        f"context {values('separator_context')} s.",
        f"- Speaker models: UBM `{', '.join(sorted(ubms))}`.",
        "- Scored labelling: every candidate gets its clustering label, or, when it has none (gap stretches; "
        "streams in stream mode \"score\"), the speaker with the highest score. Streams of one overlap region are "
        "not assigned jointly and labels are not smoothed over time, so two streams of one region can get the "
        "same label.",
        "- Scoring: `evaluate.py` (zero collar, overlap scored) against the same reference files as "
        "`results/der_results.csv`. The team rows below come from that file (their own pipeline) and are shown "
        "for comparison.",
        "- Each B1 result is computed once per recording; all variants of a recording use the same B1 output.",
        "",
        "Variants:",
        "",
        table(["Variant", "B2 settings"], variant_rows),
        "",
        "Team rows (from the descriptions in `results/der_results.csv`):",
        "",
        table(["Row", "System"], [[TEAM_CONFIGS[c], d] for c, d in TEAM_DESCRIPTIONS.items()]),
    ])


def der_section(ours: dict, team: dict, recordings) -> str:
    our_configs = sorted({k[0] for k in ours})
    team_configs = [c for c in TEAM_CONFIGS if any(k[0] == c for k in team)]
    header = ["Recording"] + [TEAM_CONFIGS[c] for c in team_configs] + [c.removeprefix(OUR_PREFIX) for c in our_configs]
    parts = ["## DER per recording (%)", "",
             "Team rows from `results/der_results.csv`; V-columns from `results/b2_der_results.csv`.", ""]

    def cell(source, config, track, session, group=None):
        rows = [row for (c, g, t, s), row in source.items()
                if c == config and t == track and s == session and (group is None or g == group)]
        return num(max(rows, key=lambda row: row["run_at"])["DER"]) if rows else "–"

    for track in ("D1", "R1"):
        sessions = sorted({s for s, t in recordings if t == track}, key=session_sort)
        if not sessions:
            continue
        rows = [[s] + [cell(team, c, track, s) for c in team_configs] + [cell(ours, c, track, s) for c in our_configs]
                for s in sessions]
        for group, label in (("tune", "Tune, pooled"), ("holdout", "Hold-out, pooled")):
            if any(k[1] == group and k[2] == track and k[3] == "ALL" for k in ours):
                rows.append([f"**{label}**"] + [cell(team, c, track, "ALL", group) for c in team_configs]
                            + [cell(ours, c, track, "ALL", group) for c in our_configs])
        parts += [f"### {track}", "", table(header, rows), ""]
    return "\n".join(parts)


def pooled_section(ours: dict) -> str:
    rows = []
    for (config, group, track, session), r in sorted(ours.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        if session != "ALL":
            continue
        rows.append([config.removeprefix(OUR_PREFIX), track, group, num(r["DER"]), num(r["miss"]), num(r["FA"]),
                     num(r["confusion"]), num(r["total_s"], 0)])
    return "\n".join(["## Error breakdown, pooled (%)", "",
                      table(["Variant", "Track", "Sessions", "DER", "Miss", "False alarm", "Confusion",
                             "Speaker time (s)"], rows)])


def newest_per_recording(ours: dict) -> dict:
    """{(config, track, session): newest row}: a recording scored in two session groups appears once."""
    out = {}
    for (config, _, track, session), row in ours.items():
        key = (config, track, session)
        if session != "ALL" and (key not in out or row["run_at"] >= out[key]["run_at"]):
            out[key] = row
    return out


def recording_section(ours: dict, pipeline_dir: Path, recordings) -> str:
    rows = []
    per_recording = newest_per_recording(ours)
    for session, track in sorted(recordings, key=lambda st: (st[1], session_sort(st[0]))):
        for (config, t, s), r in sorted(per_recording.items()):
            if s != session or t != track:
                continue
            variant = config.removeprefix(OUR_PREFIX)
            cand_path = candidates_path(pipeline_dir, session, track, variant)
            settings = read_json(cand_path.with_name(f"{session}_{track}_candidates_settings.json")).get("settings", {})
            share = "–"
            if cand_path.is_file():
                speakers, _ = labelling(json.loads(cand_path.read_text(encoding="utf-8")))
                times = [length(ivs) for ivs in speakers.values()]
                share = num(100 * max(times) / sum(times)) if times and sum(times) > 0 else "–"
            b2_time = sum((settings.get("timings_s") or {}).values())
            rows.append([session, track, variant, num(r["DER"]), num(r["miss"]), num(r["FA"]), num(r["confusion"]),
                         f"{settings.get('k', '–')} / {r['n_ref_speakers']}", share,
                         f"{settings.get('n_solo', '–')} / {settings.get('n_stream', '–')} / {settings.get('n_gap', '–')}",
                         num(b2_time / 60) if b2_time else "–"])
    return "\n".join([
        "## Per recording and variant", "",
        "Speakers: found by the clustering / in the reference. Largest label: share of the labelled speaker time "
        "that carries the most frequent label. Candidates: solo pieces / separated streams / gap stretches.", "",
        table(["Session", "Track", "Variant", "DER", "Miss", "FA", "Conf.", "Speakers", "Largest label (%)",
               "Candidates", "B2 time (min)"], rows)])


def overlap_section(pipeline_dir: Path, recordings) -> str:
    rows = []
    for session, track in sorted(recordings, key=lambda st: (st[1], session_sort(st[0]))):
        detected = detected_overlap(pipeline_dir, session, track)
        b1 = read_json(recording_dir(pipeline_dir, session, track) / "b1" / "b1_settings.json")
        if detected is None or not b1:
            continue
        ref = reference_overlap(session, track)
        hit = intersection(merge(detected), ref)
        det_s, ref_s = length(detected), length(ref)
        t = b1.get("timings_s", {})
        rows.append([session, track, len(detected), num(det_s, 0), num(ref_s, 0),
                     num(hit / det_s, 2) if det_s else "–", num(hit / ref_s, 2) if ref_s else "–",
                     b1.get("n_separated_regions", "–"), num(t.get("wiener_s", 0) / 60), num(t.get("sepformer_s", 0) / 60),
                     num(sum(t.values()) / 60)])
    return "\n".join([
        "## Overlap detection and B1 per recording", "",
        "Precision: share of the detected overlap time that is reference overlap (two or more speakers). "
        "Recall: share of the reference overlap time that was detected.", "",
        table(["Session", "Track", "Regions", "Detected (s)", "Reference overlap (s)", "Precision", "Recall",
               "Separated regions", "Wiener (min)", "SepFormer (min)", "B1 total (min)"], rows)])


# ============================================================================ report

def build_report(results_csv=RESULTS_CSV, pipeline_dir=PIPELINE_DIR, team_csv=TEAM_CSV, out=REPORT) -> Path:
    ours = {k: r for k, r in latest(read_rows(results_csv)).items() if k[0].startswith(OUR_PREFIX)}
    team = {k: r for k, r in latest(read_rows(team_csv)).items() if k[0] in TEAM_CONFIGS}
    if not ours:
        raise SystemExit(f"No scored variants in {results_csv}")
    recordings = sorted({(s, t) for (_, _, t, s) in ours if s != "ALL"})
    variants = sorted({c.removeprefix(OUR_PREFIX) for c, _, _, _ in ours})

    out = Path(out)
    kept = ""
    if out.is_file():
        text = out.read_text(encoding="utf-8")
        if "## Observations" in text:
            kept = text[text.index("## Observations"):].rstrip() + "\n"
    sections = [
        "# Speaker candidate tests (main.py up to B2)",
        "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/candidate_test_report.py` from "
        f"`{Path(results_csv).name}` and the saved pipeline outputs.",
        "",
        setup_section(Path(pipeline_dir), recordings, variants, ours),
        "",
        der_section(ours, team, recordings),
        pooled_section(ours),
        "",
        recording_section(ours, Path(pipeline_dir), recordings),
        "",
        overlap_section(Path(pipeline_dir), recordings),
        "",
        kept or "## Observations\n\n(added after review)\n",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sections), encoding="utf-8")
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-csv", type=Path, default=RESULTS_CSV)
    p.add_argument("--team-csv", type=Path, default=TEAM_CSV)
    p.add_argument("--pipeline-dir", type=Path, default=PIPELINE_DIR)
    p.add_argument("--out", type=Path, default=REPORT)
    return p.parse_args()


def main():
    setup_console()
    args = parse_args()
    path = build_report(args.results_csv, args.pipeline_dir, args.team_csv, args.out)
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
