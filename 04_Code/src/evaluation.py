"""Scoring of diarization output against the reference: DER per session and per track.

A system writes one RTTM per recording:  <hyp_dir>/<track>/<session>.rttm
(file ID inside: <session>_<track>, speaker labels anonymous). It is scored against

  outputs/dataset_analysis/reference/<track>/<session>.rttm   (from the track's own TextGrid)
  outputs/dataset_analysis/uem/<track>/<session>.uem          (0 to the end of the WAV)

with the NIST md-eval method in analysis_utils.der(): zero collar, overlap scored, as in the challenge.
`max_minutes` cuts the scored region to the first N minutes (for quick runs).
Pooled per-track numbers sum seconds over sessions, so long sessions weigh more.
"""
from __future__ import annotations

import csv
import subprocess
from datetime import datetime
from pathlib import Path

from .analysis_utils import der, der_percent, read_rttm, read_uem, recording_id
from .config import PROJECT_ROOT, REFERENCE_DIR, RESULTS_DIR, UEM_DIR

RESULTS_CSV = RESULTS_DIR / "der_results.csv"
CSV_FIELDS = ["run_at", "git", "config", "description", "track", "session", "max_minutes", "collar",
              "DER", "miss", "FA", "confusion", "total_s", "miss_s", "fa_s", "conf_s",
              "n_ref_speakers", "n_hyp_speakers"]


def read_recording(path: Path, file_id: str) -> dict:
    """{speaker: intervals} of one recording from an RTTM file (the file ID must match, or be the only one)."""
    by_file = read_rttm(path)
    if file_id in by_file:
        return by_file[file_id]
    if len(by_file) == 1:
        return next(iter(by_file.values()))
    if not by_file:
        return {}
    raise ValueError(f"{path}: no file ID {file_id} among {sorted(by_file)}")


def load_reference(track: str, session: str) -> dict:
    return read_recording(REFERENCE_DIR / track / f"{session}.rttm", recording_id(session, track))


def load_uem(track: str, session: str, max_minutes: float | None = None) -> tuple[float, float]:
    u0, u1 = read_uem(UEM_DIR / track / f"{session}.uem")[recording_id(session, track)]
    return (u0, min(u1, u0 + 60.0 * max_minutes)) if max_minutes else (u0, u1)


def hyp_path(hyp_dir, track: str, session: str) -> Path:
    return Path(hyp_dir) / track / f"{session}.rttm"


def score_session(hyp: dict, track: str, session: str, max_minutes: float | None = None,
                  collar: float = 0.0) -> dict:
    """Seconds (total_s, miss_s, fa_s, conf_s) plus speaker counts inside the scored region."""
    uem = load_uem(track, session, max_minutes)
    ref = load_reference(track, session)
    res = der(ref, hyp, uem=uem, collar=collar)
    active = lambda d: sum(any(s < uem[1] and e > uem[0] for s, e in ivs) for ivs in d.values())  # noqa: E731
    return {**res, "n_ref_speakers": active(ref), "n_hyp_speakers": active(hyp)}


def score_system(hyp_dir, sessions, tracks, max_minutes: float | None = None, collar: float = 0.0) -> list[dict]:
    """One row per (track, session) plus one pooled row per track (session = "ALL")."""
    rows = []
    for track in tracks:
        per_track = []
        for session in sessions:
            path = hyp_path(hyp_dir, track, session)
            if not path.is_file():
                raise FileNotFoundError(f"Missing hypothesis RTTM: {path}")
            res = score_session(read_recording(path, recording_id(session, track)), track, session,
                                max_minutes, collar)
            per_track.append(res)
            rows.append({"track": track, "session": session, **res, **der_percent(res)})
        pooled = {k: sum(r[k] for r in per_track) for k in ("total_s", "miss_s", "fa_s", "conf_s")}
        rows.append({"track": track, "session": "ALL", **pooled, **der_percent(pooled),
                     "n_ref_speakers": "", "n_hyp_speakers": ""})
    return rows


def git_version() -> str:
    """Short commit hash, with '+dirty' if tracked files have uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_results(rows, config: str, description: str, max_minutes, collar: float,
                   csv_path=RESULTS_CSV) -> Path:
    """Append scored rows to the results CSV (header written when the file is new)."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.is_file()
    stamp, version = datetime.now().isoformat(timespec="seconds"), git_version()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            out = {"run_at": stamp, "git": version, "config": config, "description": description,
                   "max_minutes": max_minutes or "", "collar": collar, **r}
            for k in ("DER", "miss", "FA", "confusion"):
                out[k] = f"{r[k]:.2f}"
            for k in ("total_s", "miss_s", "fa_s", "conf_s"):
                out[k] = f"{r[k]:.2f}"
            w.writerow(out)
    return csv_path


def format_table(rows) -> str:
    """Plain-text table of the scored rows, pooled rows marked."""
    head = f"{'track':5} {'session':11} {'DER':>7} {'miss':>7} {'FA':>7} {'conf':>7} {'ref spk':>7} {'hyp spk':>7}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['track']:5} {r['session']:11} {r['DER']:7.2f} {r['miss']:7.2f} {r['FA']:7.2f} "
                     f"{r['confusion']:7.2f} {str(r['n_ref_speakers']):>7} {str(r['n_hyp_speakers']):>7}")
        if r["session"] == "ALL":
            lines.append("")
    return "\n".join(lines)
