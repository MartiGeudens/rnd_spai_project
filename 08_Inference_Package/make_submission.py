"""Turn the evaluation-set RTTM of one track into the OpenBench submission ZIP, with the format checks.

Input: the per-track RTTM written by 04_Code/scripts/run_evaluation.py
       (<out-root>/<system>/<system>_<track>.rttm, file ID = session ID).
Output: <out-dir>/ESD-ON_<track>.zip holding one submission.rttm at the ZIP root.

Checks (from the organisers' submission guide): ten fields per row, channel 1, start >= 0,
duration > 0, start + duration <= the audio duration, every evaluation session present.

Usage (from 04_Code/):
    python ../08_Inference_Package/make_submission.py --system-dir outputs/evaluation/A_frozen \
        --eval-root <evaluation set folder> --tracks D1 R1
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import soundfile as sf


def check(rttm: Path, audio_dir: Path) -> list[str]:
    durations = {w.stem: sf.info(str(w)).duration for w in audio_dir.glob("*.wav")}
    problems, seen = [], set()
    for n, line in enumerate(rttm.read_text(encoding="utf-8").splitlines(), 1):
        f = line.split()
        if len(f) != 10 or f[0] != "SPEAKER" or f[2] != "1":
            problems.append(f"line {n}: not a 10-field SPEAKER row with channel 1")
            continue
        session, start, dur = f[1], float(f[3]), float(f[4])
        seen.add(session)
        if session not in durations:
            problems.append(f"line {n}: unknown session {session}")
        elif start < 0 or dur <= 0 or start + dur > durations[session] + 1e-6:
            problems.append(f"line {n}: segment {start:.3f}+{dur:.3f} outside 0..{durations[session]:.3f}")
    missing = sorted(set(durations) - seen)
    if missing:
        problems.append(f"sessions without any segment: {', '.join(missing)}")
    return problems


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--system-dir", type=Path, required=True, help="e.g. outputs/evaluation/A_frozen")
    p.add_argument("--eval-root", type=Path, required=True, help="folder with EAR1_Test_<track>_audio/")
    p.add_argument("--tracks", nargs="+", default=["D1", "R1"])
    p.add_argument("--out-dir", type=Path, help="default: <system-dir>/submission")
    a = p.parse_args()
    out_dir = a.out_dir or a.system_dir / "submission"
    out_dir.mkdir(parents=True, exist_ok=True)
    for track in a.tracks:
        rttm = a.system_dir / f"{a.system_dir.name}_{track}.rttm"
        problems = check(rttm, a.eval_root / f"EAR1_Test_{track}_audio")
        for msg in problems:
            print(f"{track}: {msg}")
        if problems:
            raise SystemExit(f"{track}: {len(problems)} problem(s), no ZIP written")
        zip_path = out_dir / f"ESD-ON_{track}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(rttm, "submission.rttm")
        print(f"{track}: {zip_path} ({sum(1 for _ in rttm.open(encoding='utf-8'))} segments)")


if __name__ == "__main__":
    main()
