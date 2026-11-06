"""Export the windowed SepFormer segments of a recording as WAV files (input for B2, MFCC).

Writes outputs/separated/<session>_<track>/win<w>_hop<h>_<mode>_drop<d>/:
  w<window>_<start>_o<k>.wav   one 2 s segment per kept SepFormer output (o0 / o1), or _mix.wav for an
                               unseparated window (mode=overlap); 16 kHz, 16-bit mono, zeros outside the VAD
  segments.csv                 file, start, end (s, in the recording), window, out, level_db, rel_db

Segments are NOT linked across windows (output order is arbitrary per window): the clustering decides
who is who. Runs SepFormer only for windows that are not cached yet (data/sepwin16k/).

    ../.venv/Scripts/python.exe scripts/export_separated.py --session 20260924-5 --track D1 --max-minutes 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diarization.separate_windows import export_wav, segments   # noqa: E402
from src.config import OUTPUTS_DIR                               # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--session", required=True)
    p.add_argument("--track", required=True, choices=["D1", "R1"])
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--win", type=float, default=2.0)
    p.add_argument("--hop", type=float, default=1.0)
    p.add_argument("--mode", default="all", choices=["all", "overlap"])
    p.add_argument("--drop-db", type=float, default=15.0)
    p.add_argument("--wiener", type=float, default=None)
    a = p.parse_args()

    segs = segments(a.session, a.track, a.mode, a.drop_db, a.win, a.hop, wiener=a.wiener, max_minutes=a.max_minutes)
    out = OUTPUTS_DIR / "separated" / f"{a.session}_{a.track}" / f"win{a.win:g}_hop{a.hop:g}_{a.mode}_drop{a.drop_db:g}"
    export_wav(segs, out)
    print(f"{len(segs)} segments -> {out}")


if __name__ == "__main__":
    main()
