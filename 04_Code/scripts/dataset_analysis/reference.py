"""Reference RTTM per track and the oracle-VAD replica.

For every session, for D1 (Fixed track) and R1 (Moving track), from that device's
own TextGrid:

  outputs/dataset_analysis/reference/<dev>/<session>.rttm   who spoke when (the answer key)
  outputs/dataset_analysis/reference/<dev>/ALL.rttm         all sessions in one file
  outputs/dataset_analysis/vad/<dev>/<session>.lab          oracle-VAD replica: union of everyone's
                                                            speech, names removed ("start end speech")
  outputs/dataset_analysis/uem/<dev>/<session>.uem          scored region: 0 to the end of the WAV
  outputs/dataset_analysis/reference/reference_summary.csv  one row per session and device

File IDs inside RTTM/UEM are <session>_<device>, e.g. 20260911-1_D1.

Rule: a system may only take the VAD replica as input. The reference RTTM is for
scoring only; its boundaries would give away speaker changes and overlaps.
Switch to the official VAD files once the organisers release them.

Every file is read back after writing and compared with what was meant to be written.

Usage (from the repository root):
    python scripts/dataset_analysis/reference.py
    python scripts/dataset_analysis/reference.py --sessions 20260911-1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository root, so "src" can be imported
from src.analysis_utils import (DATASET_ROOT, OUT_DIR, TRACK_DEVICES, list_sessions, make_out_dir,  # noqa: E402
                                overlap_stats, read_lab, read_official_split, read_rttm, read_textgrid,
                                read_uem, recording_id, save_settings, session_files, setup_console,
                                speaker_aliases, speaker_intervals, total, union, write_lab, write_rttm,
                                write_uem)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT, help="Dataset folder (read-only).")
    p.add_argument("--sessions", nargs="*", help="Only these sessions (default: all).")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--devices", nargs="*", default=list(TRACK_DEVICES), help="Default: D1 R1")
    return p.parse_args()


def same(a, b, tol=0.0015) -> bool:
    """Interval lists equal within the 1 ms rounding of the written files."""
    return len(a) == len(b) and (not a or bool(np.all(np.abs(np.array(a) - np.array(b)) <= tol)))


def main():
    setup_console()
    args = parse_args()
    out_dir = make_out_dir(args.out_dir, args.data_root)
    split = read_official_split(args.data_root)
    sessions = list_sessions(args.data_root, args.sessions)

    rows, problems = [], []
    for dev in [d.upper() for d in args.devices]:
        ref_dir, vad_dir, uem_dir = (make_out_dir(out_dir / sub / dev, args.data_root) for sub in ("reference", "vad", "uem"))
        (ref_dir / "ALL.rttm").write_text("", encoding="utf-8")
        for session in sessions:
            f = session_files(args.data_root, session).get(dev)
            if f is None or f["textgrid"] is None:
                problems.append(f"{session}/{dev}: no TextGrid, skipped")
                continue
            tg = read_textgrid(f["textgrid"])
            length = sf.info(str(f["wav"])).duration if f["wav"] is not None else tg["xmax"]
            spk = speaker_intervals(tg, speaker_aliases(args.data_root, session), end=length)
            vad = union(spk)
            fid = recording_id(session, dev)

            n_turns = write_rttm(ref_dir / f"{session}.rttm", fid, spk)
            write_rttm(ref_dir / "ALL.rttm", fid, spk, append=True)
            write_lab(vad_dir / f"{session}.lab", vad)
            write_uem(uem_dir / f"{session}.uem", fid, 0.0, length)

            back = read_rttm(ref_dir / f"{session}.rttm").get(fid, {})
            ok = (set(back) == set(spk) and all(same(back[k], spk[k]) for k in spk)
                  and same(read_lab(vad_dir / f"{session}.lab"), vad)
                  and abs(read_uem(uem_dir / f"{session}.uem")[fid][1] - length) < 0.0015)
            if not ok:
                problems.append(f"{session}/{dev}: written files do not read back the same")

            st = overlap_stats(spk)
            rows.append({"session": session, "official_split": split.get(session, ""), "device": dev,
                         "file_id": fid, "length_s": length, "n_speakers": len(spk), "speakers": ";".join(spk),
                         "n_turns": n_turns, "n_vad_regions": len(vad), "speech_s": total(vad),
                         "overlap_s": st["overlap_s"], "read_back_ok": ok})
            print(f"{dev} {session}: {len(spk)} speakers, {n_turns} turns, {len(vad)} VAD regions"
                  + ("" if ok else "  READ-BACK MISMATCH"), flush=True)

    df = pd.DataFrame(rows)
    make_out_dir(out_dir / "reference", args.data_root)
    df.to_csv(out_dir / "reference" / "reference_summary.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    save_settings(out_dir / "reference", __file__, args)

    print(f"\nWrote reference RTTM, VAD and UEM files for {len(df)} recordings under {out_dir}")
    if args.sessions:
        print("Note: ALL.rttm contains only the sessions of this run.")
    for dev, sub in (df.groupby("device") if not df.empty else []):
        print(f"  {dev}: {len(sub)} sessions, {sub['speech_s'].sum() / 3600:.2f} h speech, "
              f"overlap {100 * sub['overlap_s'].sum() / sub['speech_s'].sum():.1f} % of speech, "
              f"read back OK {int(sub['read_back_ok'].sum())}/{len(sub)}")
    for p in problems:
        print("  problem: " + p)


if __name__ == "__main__":
    main()
