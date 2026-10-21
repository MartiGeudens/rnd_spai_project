"""Inventory of all recordings -> outputs/dataset_analysis/audio_overview.csv

One row per file: session, official split, device, kind, file, exists, channels,
sample rate, duration, peak level (dBFS), RMS level (dBFS), clipping (% of samples
at >= 0.999 of full scale), and whether a TextGrid exists and how long it is.
Also checks that D1 and R1 (the two track inputs) are mono.

Expected per session: D1, H1, R1 (always), H2/H3 when present, one headset for
every speaker named in the D1 TextGrid, and the D2 video.

Peak, RMS and clipping need every sample (~85 GB in total), which is slow.
--header-only skips them; --devices limits which files are read.

Usage (from the repository root):
    python scripts/dataset_analysis/audio_overview.py
    python scripts/dataset_analysis/audio_overview.py --devices D1 R1
    python scripts/dataset_analysis/audio_overview.py --sessions 20260911-1 --header-only
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository root, so "src" can be imported
from src.analysis_utils import (DATASET_ROOT, DEVICE_KIND, OUT_DIR, list_sessions, make_out_dir,  # noqa: E402
                                read_official_split, read_textgrid, save_settings, session_dir,
                                session_files, setup_console, speaker_aliases)

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT, help="Dataset folder (read-only).")
    p.add_argument("--sessions", nargs="*", help="Only these sessions (default: all).")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--devices", nargs="*",
                   help="Only these: D1 H1 H2 H3 R1, A (all headsets), D2 (video). Default: all.")
    p.add_argument("--header-only", action="store_true", help="Read WAV headers only (fast).")
    p.add_argument("--clip-threshold", type=float, default=0.999,
                   help="|sample| >= this fraction of full scale counts as clipped. Default: %(default)s")
    return p.parse_args()


def wanted(device: str, kind: str, devices) -> bool:
    if not devices:
        return True
    devices = {d.upper() for d in devices}
    return ("A" in devices or device in devices) if kind == "headset" else device in devices


def level_stats(path, clip_threshold: float) -> dict:
    """Peak and RMS level (dBFS) and % of clipped samples, reading 30 s blocks."""
    peak, sumsq, n, n_clip = 0.0, 0.0, 0, 0
    sr = sf.info(str(path)).samplerate
    for block in sf.blocks(str(path), blocksize=30 * sr, dtype="float32", always_2d=True):
        a = np.abs(block)
        if a.size:
            peak = max(peak, float(a.max()))
        sumsq += float(np.square(block, dtype=np.float64).sum())
        n += block.size
        n_clip += int((a >= clip_threshold).sum())
    return {"peak_dbfs": 20 * np.log10(max(peak, 1e-12)),
            "rms_dbfs": 10 * np.log10(max(sumsq / n, 1e-24)) if n else np.nan,
            "clip_pct": 100 * n_clip / n if n else np.nan}


def summary_text(df: pd.DataFrame, header_only: bool) -> str:
    lines = [f"Sessions: {df['session'].nunique()}", "", "Files found / expected:"]
    group = df["device"].where(df["kind"] != "headset", "A/<speaker>")
    for dev, sub in df.groupby(group):
        lines.append(f"  {dev:12s} {int(sub['exists'].sum()):4d} / {len(sub)}")

    wav = df[df["exists"] & (df["kind"] != "video")]
    if "sample_rate" in wav:
        lines += ["", "Format (device, sample rate, channels, sample type): number of files"]
        key = wav["device"].where(wav["kind"] != "headset", "A/<speaker>")
        for k, n in sorted(Counter(zip(key, wav["sample_rate"], wav["channels"], wav["subtype"])).items()):
            lines.append(f"  {k[0]:12s} {int(k[1])} Hz, {int(k[2])} ch, {k[3]}: {n}")
        track = wav[wav["device"].isin(["D1", "R1"])]
        not_mono = track[track["channels"] != 1]
        lines += ["", "D1/R1 mono check: " + ("OK, all mono" if not_mono.empty else
                  "NOT MONO: " + ", ".join(not_mono["session"] + "/" + not_mono["device"]))]
        dur = wav.pivot_table(index="session", columns="device", values="duration_s", aggfunc="first")
        if {"D1", "R1"} <= set(dur.columns):
            diff = (dur["R1"] - dur["D1"]).dropna()
            lines += ["", f"R1 minus D1 length (s): min {diff.min():.2f}, median {diff.median():.2f}, "
                          f"max {diff.max():.2f}"]
            big = diff[diff.abs() > 5]
            if len(big):
                lines.append("  more than 5 s apart: " + ", ".join(f"{s} ({v:+.1f} s)" for s, v in big.items()))

    if "textgrid_minus_wav_s" in df:
        bad = df[df["textgrid_minus_wav_s"].abs() > 0.05]
        lines += ["", f"TextGrid length differs from WAV length by > 0.05 s: {len(bad)} file(s)"]
        lines += [f"  {r.session}/{r.device}: {r.textgrid_minus_wav_s:+.2f} s" for r in bad.head(20).itertuples()]

    if not header_only and "clip_pct" in wav:
        lines += ["", "Most clipping (% of samples at full scale):"]
        for r in wav.sort_values("clip_pct", ascending=False).head(10).itertuples():
            lines.append(f"  {r.session}/{r.device}: {r.clip_pct:.4f} %, peak {r.peak_dbfs:.2f} dBFS")
        for dev in ("D1", "R1"):
            sub = wav[wav["device"] == dev]
            if len(sub):
                lines.append(f"  {dev}: median RMS {sub['rms_dbfs'].median():.1f} dBFS, "
                             f"files with any clipping {int((sub['clip_pct'] > 0).sum())}/{len(sub)}")
    return "\n".join(lines)


def main():
    setup_console()
    args = parse_args()
    out_dir = make_out_dir(args.out_dir, args.data_root)
    split = read_official_split(args.data_root)
    sessions = list_sessions(args.data_root, args.sessions)

    rows = []
    for i, session in enumerate(sessions, 1):
        files = session_files(args.data_root, session)
        expected = dict(files)
        for dev in ("D1", "H1", "R1"):
            expected.setdefault(dev, {"kind": DEVICE_KIND[dev[0]], "wav": None, "textgrid": None})
        if files.get("D1", {}).get("textgrid"):                    # one headset per D1 speaker
            aliases = speaker_aliases(args.data_root, session)
            for name, _ in read_textgrid(files["D1"]["textgrid"])["tiers"]:
                spk = aliases.get(name.strip(), name.strip())
                expected.setdefault(spk, {"kind": "headset", "wav": None, "textgrid": None})

        for dev, f in expected.items():
            if not wanted(dev, f["kind"], args.devices):
                continue
            row = {"session": session, "official_split": split.get(session, ""), "device": dev,
                   "kind": f["kind"], "file": str(f["wav"].relative_to(args.data_root)) if f["wav"] else "",
                   "exists": f["wav"] is not None}
            if f["wav"] is not None:
                info = sf.info(str(f["wav"]))
                row.update({"channels": info.channels, "sample_rate": info.samplerate,
                            "duration_s": info.frames / info.samplerate, "subtype": info.subtype})
                if not args.header_only:
                    row.update(level_stats(f["wav"], args.clip_threshold))
            row["textgrid_exists"] = f["textgrid"] is not None
            if f["textgrid"] is not None:
                row["textgrid_length_s"] = read_textgrid(f["textgrid"])["xmax"]
                if "duration_s" in row:
                    row["textgrid_minus_wav_s"] = row["textgrid_length_s"] - row["duration_s"]
            rows.append(row)

        if wanted("D2", "video", args.devices):
            videos = [p for p in session_dir(args.data_root, session).iterdir()
                      if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
            for v in videos or [None]:
                rows.append({"session": session, "official_split": split.get(session, ""), "device": "D2",
                             "kind": "video", "file": str(v.relative_to(args.data_root)) if v else "",
                             "exists": v is not None, "size_mb": v.stat().st_size / 2**20 if v else np.nan})
        print(f"[{i}/{len(sessions)}] {session}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "audio_overview.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    text = summary_text(df, args.header_only)
    (out_dir / "audio_overview_summary.txt").write_text(text + "\n", encoding="utf-8")
    save_settings(out_dir, __file__, args)
    print("\n" + text + f"\n\nWrote {out_dir / 'audio_overview.csv'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
