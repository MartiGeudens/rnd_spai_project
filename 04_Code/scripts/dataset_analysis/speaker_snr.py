"""R1 minus D1 SNR per speaker, from the per-region SNR tables written by noise.py.

noise.py writes one SNR value per VAD region for each device (region power against
the median power of the gaps within +-15 s). This script:
  * labels every region with the speaker who has the most annotated speech in it
    (speaker tiers of that device's own TextGrid);
  * keeps the regions where that speaker has at least 95 % of the speech
    (--solo-share) and that last at least 0.5 s (--min-dur);
  * reports per speaker and device: number of regions, seconds, median SNR and
    median level;
  * takes R1 minus D1 per speaker as the difference of the two medians, so the D1
    and R1 regions do not have to be matched in time.

Outputs (in --noise-dir):
  speaker_snr.csv             one row per session and speaker
  speaker_snr_settings.json   the settings of the run

Usage (from the Code folder), after noise.py has written the SNR tables:
    python scripts/dataset_analysis/noise.py --sessions 20260923-1 --devices D1 R1 --no-plots \
        --out-dir outputs/dataset_analysis/noise_20260923-1
    python scripts/dataset_analysis/speaker_snr.py --sessions 20260923-1 \
        --noise-dir outputs/dataset_analysis/noise_20260923-1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the Code folder, so "src" can be imported
from src.analysis_utils import (DATASET_ROOT, make_out_dir, read_textgrid, save_settings,  # noqa: E402
                                session_files, setup_console, speaker_aliases, speaker_intervals)

DEVICES = ("D1", "R1")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT, help="Dataset folder (read-only).")
    p.add_argument("--sessions", nargs="+", required=True)
    p.add_argument("--noise-dir", type=Path, required=True, help="The --out-dir used for noise.py.")
    p.add_argument("--solo-share", type=float, default=0.95,
                   help="Share of a region's speech that one speaker must have. Default: 0.95")
    p.add_argument("--min-dur", type=float, default=0.5, help="Shortest region used, in s. Default: 0.5")
    return p.parse_args()


def label_regions(regions: pd.DataFrame, spk: dict) -> tuple[list, np.ndarray]:
    """Main speaker of every region and that speaker's share of the region's speech."""
    names = list(spk)
    active = np.zeros((len(regions), len(names)))
    for j, name in enumerate(names):
        iv = np.asarray(spk[name], dtype=float)
        for i, (s, e) in enumerate(zip(regions["start"], regions["end"])):
            active[i, j] = np.clip(np.minimum(e, iv[:, 1]) - np.maximum(s, iv[:, 0]), 0, None).sum()
    share = active.max(axis=1) / np.maximum(active.sum(axis=1), 1e-9)
    return [names[k] for k in active.argmax(axis=1)], share


def main():
    setup_console()
    args = parse_args()
    out_dir = make_out_dir(args.noise_dir, args.data_root)

    parts = []
    for session in args.sessions:
        files = session_files(args.data_root, session)
        aliases = speaker_aliases(args.data_root, session)
        for dev in DEVICES:
            table = args.noise_dir / "snr" / dev / f"{session}.csv"
            if not table.is_file() or files.get(dev, {}).get("textgrid") is None:
                raise SystemExit(f"{session} {dev}: SNR table or TextGrid missing ({table}). Run noise.py first.")
            regions = pd.read_csv(table)
            spk = speaker_intervals(read_textgrid(files[dev]["textgrid"]), aliases)
            names, share = label_regions(regions, spk)
            parts.append(regions.assign(session=session, device=dev, speaker=names, share=share))

    regions = pd.concat(parts, ignore_index=True)
    solo = regions[(regions["share"] >= args.solo_share) & (regions["dur"] >= args.min_dur)]
    stats = (solo.groupby(["session", "speaker", "device"])
             .agg(regions=("snr_db", "size"), seconds=("dur", "sum"),
                  snr_median_db=("snr_db", "median"), level_median_dbfs=("level_dbfs", "median"))
             .unstack("device"))
    stats.columns = [f"{name}_{dev}" for name, dev in stats.columns]
    stats["snr_R1_minus_D1_db"] = stats["snr_median_db_R1"] - stats["snr_median_db_D1"]
    stats["level_R1_minus_D1_db"] = stats["level_median_dbfs_R1"] - stats["level_median_dbfs_D1"]
    stats = stats.reset_index()
    stats.to_csv(out_dir / "speaker_snr.csv", index=False, float_format="%.2f")
    save_settings(out_dir, __file__, args)

    pd.set_option("display.width", 200)
    summary = out_dir / "noise_summary.csv"
    if summary.is_file():
        snr = pd.read_csv(summary).pivot(index="session", columns="device", values="snr_median_db")
        if set(DEVICES) <= set(snr.columns):
            snr["R1_minus_D1"] = snr["R1"] - snr["D1"]
            print("Median SNR over all VAD regions (dB), from noise.py:")
            print(snr.round(2).to_string(), "\n")
    show = ["session", "speaker", "regions_D1", "regions_R1", "seconds_D1", "seconds_R1",
            "snr_median_db_D1", "snr_median_db_R1", "snr_R1_minus_D1_db", "level_R1_minus_D1_db"]
    print(f"Per speaker, regions with one speaker at >= {args.solo_share:.0%} of the speech "
          f"and >= {args.min_dur} s:")
    print(stats[show].round(2).to_string(index=False))
    print(f"\n-> {out_dir / 'speaker_snr.csv'}")


if __name__ == "__main__":
    main()
