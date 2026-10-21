"""Summarise the outputs of the dataset-analysis scripts in one report.

Reads only files under outputs/dataset_analysis/ (no audio, no dataset), written by:
  audio_overview.py     audio_overview.csv
  reference.py          reference/reference_summary.csv, reference/<dev>/<session>.rttm
  noise.py              noise/noise_summary.csv, noise/spectra/<dev>/<session>.csv
  r1_noise_dynamics.py  r1_noise_dynamics/{dynamics_summary,r1_vs_d1}.csv
Run it after those four scripts. All recordings are used.

Sections of summary_report.md:
  A. recordings: files found, level statistics per device, R1 vs D1 level and length
  B. reference annotation: speakers per split, overlap, segment lengths, speaker turns, and
     sessions with unusually long or uniformly chunked segments
  C. noise: levels, SNR, rumble and hiss, hum, transients, clipping, R1 vs D1, tonal lines
  D. R1 noise dynamics: tones, noise-floor and level variation, low-frequency bursts, R1 vs D1
  E. totals
  F. guard comparison of two noise.py runs (only with --noise-compare-dir)

Outputs (outputs/dataset_analysis/summary/):
  summary_report.md          the report (also printed)
  device_levels.csv          level statistics per device
  segment_stats.csv          segment and turn statistics per session (D1 reference)
  annotation_granularity.csv share of long (> 20 s) and 4-8 s segments per session
  noise_by_device.csv        10/50/90 % of the noise measures per device
  noise_r1_vs_d1.csv         SNR, speech and noise level of D1 and R1 per session
  tonal_lines.csv            prominence of narrow lines at 2/4/6/8/12 kHz per recording
  guard_comparison.csv       only with --noise-compare-dir

Usage (from the repository root, after running the other scripts):
    python scripts/dataset_analysis/analyse_outputs.py
    python scripts/dataset_analysis/analyse_outputs.py --noise-compare-dir outputs/dataset_analysis/noise_guard1
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository root, so "src" can be imported
from src.analysis_utils import (OUT_DIR, make_out_dir, read_rttm, recording_id, save_settings,  # noqa: E402
                                setup_console)

TRACKS = ("D1", "R1")
NOISE_COLS = ["noise_s_used", "noise_dbfs_p50", "noise_dbfs_p90", "speech_rms_dbfs", "noise_20_80Hz_db",
              "noise_80Hz_8kHz_db", "noise_8_20kHz_db", "snr_median_db", "snr_p10_db",
              "speech_pct_snr_below_10db", "transients_per_gap_minute"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--analysis-dir", type=Path, default=OUT_DIR, help="Where the other scripts wrote their outputs.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR / "summary")
    p.add_argument("--coarse-pct", type=float, default=20.0,
                   help="List a session when >= this %% of its speaker time is in segments > 20 s. Default: %(default)s")
    p.add_argument("--chunk-pct", type=float, default=50.0,
                   help="List a session when >= this %% of its segments are 4-8 s long. Default: %(default)s")
    p.add_argument("--noise-compare-dir", type=Path,
                   help="A second noise.py output folder (e.g. run with --guard 1.0) to compare with noise/.")
    return p.parse_args()


def read(path: Path, made_by: str) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"Missing {path}: run {made_by} first.")
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"session": str})


def table(df: pd.DataFrame, digits: int = 1) -> str:
    return "```\n" + df.round(digits).to_string() + "\n```"


def q(series, p):
    return float(series.quantile(p)) if len(series.dropna()) else np.nan


def session_key(name: str):
    head, _, tail = name.partition("-")
    return (int(head), int(tail))


# ----------------------------------------------------------------------------- A. recordings

def section_recordings(ov: pd.DataFrame, out: Path) -> list[str]:
    ov = ov.copy()
    ov["group"] = ov["device"].where(ov["kind"] != "headset", "headset")
    wav = ov[ov["kind"] != "video"]
    found = wav.groupby("group")["exists"].agg(found="sum", expected="size")
    ok = wav[wav["exists"] == True]  # noqa: E712  (the column holds True/False)
    levels = ok.groupby("group").agg(
        files=("rms_dbfs", "size"),
        rms_p10=("rms_dbfs", lambda s: q(s, .1)), rms_p50=("rms_dbfs", "median"),
        rms_p90=("rms_dbfs", lambda s: q(s, .9)), peak_p50=("peak_dbfs", "median"),
        files_clip_over_0_01pct=("clip_pct", lambda s: int((s > 0.01).sum())), clip_max_pct=("clip_pct", "max"))
    levels.to_csv(out / "device_levels.csv", float_format="%.3f")

    piv = ok[ok["device"].isin(TRACKS)].pivot(index="session", columns="device", values=["rms_dbfs", "duration_s"])
    level_diff = (piv["rms_dbfs"]["R1"] - piv["rms_dbfs"]["D1"]).dropna()
    len_diff = (piv["duration_s"]["R1"] - piv["duration_s"]["D1"]).dropna()
    lowest = ok[ok["device"].isin(TRACKS)].nsmallest(5, "rms_dbfs")[["session", "device", "rms_dbfs", "peak_dbfs"]]
    mism = ov[ov["textgrid_minus_wav_s"].abs() > 0.05] if "textgrid_minus_wav_s" in ov else ov.iloc[0:0]
    vids = ov[ov["kind"] == "video"]
    formats = ok.groupby("group")[["sample_rate", "channels"]].agg(lambda s: ", ".join(str(int(v)) for v in sorted(set(s))))
    L = ["## A. Recordings", "", "Files found / expected:", table(found, 0), "",
         "Sample rate (Hz) and channels per device:", table(formats, 0), "",
         "Levels per device (dBFS; clipping in % of samples):", table(levels, 2), "",
         f"- R1 minus D1 overall RMS level per session: median {level_diff.median():+.1f} dB "
         f"(min {level_diff.min():+.1f}, max {level_diff.max():+.1f})",
         f"- R1 minus D1 length: median {len_diff.median():+.1f} s (min {len_diff.min():+.1f}, "
         f"max {len_diff.max():+.1f}); sessions more than 5 s apart: {int((len_diff.abs() > 5).sum())}",
         f"- Video: {len(vids)} files, {vids['size_mb'].sum() / 1024:.1f} GB",
         "", "Quietest D1/R1 files:", table(lowest.set_index("session"), 1), "",
         f"TextGrid length differs from WAV length by > 0.05 s ({len(mism)} files):"]
    L += [f"- {r.session}/{r.device}: {r.textgrid_minus_wav_s:+.2f} s" for r in mism.itertuples()]
    return L


# ----------------------------------------------------------------------------- B. reference annotation

def load_references(a: Path, device: str, sessions) -> dict:
    refs = {}
    for s in sessions:
        path = a / "reference" / device / f"{s}.rttm"
        if path.is_file():
            refs[s] = read_rttm(path).get(recording_id(s, device), {})
    return refs


def segment_stats(refs: dict, refsum: pd.DataFrame, coarse_pct, chunk_pct) -> pd.DataFrame:
    length = refsum[refsum["device"] == "D1"].set_index("session")["length_s"]
    rows = []
    for s, spk in refs.items():
        segs = sorted((a_, e, name) for name, ivs in spk.items() for a_, e in ivs)
        lens = np.array([e - a_ for a_, e, _ in segs])
        if not lens.size:
            continue
        turns = 1 + sum(segs[i][2] != segs[i - 1][2] for i in range(1, len(segs)))
        rows.append({"session": s, "n_segments": len(segs), "seg_median_s": np.median(lens),
                     "seg_p10_s": np.percentile(lens, 10), "seg_p90_s": np.percentile(lens, 90),
                     "pct_segments_under_1s": 100 * (lens < 1).mean(),
                     "n_turns": turns, "turns_per_min": 60 * turns / length.get(s, np.nan),
                     "pct_time_in_segments_over_20s": 100 * lens[lens > 20].sum() / lens.sum(),
                     "longest_segment_s": lens.max(),
                     "pct_segments_4_to_8s": 100 * ((lens >= 4) & (lens <= 8)).mean()})
    g = pd.DataFrame(rows)
    g["long_segments"] = g["pct_time_in_segments_over_20s"] >= coarse_pct
    g["chunked"] = g["pct_segments_4_to_8s"] >= chunk_pct
    return g


def section_reference(refsum: pd.DataFrame, seg: pd.DataFrame, refs: dict, out: Path) -> list[str]:
    d1 = refsum[refsum["device"] == "D1"].copy()
    d1["speaker_list"] = d1["speakers"].fillna("").str.split(";")
    by_split = {sp: set(x for lst in sub["speaker_list"] for x in lst if x) for sp, sub in d1.groupby("official_split")}
    tr, dv = by_split.get("train", set()), by_split.get("dev", set())
    d1["overlap_pct"] = 100 * d1["overlap_s"] / d1["speech_s"]
    d1["speech_pct"] = 100 * d1["speech_s"] / d1["length_s"]
    m = d1.merge(seg, on="session", how="left")
    per_split = m.groupby("official_split").agg(
        sessions=("session", "size"), speakers_min=("n_speakers", "min"), speakers_max=("n_speakers", "max"),
        speakers_mean=("n_speakers", "mean"), speech_pct_mean=("speech_pct", "mean"),
        seg_median_mean_s=("seg_median_s", "mean"), turns_per_min_mean=("turns_per_min", "mean"))
    sums = d1.groupby("official_split")[["overlap_s", "speech_s"]].sum()
    per_split["overlap_pct_time_weighted"] = 100 * sums["overlap_s"] / sums["speech_s"]
    lens = np.array([e - a_ for spk in refs.values() for ivs in spk.values() for a_, e in ivs])
    lo, hi = d1.loc[d1["overlap_pct"].idxmin()], d1.loc[d1["overlap_pct"].idxmax()]
    listed = seg[seg["long_segments"] | seg["chunked"]]
    seg.to_csv(out / "segment_stats.csv", index=False, float_format="%.3f")
    seg[["session", "pct_time_in_segments_over_20s", "longest_segment_s", "pct_segments_4_to_8s",
         "pct_segments_under_1s", "long_segments", "chunked"]].to_csv(out / "annotation_granularity.csv",
                                                                      index=False, float_format="%.2f")
    L = ["## B. Reference annotation (D1 references unless stated)", "",
         f"- Speakers: {len(tr | dv)} in total, {len(tr)} in train, {len(dv)} in dev; in both: "
         f"{', '.join(sorted(tr & dv)) or 'none'}",
         f"- Speakers per session: {d1['n_speakers'].value_counts().sort_index().to_dict()}",
         f"- Overlap (time-weighted): {100 * d1['overlap_s'].sum() / d1['speech_s'].sum():.1f} % of speech; "
         f"lowest {lo['overlap_pct']:.1f} % ({lo['session']}), highest {hi['overlap_pct']:.1f} % ({hi['session']})",
         f"- Segments (one speaker's continuous speech): {lens.size}; median {np.median(lens):.2f} s, "
         f"10 % shorter than {np.percentile(lens, 10):.2f} s, 10 % longer than {np.percentile(lens, 90):.2f} s, "
         f"{100 * (lens < 1).mean():.1f} % shorter than 1 s",
         "", "Per split:", table(per_split.T, 1), "",
         "Sessions with unusually long segments (long_segments) or mostly 4-8 s segments (chunked):",
         table(listed.set_index("session")[["pct_time_in_segments_over_20s", "longest_segment_s",
                                            "pct_segments_4_to_8s", "long_segments", "chunked"]], 1)
         if len(listed) else "none"]
    r1 = refsum[refsum["device"] == "R1"]
    L += ["", f"- R1 references: speech {r1['speech_s'].sum() / 3600:.2f} h, overlap "
              f"{100 * r1['overlap_s'].sum() / r1['speech_s'].sum():.1f} % of speech "
              f"(D1: {d1['speech_s'].sum() / 3600:.2f} h)"]
    return L


# ----------------------------------------------------------------------------- C. noise

def tonal_lines(a: Path, freqs=(2000, 4000, 6000, 8000, 12000)) -> pd.DataFrame:
    """Prominence (dB) of narrow lines in each noise spectrum: peak within +-12 Hz vs median 60-250 Hz away."""
    rows = []
    for dev in TRACKS:
        for path in sorted((a / "noise" / "spectra" / dev).glob("*.csv")):
            s = pd.read_csv(path)
            f, n = s["freq_hz"].to_numpy(), s["noise_db"].to_numpy()
            row = {"session": path.stem, "device": dev}
            for f0 in freqs:
                d = np.abs(f - f0)
                row[f"line_{f0 // 1000}kHz_db"] = float(n[d <= 12].max() - np.median(n[(d >= 60) & (d <= 250)]))
            rows.append(row)
    return pd.DataFrame(rows)


def section_noise(noise: pd.DataFrame, a: Path, out: Path) -> list[str]:
    stats = pd.concat({f"p{int(p * 100)}": noise.groupby("device")[NOISE_COLS].quantile(p) for p in (.1, .5, .9)})
    stats.index.names = ["statistic", "device"]
    stats.to_csv(out / "noise_by_device.csv", float_format="%.3f")
    rel = noise.assign(rumble_rel=noise["noise_20_80Hz_db"] - noise["noise_80Hz_8kHz_db"],
                       hiss_rel=noise["noise_8_20kHz_db"] - noise["noise_80Hz_8kHz_db"])

    cols = ["snr_median_db", "speech_rms_dbfs", "noise_dbfs_p50"]
    w = noise[noise["device"].isin(TRACKS)].pivot(index="session", columns="device", values=cols).dropna()
    pair = pd.DataFrame({f"{c}_{d}": w[c][d] for c in cols for d in TRACKS})
    for c in cols:
        pair[f"{c}_R1_minus_D1"] = pair[f"{c}_R1"] - pair[f"{c}_D1"]
    pair.to_csv(out / "noise_r1_vs_d1.csv", float_format="%.3f")
    d = pair["snr_median_db_R1_minus_D1"]

    tones = tonal_lines(a)
    tones.to_csv(out / "tonal_lines.csv", index=False, float_format="%.2f")
    tone_cols = [c for c in tones.columns if c.startswith("line_")]
    tone_count = tones.groupby("device")[tone_cols].agg(lambda s: int((s > 6).sum())) if len(tones) else None

    hum = noise[noise["hum"].fillna("") != ""][["session", "device", "hum", "hum50_db", "hum60_db"]]
    clip = noise.groupby("device")["clip_pct"].agg(lambda s: int((s > 0).sum()))
    lowest = noise.nsmallest(10, "snr_median_db")[["session", "device", "snr_median_db"]]
    return ["## C. Noise (all recordings)", "",
            "10th / 50th / 90th percentile over recordings:", table(stats.T, 1), "",
            f"- Rumble 20-80 Hz relative to the 80 Hz-8 kHz noise (median dB): "
            f"{rel.groupby('device')['rumble_rel'].median().round(1).to_dict()}",
            f"- Hiss 8-20 kHz relative to the 80 Hz-8 kHz noise (median dB): "
            f"{rel.groupby('device')['hiss_rel'].median().round(1).to_dict()}",
            f"- R1 vs D1 on {len(pair)} sessions: SNR difference median {d.median():+.1f} dB "
            f"(p10 {q(d, .1):+.1f}, p90 {q(d, .9):+.1f}); R1 better by > 3 dB in {int((d > 3).sum())}, "
            f"worse by > 3 dB in {int((d < -3).sum())}; speech level {pair['speech_rms_dbfs_R1_minus_D1'].median():+.1f} dB, "
            f"noise level {pair['noise_dbfs_p50_R1_minus_D1'].median():+.1f} dB",
            f"- SNR median by split: {noise.groupby(['device', 'official_split'])['snr_median_db'].median().round(1).to_dict()}",
            f"- Recordings with clipping of at least 0.001 % of samples (the resolution of noise_summary.csv): "
            f"{clip.to_dict()}",
            "", f"Hum detected ({len(hum)}):", table(hum.set_index("session"), 1) if len(hum) else "none", "",
            "Ten lowest median SNRs:", table(lowest.set_index("session"), 1), "",
            "Narrow tonal lines in the gap noise, number of recordings with a line > 6 dB:",
            table(tone_count, 0) if tone_count is not None else "no spectra found"]


# ----------------------------------------------------------------------------- D. R1 noise dynamics

def compare_line(pair: pd.DataFrame, measure: str, label: str, unit: str) -> str:
    """One sentence comparing R1 with D1 for a measure (medians over sessions)."""
    d = pair[f"{measure}_R1_minus_D1"].dropna()
    med = d.median()
    word = "about the same in R1 as in D1" if abs(med) < 1 else ("larger in R1" if med > 0 else "smaller in R1")
    return (f"- {label} is {word}: median D1 {pair[f'{measure}_D1'].median():.1f} {unit}, "
            f"R1 {pair[f'{measure}_R1'].median():.1f} {unit} (R1 - D1 median {med:+.1f} {unit}; "
            f"R1 larger by more than 3 {unit} in {int((d > 3).sum())} of {len(d)} sessions)")


def section_dynamics(a: Path) -> list[str]:
    base = a / "r1_noise_dynamics"
    summary = read(base / "dynamics_summary.csv", "r1_noise_dynamics.py")
    pair = read(base / "r1_vs_d1.csv", "r1_noise_dynamics.py")
    n = summary["session"].nunique()

    tone_rows = []
    for dev in TRACKS:
        sub = summary[summary["device"] == dev]
        for t in ("4k", "6k", "8k"):
            col = f"tone_{t}_present_pct"
            if col not in sub:
                continue
            steady = sub[sub[col] >= 10]
            tone_rows.append({"device": dev, "tone": t, "recordings with a steady tone": len(steady),
                              "median % of frames present": steady[col].median(),
                              "median frequency (Hz)": steady[f"tone_{t}_freq_median_hz"].median(),
                              "median frequency spread (Hz)": steady[f"tone_{t}_freq_spread_hz"].median(),
                              "median prominence (dB)": steady[f"tone_{t}_prominence_db"].median()})
    tones = pd.DataFrame(tone_rows).set_index(["device", "tone"]) if tone_rows else None

    measures = ["floor_spread_db", "floor_change_per_10s_db", "within_speaker_level_spread_db",
                "within_speaker_level_change_db", "lf_bursts_per_min_speech", "lf_bursts_per_min_nonspeech"]
    med = pd.DataFrame({m: {"D1": pair[f"{m}_D1"].median(), "R1": pair[f"{m}_R1"].median(),
                            "R1 - D1": pair[f"{m}_R1_minus_D1"].median()}
                        for m in measures if f"{m}_R1_minus_D1" in pair}).T

    d1b = pair["lf_bursts_per_min_speech_D1"] + pair["lf_bursts_per_min_nonspeech_D1"]
    r1b = pair["lf_bursts_per_min_speech_R1"] + pair["lf_bursts_per_min_nonspeech_R1"]
    ratio = r1b.median() / d1b.median() if d1b.median() > 0 else np.nan

    L = [f"## D. R1 noise dynamics ({n} sessions, D1 as the non-moving comparison)", "",
         "Narrow tones near 4, 6 and 8 kHz, tracked in 5 s frames over each whole recording "
         "('steady' = within +-3 Hz of the recording's median tone frequency in >= 10 % of frames):",
         table(tones, 2) if tones is not None else "no tone columns found", ""]
    if tones is not None and ("R1", "4k") in tones.index:
        r1t = tones.loc["R1"]
        d1t = tones.loc["D1"] if "D1" in tones.index.get_level_values(0) else None
        L.append(f"- R1: steady tones in {int(r1t['recordings with a steady tone'].max())} of {n} recordings, "
                 f"at {', '.join(f'{v:.2f}' for v in r1t['median frequency (Hz)'])} Hz, present in about "
                 f"{r1t['median % of frames present'].median():.0f} % of the frames, about "
                 f"{r1t['median prominence (dB)'].median():.1f} dB above their surroundings; the frequency varies by "
                 f"{r1t['median frequency spread (Hz)'].min():.2f}-{r1t['median frequency spread (Hz)'].max():.2f} Hz "
                 f"within a recording.")
        if d1t is not None:
            L.append(f"- D1: steady tones at the same frequencies in "
                     f"{int(d1t['recordings with a steady tone'].min())}-{int(d1t['recordings with a steady tone'].max())} "
                     f"of {n} recordings, weaker (median prominence about "
                     f"{d1t['median prominence (dB)'].median():.1f} dB).")
    L += ["", "Variation over time and low-frequency bursts (medians over sessions):", table(med, 2), "",
          compare_line(pair, "floor_spread_db", "The noise-floor spread (p90 - p10 of the 5 s noise floor)", "dB"),
          compare_line(pair, "floor_change_per_10s_db", "The noise-floor change over 10 s", "dB"),
          compare_line(pair, "within_speaker_level_spread_db", "A speaker's level spread across solo segments", "dB"),
          compare_line(pair, "within_speaker_level_change_db", "The level change between a speaker's consecutive solo segments", "dB"),
          f"- 20-80 Hz bursts per minute (speech + non-speech): D1 median {d1b.median():.2f}, R1 median {r1b.median():.2f} "
          f"(about {ratio:.1f} times as many in R1); more in R1 in {int((r1b > d1b).sum())} of {len(r1b)} sessions; "
          f"R1 bursts per minute inside speech {pair['lf_bursts_per_min_speech_R1'].median():.2f}, outside speech "
          f"{pair['lf_bursts_per_min_nonspeech_R1'].median():.2f}"]
    return L


# ----------------------------------------------------------------------------- F. guard comparison

def section_guard(noise_a: pd.DataFrame, compare_dir: Path, a: Path, out: Path) -> list[str]:
    noise_b = read(compare_dir / "noise_summary.csv", "noise.py with --out-dir " + str(compare_dir))
    rows = []
    for r in noise_b.itertuples():
        x = noise_a[(noise_a["session"] == r.session) & (noise_a["device"] == r.device)]
        if x.empty:
            continue
        row = {"session": r.session, "device": r.device,
               "noise_s_used_a": x["noise_s_used"].iloc[0], "noise_s_used_b": r.noise_s_used,
               "noise_p50_a": x["noise_dbfs_p50"].iloc[0], "noise_p50_b": r.noise_dbfs_p50,
               "noise_rms_a": x["noise_rms_dbfs"].iloc[0], "noise_rms_b": r.noise_rms_dbfs}
        sa = a / "noise" / "spectra" / r.device / f"{r.session}.csv"
        sb = compare_dir / "spectra" / r.device / f"{r.session}.csv"
        if sa.is_file() and sb.is_file():
            A, B = pd.read_csv(sa), pd.read_csv(sb)
            for lo, hi in ((100, 500), (500, 2000), (2000, 8000)):
                msk = (A["freq_hz"] >= lo) & (A["freq_hz"] < hi)
                row[f"speech_minus_noise_{lo}_{hi}Hz_a"] = (A["speech_db"] - A["noise_db"])[msk].mean()
                row[f"speech_minus_noise_{lo}_{hi}Hz_b"] = (B["speech_db"] - B["noise_db"])[msk].mean()
        rows.append(row)
    g = pd.DataFrame(rows)
    g.to_csv(out / "guard_comparison.csv", index=False, float_format="%.2f")
    return ["## F. Guard comparison (a = noise/, b = " + compare_dir.name + "/)", "",
            table(g.set_index(["session", "device"]).T, 1) if len(g) else "no common recordings"]


# ----------------------------------------------------------------------------- main

def main():
    setup_console()
    args = parse_args()
    a = args.analysis_dir
    out = make_out_dir(args.out_dir)

    ov = read(a / "audio_overview.csv", "audio_overview.py")
    refsum = read(a / "reference" / "reference_summary.csv", "reference.py")
    noise = read(a / "noise" / "noise_summary.csv", "noise.py")
    sessions = sorted(refsum["session"].unique(), key=session_key)
    refs_d1 = load_references(a, "D1", sessions)
    seg = segment_stats(refs_d1, refsum, args.coarse_pct, args.chunk_pct)

    report = ["# Summary of the dataset-analysis outputs", "",
              f"Generated by `scripts/dataset_analysis/analyse_outputs.py` on {date.today().isoformat()} "
              f"from `{a.name}/`. All recordings are included.", ""]
    report += section_recordings(ov, out) + [""]
    report += section_reference(refsum, seg, refs_d1, out) + [""]
    report += section_noise(noise, a, out) + [""]
    report += section_dynamics(a) + [""]

    d1, r1 = refsum[refsum["device"] == "D1"], refsum[refsum["device"] == "R1"]
    report += ["## E. Totals", "",
               f"- Sessions: {len(d1)} ({d1['official_split'].value_counts().to_dict()})",
               f"- D1: {d1['length_s'].sum() / 3600:.1f} h audio, {d1['speech_s'].sum() / 3600:.1f} h speech",
               f"- R1: {r1['length_s'].sum() / 3600:.1f} h audio, {r1['speech_s'].sum() / 3600:.1f} h speech", ""]
    if args.noise_compare_dir:
        report += section_guard(noise, args.noise_compare_dir, a, out) + [""]

    (out / "summary_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    save_settings(out, __file__, args)
    print("\n".join(report))
    print(f"\nWrote summary_report.md and tables to {out}")


if __name__ == "__main__":
    main()
