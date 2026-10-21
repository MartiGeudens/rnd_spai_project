"""Noise analysis per recording, from the oracle-VAD gaps.

The audio is analysed exactly as recorded (48 kHz): no filtering, no resampling,
no DC removal. Frequency information comes from spectra (FFT), which measure the
signal without changing it.

For D1 and R1 (or --devices) in every session:
  * gaps        = VAD gaps (from the device's own TextGrid) minus 0.25 s at each side,
                  keeping gaps of at least 0.5 s
  * noise level = RMS in dBFS over all gap samples, plus the spread of per-gap levels
  * noise spectrum (averaged over the gaps) and speech spectrum (over the VAD regions);
    band levels read from the noise spectrum: 20-80 Hz (rumble, footsteps),
    80 Hz-8 kHz (speech band), 8-20 kHz (hiss)
  * SNR per VAD region = region power vs the median power of gaps within +-15 s
  * hum: how far the spectrum sticks out above its surroundings at 50/60 Hz and the
    first 6 harmonics; reported as hum when at least 2 of them stick out by >= 6 dB
  * transients in gaps: 10 ms frames 15 dB above the gap median (doors, bumps, footsteps)
  * clipping: % of samples at >= 0.999 of full scale, overall and inside speech
  * plots: a 30 s spectrogram excerpt with the VAD, and noise vs speech spectra

Outputs (outputs/dataset_analysis/noise/):
  noise_summary.csv              one row per recording
  snr/<dev>/<session>.csv        SNR per VAD region
  events/<dev>/<session>.csv     transients in the gaps, with times to listen to
  spectra/<dev>/<session>.csv    noise and speech spectra (dB per frequency)
  plots/<dev>/<session>_spectrogram.png, <session>_spectra.png

Each recording (~150 MB) is read fully into memory; expect a few seconds to
~15 s per recording, i.e. roughly 10-20 min for D1 + R1 of all 63 sessions.

Usage (from the repository root):
    python scripts/dataset_analysis/noise.py
    python scripts/dataset_analysis/noise.py --sessions 20260911-1 --devices D1 R1 H1
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import spectrogram, welch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository root, so "src" can be imported
from src.analysis_utils import (DATASET_ROOT, DEVICE_RE, OUT_DIR, TRACK_DEVICES, gaps, list_sessions,  # noqa: E402
                                make_out_dir, read_official_split, read_textgrid, save_settings,
                                session_files, setup_console, speaker_aliases, speaker_intervals, total,
                                union)

EPS = 1e-20


def db(power):
    return 10 * np.log10(np.maximum(power, EPS))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT, help="Dataset folder (read-only).")
    p.add_argument("--sessions", nargs="*", help="Only these sessions (default: all).")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR / "noise")
    p.add_argument("--devices", nargs="*", default=list(TRACK_DEVICES),
                   help="Devices with their own full TextGrid: D1, R1, H1, H2, H3. Default: D1 R1")
    p.add_argument("--guard", type=float, default=0.25, help="Seconds removed at each side of a gap. Default: 0.25")
    p.add_argument("--min-gap", type=float, default=0.5, help="Shortest gap used, in s. Default: 0.5")
    p.add_argument("--snr-window", type=float, default=30.0,
                   help="Gaps within +-half this window (s) give a region's noise level. Default: 30")
    p.add_argument("--transient-db", type=float, default=15.0, help="Transient threshold above the gap median (dB).")
    p.add_argument("--hum-db", type=float, default=6.0, help="A line this many dB above its surroundings = hum.")
    p.add_argument("--clip-threshold", type=float, default=0.999)
    p.add_argument("--excerpt-start", type=float, default=300.0, help="Start (s) of the 30 s spectrogram excerpt.")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


# ----------------------------------------------------------------------------- measurements

def power(x, sr, s, e) -> float:
    """Mean square of the samples in [s, e)."""
    seg = x[int(s * sr): int(e * sr)]
    return float(np.dot(seg, seg.astype(np.float64)) / len(seg)) if len(seg) else np.nan


def average_spectrum(x, sr, regions, nperseg):
    """Welch power spectrum averaged over the given regions (each region framed on its own)."""
    acc, n_frames, f = None, 0, None
    for s, e in regions:
        seg = x[int(s * sr): int(e * sr)]
        if len(seg) < nperseg:
            continue
        f, p = welch(seg, fs=sr, nperseg=nperseg, noverlap=nperseg // 2, detrend=False)
        k = 1 + (len(seg) - nperseg) // (nperseg // 2)
        acc = p * k if acc is None else acc + p * k
        n_frames += k
    return (f, acc / n_frames) if acc is not None else (None, None)


def band_db(f, psd, lo, hi) -> float:
    sel = (f >= lo) & (f < hi)
    return float(db(psd[sel].sum() * (f[1] - f[0]))) if sel.any() else np.nan


def hum_prominence(f, psd, f0, n_harmonics=6):
    """dB by which the spectrum at k*f0 sticks out above the median 4-15 Hz to either side."""
    pdb = db(psd)
    out = []
    for k in range(1, n_harmonics + 1):
        dist = np.abs(f - k * f0)
        peak, side = dist <= 1.5, (dist >= 4) & (dist <= 15)
        out.append(float(pdb[peak].max() - np.median(pdb[side])) if peak.any() and side.any() else np.nan)
    return out


def transients(x, sr, regions, threshold_db, frame_s=0.01):
    """10 ms frames inside the gaps that are threshold_db above the median gap frame."""
    n = int(frame_s * sr)
    times, powers = [], []
    for s, e in regions:
        seg = x[int(s * sr): int(e * sr)]
        m = len(seg) // n
        if m:
            fr = seg[: m * n].reshape(m, n).astype(np.float64)
            powers.append((fr ** 2).mean(axis=1))
            times.append(s + (np.arange(m) + 0.5) * frame_s)
    if not powers:
        return []
    times, powers = np.concatenate(times), np.concatenate(powers)
    above = db(powers) - db(np.median(powers))
    hot = np.flatnonzero(above >= threshold_db)
    events = []
    for i in hot:                                   # join hot frames less than 50 ms apart
        t = times[i]
        if events and t - events[-1]["end"] <= 0.05 + frame_s / 2:
            events[-1]["end"] = t + frame_s / 2
            events[-1]["peak_db_above_median"] = max(events[-1]["peak_db_above_median"], float(above[i]))
        else:
            events.append({"start": t - frame_s / 2, "end": t + frame_s / 2, "peak_db_above_median": float(above[i])})
    return events


def analyse(session, dev, f, aliases, args, out_dir) -> dict:
    x, sr = sf.read(str(f["wav"]), dtype="float32", always_2d=True)
    channels, x = x.shape[1], np.ascontiguousarray(x[:, 0])
    length = len(x) / sr
    spk = speaker_intervals(read_textgrid(f["textgrid"]), aliases, end=length)
    vad = union(spk)
    noise = [(s + args.guard, e - args.guard) for s, e in gaps(vad, 0.0, length)
             if (e - s) - 2 * args.guard >= args.min_gap]
    row = {"length_s": length, "channels": channels, "speech_s": total(vad), "noise_s_used": total(noise),
           "n_gaps_used": len(noise)}

    # noise level
    gap_power = np.array([power(x, sr, s, e) for s, e in noise])
    gap_len = np.array([e - s for s, e in noise])
    if gap_power.size:
        row["noise_rms_dbfs"] = float(db((gap_power * gap_len).sum() / gap_len.sum()))
        row["noise_dbfs_p10"], row["noise_dbfs_p50"], row["noise_dbfs_p90"] = np.percentile(db(gap_power), [10, 50, 90])
    speech_power = np.array([power(x, sr, s, e) for s, e in vad])
    speech_len = np.array([e - s for s, e in vad])
    row["speech_rms_dbfs"] = float(db((speech_power * speech_len).sum() / speech_len.sum())) if vad else np.nan

    # spectra and band levels (read from the noise spectrum, the signal is not filtered)
    f_n, noise_psd = average_spectrum(x, sr, noise, 4096)
    _, speech_psd = average_spectrum(x, sr, vad, 4096)
    if noise_psd is not None:
        row["noise_20_80Hz_db"] = band_db(f_n, noise_psd, 20, 80)
        row["noise_80Hz_8kHz_db"] = band_db(f_n, noise_psd, 80, 8000)
        row["noise_8_20kHz_db"] = band_db(f_n, noise_psd, 8000, 20000)
        spec = pd.DataFrame({"freq_hz": f_n, "noise_db": db(noise_psd)})
        if speech_psd is not None:
            spec["speech_db"] = db(speech_psd)
        spec.to_csv(make_out_dir(out_dir / "spectra" / dev, args.data_root) / f"{session}.csv",
                    index=False, float_format="%.2f")

    # hum: fine spectrum (~0.7 Hz bins) over the whole recording, in 60 s pieces
    blocks = [(t, min(t + 60.0, length)) for t in np.arange(0.0, length, 60.0)]
    f_h, hum_psd = average_spectrum(x, sr, blocks, 65536)
    hum_found = []
    for f0 in (50, 60):
        prom = hum_prominence(f_h, hum_psd, f0) if hum_psd is not None else [np.nan]
        row[f"hum{f0}_db"] = prom[0]
        row[f"hum{f0}_lines"] = int(np.sum(np.nan_to_num(prom, nan=-np.inf) >= args.hum_db))
        if row[f"hum{f0}_lines"] >= 2:
            hum_found.append(f"{f0} Hz")
    row["hum"] = ",".join(hum_found)

    # SNR per VAD region against nearby gaps
    centres = np.array([(s + e) / 2 for s, e in noise])
    global_noise = float(np.median(gap_power)) if gap_power.size else np.nan
    snr_rows = []
    for (s, e), p in zip(vad, speech_power):
        near = np.abs(centres - (s + e) / 2) <= args.snr_window / 2 if centres.size else np.zeros(0, bool)
        pn = float(np.median(gap_power[near])) if near.any() else global_noise
        snr = float(db(max(p - pn, 1e-3 * pn) / pn)) if np.isfinite(pn) and pn > 0 else np.nan
        snr_rows.append({"start": s, "end": e, "dur": e - s, "level_dbfs": float(db(p)),
                         "noise_dbfs": float(db(pn)) if np.isfinite(pn) else np.nan, "snr_db": snr,
                         "noise_from": "nearby gaps" if near.any() else "whole file"})
    snr_df = pd.DataFrame(snr_rows)
    snr_df.to_csv(make_out_dir(out_dir / "snr" / dev, args.data_root) / f"{session}.csv", index=False, float_format="%.3f")
    if not snr_df.empty and snr_df["snr_db"].notna().any():
        row["snr_median_db"] = float(snr_df["snr_db"].median())
        row["snr_p10_db"] = float(snr_df["snr_db"].quantile(0.1))
        row["speech_pct_snr_below_10db"] = float(100 * snr_df.loc[snr_df["snr_db"] < 10, "dur"].sum() / snr_df["dur"].sum())

    # transients and clipping
    events = transients(x, sr, noise, args.transient_db)
    pd.DataFrame(events, columns=["start", "end", "peak_db_above_median"]).to_csv(
        make_out_dir(out_dir / "events" / dev, args.data_root) / f"{session}.csv", index=False, float_format="%.3f")
    row["transients"] = len(events)
    row["transients_per_gap_minute"] = len(events) / (row["noise_s_used"] / 60) if row["noise_s_used"] else np.nan
    clipped = np.abs(x) >= args.clip_threshold
    row["clip_pct"] = 100 * clipped.mean()
    in_speech = sum(int(clipped[int(s * sr): int(e * sr)].sum()) for s, e in vad)
    row["clip_pct_in_speech"] = 100 * in_speech / max(1, int(row["speech_s"] * sr))

    if not args.no_plots:
        plot_dir = make_out_dir(out_dir / "plots" / dev, args.data_root)
        plot_excerpt(plot_dir / f"{session}_spectrogram.png", x, sr, vad, args.excerpt_start, f"{session} {dev}")
        if noise_psd is not None:
            plot_spectra(plot_dir / f"{session}_spectra.png", f_n, noise_psd, speech_psd, f"{session} {dev}")
    return row


# ----------------------------------------------------------------------------- plots

def plot_excerpt(path, x, sr, vad, start, title):
    length = len(x) / sr
    t0 = min(max(0.0, start), max(0.0, length - 30.0))
    t1 = min(length, t0 + 30.0)
    f, t, sxx = spectrogram(x[int(t0 * sr): int(t1 * sr)], fs=sr, nperseg=1024, noverlap=768)
    fig, (ax, lane) = plt.subplots(2, 1, figsize=(12, 5), sharex=True, gridspec_kw={"height_ratios": [5, 0.5]})
    s_db = db(sxx)
    top = np.percentile(s_db, 99.5)
    ax.pcolormesh(t + t0, f, s_db, vmin=top - 70, vmax=top, shading="auto", cmap="magma")
    ax.set_ylim(0, 8000)
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"{title}: {t0:.0f}-{t1:.0f} s (display limited to 8 kHz, 70 dB range)")
    lane.broken_barh([(s, e - s) for s, e in vad if e > t0 and s < t1], (0, 1), color="tab:blue")
    lane.set_yticks([0.5], ["VAD"])
    lane.set_xlim(t0, t1)
    lane.set_xlabel("Time (s)")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_spectra(path, f, noise_psd, speech_psd, title):
    sel = f >= 20
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogx(f[sel], db(noise_psd[sel]), label="noise (VAD gaps)", color="grey")
    if speech_psd is not None:
        ax.semilogx(f[sel], db(speech_psd[sel]), label="speech (VAD regions)", color="tab:blue")
    for k in range(1, 7):
        ax.axvline(50 * k, color="black", linewidth=0.4, linestyle=":")
    ax.set_xlabel("Frequency (Hz, log scale); dotted lines = 50 Hz and its harmonics")
    ax.set_ylabel("Power spectral density (dB re full scale / Hz)")
    ax.set_title(f"{title}: average spectra")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    setup_console()
    args = parse_args()
    devices = [d.upper() for d in args.devices]
    if any(not DEVICE_RE.match(d) for d in devices):
        raise SystemExit("Use session-level devices only (D1, R1, H1, ...). A headset TextGrid marks only its "
                         "wearer, so its gaps still contain other people's speech.")
    out_dir = make_out_dir(args.out_dir, args.data_root)
    split = read_official_split(args.data_root)
    sessions = list_sessions(args.data_root, args.sessions)

    rows, start = [], time.time()
    for session in sessions:
        files = session_files(args.data_root, session)
        aliases = speaker_aliases(args.data_root, session)
        for dev in devices:
            f = files.get(dev)
            if f is None or f["wav"] is None or f["textgrid"] is None:
                print(f"{session} {dev}: WAV or TextGrid missing, skipped")
                continue
            t = time.time()
            row = analyse(session, dev, f, aliases, args, out_dir)
            rows.append({"session": session, "official_split": split.get(session, ""), "device": dev, **row})
            print(f"{session} {dev}: noise {row.get('noise_dbfs_p50', np.nan):.1f} dBFS, "
                  f"SNR median {row.get('snr_median_db', np.nan):.1f} dB, hum [{row['hum'] or 'none'}], "
                  f"{row['transients']} transients, clip {row['clip_pct']:.4f} % ({time.time() - t:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "noise_summary.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    save_settings(out_dir, __file__, args)
    print(f"\nAnalysed {len(df)} recordings in {(time.time() - start) / 60:.1f} min -> {out_dir}")
    if not df.empty:
        for dev, sub in df.groupby("device", sort=False):
            print(f"  {dev}: median noise {sub['noise_dbfs_p50'].median():.1f} dBFS, "
                  f"median SNR {sub['snr_median_db'].median():.1f} dB, hum in {int((sub['hum'] != '').sum())}/{len(sub)}, "
                  f"files with clipping {int((sub['clip_pct'] > 0).sum())}/{len(sub)}")
        if {"D1", "R1"} <= set(df["device"]):
            snr = df.pivot(index="session", columns="device", values="snr_median_db")
            d = (snr["R1"] - snr["D1"]).dropna()
            print(f"  R1 minus D1 median SNR: {d.median():+.1f} dB (median over sessions); "
                  f"R1 higher in {int((d > 0).sum())}/{len(d)} sessions")


if __name__ == "__main__":
    main()
