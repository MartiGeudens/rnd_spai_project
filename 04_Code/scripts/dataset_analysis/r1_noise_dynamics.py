"""How the moving-mic (R1) recordings change over time, measured next to D1 (fixed mic).

Four measurements on D1 and R1 of the same sessions, over the whole recording (the VAD
gaps alone are too short and contain speech tails). Audio is analysed raw: 48 kHz, no
filtering.

  1. Tones          narrow tones near 4, 6, 8 kHz: in every 5 s frame (averaged spectrum),
                    the peak frequency near each tone and how far it rises above its
                    surroundings; per recording, how often a tone is present and how much
                    its frequency varies.
  2. Noise floor    10th percentile of 20 ms frame levels in every 5 s block (a simple
                    minimum-statistics noise track): how much and how fast it moves.
  3. Level swings   each speaker's level across their solo segments (>= 1 s, nobody else
                    talking): spread, and change between consecutive segments. In D1 a
                    seated speaker's distance to the mic is fixed; in R1 the mic moves.
  4. LF bursts      20-80 Hz band level per 100 ms (read from an FFT, no filter): bursts
                    15 dB above the recording's median (footsteps, handling, bumps), per
                    minute inside and outside speech.

Outputs (outputs/dataset_analysis/r1_noise_dynamics/):
  dynamics_summary.csv  one row per recording
  r1_vs_d1.csv          per session: D1 value, R1 value, R1 - D1, for every measure
  plots/<session>.png   with --plots: noise floor and solo-segment levels over time, D1 vs R1

Sessions: all, or those given with --sessions, minus any given with --exclude.

Runtime: about 10 s per recording (each read fully, ~150 MB).

Usage (from the repository root):
    python scripts/dataset_analysis/r1_noise_dynamics.py --sessions 20260909-1 --plots
    python scripts/dataset_analysis/r1_noise_dynamics.py --plots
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
from src.analysis_utils import (DATASET_ROOT, OUT_DIR, TRACK_DEVICES, count_profile, gaps, inside,  # noqa: E402
                                list_sessions, make_out_dir, merge, read_official_split, read_textgrid,
                                save_settings, session_files, setup_console, speaker_aliases,
                                speaker_intervals, to_db, union)

BLOCK_S = 60.0            # audio is processed in 60 s pieces to keep memory low
TONE_FRAME_S = 5.0        # tones: one averaged spectrum per 5 s ...
TONE_NFFT = 16384         # ... from 16384-sample FFTs (2.9 Hz bins at 48 kHz)
FLOOR_FRAME_S = 0.02      # noise floor: 20 ms frames ...
FLOOR_BLOCK_S = 5.0       # ... 10th percentile in every 5 s block
LF_FRAME_S = 0.1          # LF bursts: 100 ms frames
MIN_SOLO_S = 1.0          # shortest solo segment used for level swings
STEADY_TONE_PCT = 10.0    # a tone counts as steady in a recording when present in >= this % of frames


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=DATASET_ROOT, help="Dataset folder (read-only).")
    p.add_argument("--sessions", nargs="*", help="Only these sessions (default: all).")
    p.add_argument("--exclude", nargs="*", default=[], help="Sessions to leave out.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR / "r1_noise_dynamics")
    p.add_argument("--tones", type=float, nargs="*", default=[4000.0, 6000.0, 8000.0], help="Tone frequencies (Hz).")
    p.add_argument("--tone-db", type=float, default=6.0, help="A tone is present when this many dB above its surroundings.")
    p.add_argument("--burst-db", type=float, default=15.0, help="LF burst threshold above the file's median 20-80 Hz level.")
    p.add_argument("--plots", action="store_true", help="Draw one plot per session.")
    return p.parse_args()


# ----------------------------------------------------------------------------- measurements

def blocks(length):
    return [(t, min(t + BLOCK_S, length)) for t in np.arange(0.0, length, BLOCK_S)]


def tone_stability(x, sr, tones, tone_db) -> dict:
    """Per 5 s frame: peak frequency within +-50 Hz of each tone and its prominence.

    Each 5 s frame is a Welch average of ~28 half-overlapping 16384-sample FFTs (2.9 Hz bins).
    A single FFT per frame would be too noisy: its largest bin in a 100-bin band lies ~8 dB
    above the median by chance alone. The peak frequency is refined between bins with a
    parabola through the peak bin and its two neighbours (dB values).
    """
    peaks = {f0: [] for f0 in tones}
    frame = int(TONE_FRAME_S * sr)
    for i in range(0, len(x) - frame + 1, frame):
        f, p = welch(x[i: i + frame], fs=sr, nperseg=TONE_NFFT, noverlap=TONE_NFFT // 2, window="hann")
        p_db = to_db(p)
        df = f[1] - f[0]
        for f0 in tones:
            d = np.abs(f - f0)
            band = np.flatnonzero(d <= 50)
            side = (d >= 60) & (d <= 250)
            k = band[np.argmax(p_db[band])]
            a, b, c = p_db[k - 1], p_db[k], p_db[k + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
            peaks[f0].append((f[k] + shift * df, b - np.median(p_db[side])))
    out = {}
    for f0, vals in peaks.items():
        name = f"tone_{f0 / 1000:g}k"
        arr = np.array(vals) if vals else np.zeros((0, 2))
        present = arr[arr[:, 1] >= tone_db] if len(arr) else arr
        ok = len(present) >= 5
        med = float(np.median(present[:, 0])) if ok else np.nan
        near = present[np.abs(present[:, 0] - med) <= 3.0] if ok else present[:0]
        out[f"{name}_peak_pct"] = 100 * len(present) / len(arr) if len(arr) else np.nan
        # frames with a tone within +-3 Hz of the file's median tone frequency (random peaks rarely land there)
        out[f"{name}_present_pct"] = 100 * len(near) / len(arr) if len(arr) else np.nan
        out[f"{name}_freq_median_hz"] = med
        # robust spread: 1.4826 x median absolute deviation (= std for a normal distribution, ignores stray frames)
        out[f"{name}_freq_spread_hz"] = float(1.4826 * np.median(np.abs(present[:, 0] - med))) if ok else np.nan
        out[f"{name}_prominence_db"] = float(np.median(near[:, 1])) if len(near) else np.nan
    return out


def frame_db(x, sr, frame_s, chunk_frames=3000):
    """Level (dB) of consecutive frames, computed a chunk at a time to keep memory low."""
    n = int(frame_s * sr)
    m = len(x) // n
    out = []
    for i in range(0, m, chunk_frames):
        fr = x[i * n: min(i + chunk_frames, m) * n].reshape(-1, n).astype(np.float64)
        out.append((fr ** 2).mean(axis=1))
    return to_db(np.concatenate(out)) if out else np.zeros(0)


def noise_floor(x, sr) -> tuple[dict, np.ndarray]:
    """10th percentile of 20 ms frame levels in each 5 s block: a minimum-statistics noise track."""
    lv = frame_db(x, sr, FLOOR_FRAME_S)
    per = int(FLOOR_BLOCK_S / FLOOR_FRAME_S)
    nb = len(lv) // per
    floor = np.percentile(lv[: nb * per].reshape(nb, per), 10, axis=1)
    step = int(round(10.0 / FLOOR_BLOCK_S))                    # blocks per 10 s
    change = np.abs(floor[step:] - floor[:-step]) if nb > step else np.zeros(0)
    return {"floor_median_dbfs": float(np.median(floor)), "floor_p10_dbfs": float(np.percentile(floor, 10)),
            "floor_p90_dbfs": float(np.percentile(floor, 90)),
            "floor_spread_db": float(np.percentile(floor, 90) - np.percentile(floor, 10)),
            "floor_change_per_10s_db": float(np.median(change)) if change.size else np.nan}, floor


def level_swings(x, sr, spk) -> tuple[dict, list]:
    """Each speaker's level over their solo segments (>= 1 s, nobody else talking)."""
    bounds, counts = count_profile(spk)
    overlap = merge([(bounds[i], bounds[i + 1]) for i in np.flatnonzero(counts >= 2)])
    spreads, changes, points = [], [], []
    for name, ivs in spk.items():
        solo = []
        for s, e in ivs:                                       # cut the overlap out of each segment
            solo += [(a, b) for a, b in gaps(overlap, s, e) if b - a >= MIN_SOLO_S]
        if len(solo) < 5:
            continue
        lv = np.array([to_db(np.mean(x[int(a * sr): int(b * sr)].astype(np.float64) ** 2)) for a, b in solo])
        spreads.append(np.percentile(lv, 90) - np.percentile(lv, 10))
        changes.append(np.median(np.abs(np.diff(lv))))
        points += [(0.5 * (a + b), v, name) for (a, b), v in zip(solo, lv)]
    return {"n_speakers_measured": len(spreads),
            "within_speaker_level_spread_db": float(np.median(spreads)) if spreads else np.nan,
            "within_speaker_level_change_db": float(np.median(changes)) if changes else np.nan}, points


def lf_bursts(x, sr, vad, burst_db) -> dict:
    """20-80 Hz band level per 100 ms from an FFT; bursts = frames burst_db above the file median."""
    n = int(LF_FRAME_S * sr)
    levels = []
    for s, e in blocks(len(x) / sr):
        seg = x[int(s * sr): int(e * sr)]
        if len(seg) < n:
            continue
        f, _, S = spectrogram(seg, fs=sr, nperseg=n, noverlap=0, window="hann", mode="psd")
        band = (f >= 20) & (f <= 80)
        levels.append(to_db(S[band].sum(axis=0) * (f[1] - f[0])))
    lv = np.concatenate(levels)
    hot = np.flatnonzero(lv >= np.median(lv) + burst_db)
    events = []                                                # join hot frames at most 1 frame apart
    for i in hot:
        if events and i - events[-1][-1] <= 2:
            events[-1].append(i)
        else:
            events.append([i])
    centres = np.array([(np.mean(ev) + 0.5) * LF_FRAME_S for ev in events])
    in_speech = inside(centres, vad) if len(centres) else np.zeros(0, bool)
    length = len(x) / sr
    speech_min = sum(e - s for s, e in vad) / 60
    other_min = length / 60 - speech_min
    return {"lf_median_dbfs": float(np.median(lv)),
            "lf_bursts_per_min_speech": in_speech.sum() / speech_min if speech_min > 0 else np.nan,
            "lf_bursts_per_min_nonspeech": (~in_speech).sum() / other_min if other_min > 0 else np.nan}


def analyse(f, aliases, args):
    x, sr = sf.read(str(f["wav"]), dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x[:, 0])
    length = len(x) / sr
    spk = speaker_intervals(read_textgrid(f["textgrid"]), aliases, end=length)
    row = {"length_s": length}
    row.update(tone_stability(x, sr, args.tones, args.tone_db))
    floor_stats, floor = noise_floor(x, sr)
    row.update(floor_stats)
    swing_stats, points = level_swings(x, sr, spk)
    row.update(swing_stats)
    row.update(lf_bursts(x, sr, union(spk), args.burst_db))
    return row, floor, points


# ----------------------------------------------------------------------------- plots and printout

def print_overview(summary: pd.DataFrame, pair: pd.DataFrame, tones) -> None:
    """Medians over sessions for D1 and R1, and how many recordings carry a steady tone."""
    print("Medians over sessions:              D1        R1   R1 - D1")
    for c in ("floor_spread_db", "floor_change_per_10s_db", "within_speaker_level_spread_db",
              "within_speaker_level_change_db", "lf_bursts_per_min_speech", "lf_bursts_per_min_nonspeech"):
        if f"{c}_R1_minus_D1" in pair:
            print(f"  {c:32s} {pair[f'{c}_D1'].median():8.2f}  {pair[f'{c}_R1'].median():8.2f}  "
                  f"{pair[f'{c}_R1_minus_D1'].median():+8.2f}")
    for dev in TRACK_DEVICES:
        sub = summary[summary["device"] == dev]
        counts = {}
        for f0 in tones:
            name = f"{f0 / 1000:g}k"
            counts[name] = int((sub[f"tone_{name}_present_pct"] >= STEADY_TONE_PCT).sum())
        print(f"  {dev}: recordings with a steady tone (of {len(sub)}): {counts}")


def plot_session(path, session, floors, points):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for dev, color in (("D1", "tab:blue"), ("R1", "tab:orange")):
        if dev in floors:
            t = (np.arange(len(floors[dev])) + 0.5) * FLOOR_BLOCK_S
            a1.plot(t, floors[dev], color=color, label=dev)
        if points.get(dev):
            pts = np.array([(t, v) for t, v, _ in points[dev]])
            a2.plot(pts[:, 0], pts[:, 1], ".", color=color, markersize=3, label=dev)
    a1.set_ylabel("noise floor (dBFS)")
    a1.set_title(f"{session}: noise floor (10th percentile per 5 s) and solo-segment levels")
    a1.legend()
    a2.set_ylabel("solo-segment level (dBFS)")
    a2.set_xlabel("time (s)")
    a2.legend()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    setup_console()
    args = parse_args()
    out_dir = make_out_dir(args.out_dir, args.data_root)
    split = read_official_split(args.data_root)
    sessions = list_sessions(args.data_root, args.sessions)
    excluded = set(args.exclude)
    sessions = [s for s in sessions if s not in excluded]
    print(f"{len(sessions)} sessions to analyse ({len(excluded)} excluded)")

    rows, start = [], time.time()
    for session in sessions:
        files = session_files(args.data_root, session)
        aliases = speaker_aliases(args.data_root, session)
        floors, points = {}, {}
        for dev in TRACK_DEVICES:
            f = files.get(dev)
            if not f or f["wav"] is None or f["textgrid"] is None:
                continue
            row, floors[dev], points[dev] = analyse(f, aliases, args)
            rows.append({"session": session, "official_split": split.get(session, ""), "device": dev, **row})
        if args.plots:
            plot_session(make_out_dir(out_dir / "plots", args.data_root) / f"{session}.png", session, floors, points)
        msg = [f"{r['device']} floor spread {r['floor_spread_db']:.1f} dB, level spread "
               f"{r['within_speaker_level_spread_db']:.1f} dB" for r in rows if r["session"] == session]
        print(f"{session}: " + " | ".join(msg) + f"  [{time.time() - start:.0f} s]", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "dynamics_summary.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    measures = [c for c in summary.columns if c not in ("session", "official_split", "device")]
    wide = summary.pivot(index="session", columns="device", values=measures)
    pair = pd.DataFrame(index=wide.index)
    for c in measures:
        if ("D1" in wide[c]) and ("R1" in wide[c]):
            pair[f"{c}_D1"], pair[f"{c}_R1"] = wide[c]["D1"], wide[c]["R1"]
            pair[f"{c}_R1_minus_D1"] = wide[c]["R1"] - wide[c]["D1"]
    pair.reset_index().to_csv(out_dir / "r1_vs_d1.csv", index=False, float_format="%.3f")
    save_settings(out_dir, __file__, args)

    print(f"\nAnalysed {len(summary)} recordings in {(time.time() - start) / 60:.1f} min -> {out_dir}\n")
    print_overview(summary, pair, args.tones)


if __name__ == "__main__":
    main()
