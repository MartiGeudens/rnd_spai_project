"""
Single-speaker pieces from solo speech: 1.5 s windows, neighbouring windows compared with BIC.

This is the first clustering pass. It cuts each solo segment (speech with nobody talking over it)
into pieces that are each assumed to hold one voice, so that later speaker models get several
seconds of one person's frames. It also catches speaker changes that have no pause in between.

Inputs
------
  mfcc      (T, C) array from extract_recording_mfcc (speechfeatureextraction.py):
            one row per frame, CMVN-normalised, columns c0..c(C-1) (C = 20 in the
            GMM pipeline).
            c0 is loudness, which follows the distance to the microphone rather than the voice,
            so the BIC test uses columns 1..C-1 only (FIRST_BIC_COLUMN).
  segments  solo segments as a list of (start, end) in seconds; see solo_segments().

The frame grid is 20 ms frames every 10 ms, cut from sample 0. The final frame is zero-padded
when the recording ends before that frame does. At 16 kHz frame i covers samples
[i*160, i*160 + 320), so its centre is i * 10 ms + 10 ms on the recording clock.

Method
------
1. Windows. Every solo segment is cut into 1.5 s windows with a 0.75 s hop (about 150 frames).
     - segment shorter than 0.5 s  -> no window (status "short"; left for later smoothing)
     - segment of 0.5 to 1.5 s     -> one window, the whole segment
     - longer segment              -> windows at start + k * 0.75 s; if the last one stops before
                                      the segment end, one more window ends exactly at the segment
                                      end (every frame covered, every window full length)

2. BIC test per pair of neighbouring windows (a, b). The two windows share a stretch (0.75 s with
   the default hop). The candidate boundary m is the middle of that shared stretch, e.g.
   w5 = 3.0-4.5 s, w6 = 3.75-5.25 s -> m = 4.125 s. With every frame counted once, compare
       one Gaussian for [a.start, b.end)   vs   two Gaussians for [a.start, m) and [m, b.end)

       dBIC = N/2 log|S| - N1/2 log|S1| - N2/2 log|S2| - lambda * P/2 * log N

   N, N1, N2 = valid frames of the whole stretch and of its two parts; S = diagonal covariances
   (ML, floored); P = 2d parameters per diagonal Gaussian, so P/2 * log N = d * log N.
   dBIC > 0 means two voices fit better than one.
   Sources: Chen & Gopalakrishnan 1998 (BIC test, change at the dBIC maximum); Zhu et al. 2005
   (local penalty with N = N1 + N2; change points at maxima of a Gaussian distance between
   adjacent sliding windows).

   Decision per pair:
     - "new piece"  dBIC > 0 and (peak_only=False, or dBIC is a local maximum: higher than the
                    pair before it and at least as high as the pair after it). One speaker change
                    usually raises dBIC in two or three neighbouring pairs; only the highest one
                    becomes the boundary.
     - "undecided"  fewer than min_side_frames valid frames on one side; treated as a new piece,
                    because this pass must almost never join two voices (splitting one voice is
                    repaired by the later clustering, joining two is not)
     - "same"       otherwise: window b joins the piece of window a

3. Pieces. Each segment is cut at the boundary times m of its "new piece" and "undecided" pairs.
   A frame belongs to the window or piece that holds its centre time, intervals [start, end), so
   no frame is in two pieces. Boundaries lie on the grid of window midpoints (error at most half
   a hop); frame-accurate boundaries are left to a later resegmentation.

All times are seconds on the recording clock; frame_start/frame_end are row ranges
[frame_start, frame_end) into the mfcc array that was passed in.

Calling it from main.py (once the pipeline order is fixed; main.py is not changed yet)
-------------------------------------------------------------------------------------
    from speechfeatureextraction import extract_recording_mfcc
    from bic_segmentation import BicSegmenter, solo_segments

    audio16 = ...                                                  # Wiener output resampled to 16 kHz
    mfcc, stats = extract_recording_mfcc(audio16)                  # whole recording: (T, 20), c0..c19
    solo = solo_segments(validated_intervals, overlap_intervals)   # overlap_intervals=() until they exist
    result = BicSegmenter().segment(mfcc, solo, duration_s=len(audio16) / 16000)
    for w in result.warnings:
        print("warning:", w)
    result.save(args.out_dir, f"{args.session}_{args.track}")       # 4 CSV tables + settings JSON
    pieces = result.pieces_list()                                   # [(start_s, end_s, frame_start, frame_end)]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# ============================================================================ settings

# Frame grid used by speechfeatureextraction.extract_recording_mfcc.
SAMPLE_RATE = 16000
FRAME_LENGTH_MS = 20
FRAME_SHIFT_MS = 10
FIRST_BIC_COLUMN = 1     # column 0 is c0 (loudness): left out of the BIC test

WIN_S = 1.5              # window length
HOP_S = 0.75             # window hop
MIN_WIN_S = 0.5          # shortest segment that still gets a window
LAMBDA = 2.0             # BIC penalty weight (2: longer pieces at almost no purity cost; the first setting was 1)
MIN_SIDE_FRAMES = 50     # valid frames needed on each side of a BIC test (0.5 s)
VAR_FLOOR = 1e-4         # floor for each variance (unit variance after CMVN)
PEAK_ONLY = True         # boundary only at local maxima of dBIC
GUARD_S = 0.1            # removed on each side of an overlap region when making solo segments

MEAN_LIMIT = 0.3         # input check: |mean| of each coefficient after CMVN
STD_RANGE = (0.5, 2.0)   # input check: spread of each coefficient after CMVN
TOL = 1e-6               # time tolerance in s (times are on a 1 us grid)


# ============================================================================ inputs

def mfcc_frame_times(n_frames: int, sample_rate: int = SAMPLE_RATE, frame_length_ms: float = FRAME_LENGTH_MS,
                     frame_shift_ms: float = FRAME_SHIFT_MS, offset_s: float = 0.0) -> np.ndarray:
    """Centre time (s) of each MFCC frame on the recording feature grid.

    The extractor cuts frame i from samples [i*step, i*step + length) of the signal it was given,
    with length and step rounded to whole samples as below. offset_s = time of that signal's first
    sample on the recording clock (0 when the whole recording was passed in).
    """
    length = int(round((frame_length_ms / 1000) * sample_rate))
    step = int(round((frame_shift_ms / 1000) * sample_rate))
    centres = offset_s + (np.arange(n_frames) * step + length / 2) / sample_rate
    return np.round(centres, 6)


def _merge(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort intervals and join the ones that overlap or touch."""
    out: list[tuple[float, float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if out and s <= out[-1][1] + TOL:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def solo_segments(speech_intervals: Iterable[tuple[float, float]],
                  overlap_intervals: Iterable[tuple[float, float]] = (),
                  guard_s: float = GUARD_S) -> list[tuple[float, float]]:
    """Solo segments = speech regions minus overlap regions, minus guard_s on each side of an overlap.

    Overlap edges are uncertain, so a small guard is cut away there. With no overlap regions
    (not available yet) the speech regions are returned merged and sorted.
    """
    cut = _merge((s - guard_s, e + guard_s) for s, e in overlap_intervals)
    out = []
    for s, e in _merge(speech_intervals):
        cur = s
        for cs, ce in cut:
            if ce <= cur or cs >= e:
                continue
            if cs > cur:
                out.append((cur, cs))
            cur = max(cur, ce)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return [(round(a, 6), round(b, 6)) for a, b in out if b - a > TOL]


def _segment_table(segments: Iterable[tuple[float, float]]) -> pd.DataFrame:
    """List of (start, end) -> DataFrame seg_id, start_s, end_s, sorted by start (seg0001, ...)."""
    rows = sorted((round(float(s), 6), round(float(e), 6)) for s, e in segments if e > s)
    width = max(4, len(str(len(rows))))
    return pd.DataFrame({"seg_id": [f"seg{i:0{width}d}" for i in range(1, len(rows) + 1)],
                         "start_s": [s for s, _ in rows], "end_s": [e for _, e in rows]})


def check_inputs(mfcc: np.ndarray, t: np.ndarray, bad: np.ndarray, segs: pd.DataFrame,
                 first_column: int = FIRST_BIC_COLUMN) -> list[str]:
    """Warnings about the inputs (empty list = all fine). Nothing is changed."""
    warn = []
    n_nonfinite = int((~np.isfinite(mfcc)).any(axis=1).sum())
    if n_nonfinite:
        warn.append(f"{n_nonfinite} frames contain NaN or Inf (left out of every statistic)")
    if mfcc.shape[1] != 20:
        warn.append(f"{mfcc.shape[1]} coefficients per frame (GMM pipeline expects 20: c0..c19); "
                    f"columns {first_column}..{mfcc.shape[1] - 1} are used for BIC")
    good = mfcc[~bad][:, first_column:]
    if len(good):
        mean, std = good.mean(axis=0), good.std(axis=0)
        flat = [first_column + i for i in np.flatnonzero(std < 1e-6)]
        if flat:
            warn.append(f"flat coefficient(s): c{flat}")
        if np.any(np.abs(mean) > MEAN_LIMIT):
            warn.append(f"coefficient means up to {np.abs(mean).max():.2f} (expected near 0 after CMVN)")
        if np.any((std < STD_RANGE[0]) | (std > STD_RANGE[1])):
            warn.append(f"coefficient spreads {std.min():.2f}..{std.max():.2f} (expected near 1 after CMVN)")
    if len(segs) == 0:
        warn.append("no solo segments")
    elif len(t):
        if segs["end_s"].max() > t[-1] + 0.05 or segs["start_s"].min() < t[0] - 0.05:
            warn.append(f"solo segments reach outside the MFCC frames ({t[0]:.2f}-{t[-1]:.2f} s): were the "
                        f"MFCCs computed on the whole recording, at the sample rate given here?")
        if np.any(segs["start_s"].to_numpy()[1:] < segs["end_s"].to_numpy()[:-1] - TOL):
            warn.append("solo segments overlap each other")
    return warn


def frame_range(t: np.ndarray, start: float, end: float) -> tuple[int, int]:
    """Rows whose centre time lies in [start, end): rows i0..i1-1 (t is sorted)."""
    return (int(np.searchsorted(t, round(start, 6), side="left")),
            int(np.searchsorted(t, round(end, 6), side="left")))


#  1. windows

def window_bounds(start: float, end: float, win_s: float, hop_s: float, min_win_s: float) -> list[tuple]:
    """(start, end) of the windows of one segment; empty list if the segment is too short."""
    length = end - start
    if length < min_win_s - TOL:
        return []
    if length <= win_s + TOL:
        return [(start, end)]
    out, k = [], 0
    while start + k * hop_s + win_s <= end + TOL:
        s = round(start + k * hop_s, 6)
        out.append((s, round(s + win_s, 6)))
        k += 1
    if out[-1][1] < end - TOL:                      # tail: one more window ending at the segment end
        out.append((round(end - win_s, 6), end))
    return out


def make_windows(segs: pd.DataFrame, t: np.ndarray, bad: np.ndarray, win_s=WIN_S, hop_s=HOP_S,
                 min_win_s=MIN_WIN_S) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Windows of every solo segment.

    Returns (seg_table, windows):
      seg_table  seg_id, start_s, end_s, frame_start, frame_end, n_frames, n_windows, status
      windows    seg_id, win, start_s, end_s, frame_start, frame_end, n_frames, n_valid
    status: "ok", "short" (shorter than min_win_s) or "no_frames" (no MFCC frame inside).
    """
    seg_rows, win_rows = [], []
    for seg in segs.itertuples(index=False):
        f0, f1 = frame_range(t, seg.start_s, seg.end_s)
        wins = window_bounds(seg.start_s, seg.end_s, win_s, hop_s, min_win_s) if f1 > f0 else []
        status = "no_frames" if f1 == f0 else ("ok" if wins else "short")
        seg_rows.append({"seg_id": seg.seg_id, "start_s": seg.start_s, "end_s": seg.end_s,
                         "frame_start": f0, "frame_end": f1, "n_frames": f1 - f0,
                         "n_windows": len(wins), "status": status})
        for k, (s, e) in enumerate(wins, start=1):
            w0, w1 = frame_range(t, s, e)
            win_rows.append({"seg_id": seg.seg_id, "win": k, "start_s": s, "end_s": e,
                             "frame_start": w0, "frame_end": w1, "n_frames": w1 - w0,
                             "n_valid": int((~bad[w0:w1]).sum())})
    seg_cols = ["seg_id", "start_s", "end_s", "frame_start", "frame_end", "n_frames", "n_windows", "status"]
    win_cols = ["seg_id", "win", "start_s", "end_s", "frame_start", "frame_end", "n_frames", "n_valid"]
    return pd.DataFrame(seg_rows, columns=seg_cols), pd.DataFrame(win_rows, columns=win_cols)


# 2. BIC test per pair

def _logdet_diag(z: np.ndarray, var_floor: float) -> float:
    """log |S| of a diagonal ML covariance: the sum of the log variances (ddof = 0)."""
    return float(np.log(np.maximum(z.var(axis=0), var_floor)).sum())


def bic_terms(left: np.ndarray, right: np.ndarray, var_floor: float = VAR_FLOOR) -> tuple[float, float]:
    """(glr, penalty) for two blocks of frames; dBIC = glr - lambda * penalty.

    glr     = N/2 log|S| - N1/2 log|S1| - N2/2 log|S2|   (gain in log-likelihood from two Gaussians)
    penalty = d * ln N                                    (P/2 * ln N with P = 2d, diagonal)
    """
    n1, n2 = len(left), len(right)
    n, d = n1 + n2, left.shape[1]
    both = np.vstack([left, right])
    glr = 0.5 * (n * _logdet_diag(both, var_floor) - n1 * _logdet_diag(left, var_floor)
                 - n2 * _logdet_diag(right, var_floor))
    return glr, d * float(np.log(n))


def score_pairs(windows: pd.DataFrame, x: np.ndarray, t: np.ndarray, bad: np.ndarray,
                min_side_frames=MIN_SIDE_FRAMES, var_floor=VAR_FLOOR) -> pd.DataFrame:
    """One BIC test per pair of neighbouring windows inside each segment.

    x holds only the columns used for BIC. Returns seg_id, win_a, win_b, split_s, n_left, n_right,
    glr, penalty (glr and penalty are NaN when a side has fewer than min_side_frames valid frames).
    """
    rows = []
    for seg_id, w in windows.groupby("seg_id", sort=False):
        w = w.sort_values("win")
        for a, b in zip(w.itertuples(index=False), w.iloc[1:].itertuples(index=False)):
            m = round((b.start_s + a.end_s) / 2, 6)          # middle of the shared stretch
            sides = []
            for s, e in ((a.start_s, m), (m, b.end_s)):
                i0, i1 = frame_range(t, s, e)
                sides.append(x[i0:i1][~bad[i0:i1]])
            n_left, n_right = len(sides[0]), len(sides[1])
            if min(n_left, n_right) >= min_side_frames:
                glr, penalty = bic_terms(sides[0], sides[1], var_floor)
            else:
                glr = penalty = float("nan")
            rows.append({"seg_id": seg_id, "win_a": a.win, "win_b": b.win, "split_s": m,
                         "n_left": n_left, "n_right": n_right, "glr": glr, "penalty": penalty})
    cols = ["seg_id", "win_a", "win_b", "split_s", "n_left", "n_right", "glr", "penalty"]
    return pd.DataFrame(rows, columns=cols)


def decide(pairs: pd.DataFrame, lam: float = LAMBDA, peak_only: bool = PEAK_ONLY) -> pd.DataFrame:
    """Add delta_bic, peak and decision ("same", "new piece", "undecided") to the pair table.

    Needs only glr and penalty, so a lambda sweep re-runs this and build_pieces, not the BIC tests.
    """
    out = pairs.copy()
    out["delta_bic"] = out["glr"] - lam * out["penalty"]
    out["peak"] = False
    out["decision"] = "same"
    for _, idx in out.groupby("seg_id", sort=False).groups.items():
        idx = out.loc[idx].sort_values("win_a").index
        d = out.loc[idx, "delta_bic"].to_numpy(float)
        v = np.where(np.isnan(d), -np.inf, d)               # undecided neighbours never block a peak
        left = np.r_[-np.inf, v[:-1]]
        right = np.r_[v[1:], -np.inf]
        peak = ~np.isnan(d) & (v > left) & (v >= right)
        new = (v > 0) & (peak if peak_only else True)
        out.loc[idx, "peak"] = peak
        out.loc[idx, "decision"] = np.where(np.isnan(d), "undecided", np.where(new, "new piece", "same"))
    return out


#  3. pieces

def build_pieces(seg_table: pd.DataFrame, windows: pd.DataFrame, pairs: pd.DataFrame,
                 t: np.ndarray, bad: np.ndarray) -> pd.DataFrame:
    """Cut each segment at its boundary pairs.

    Returns piece_id, seg_id, start_s, end_s, frame_start, frame_end, n_frames, n_valid,
    first_win, last_win, n_windows; piece_id p001, p002, ... in time order.
    """
    rows = []
    for seg in seg_table[seg_table["status"] == "ok"].itertuples(index=False):
        w = windows[windows["seg_id"] == seg.seg_id].sort_values("win")
        p = pairs[pairs["seg_id"] == seg.seg_id].sort_values("win_a")
        cut = p[p["decision"] != "same"]
        bounds = [seg.start_s] + cut["split_s"].tolist() + [seg.end_s]
        assert all(b > a for a, b in zip(bounds[:-1], bounds[1:])), f"{seg.seg_id}: boundaries not increasing"
        firsts = [int(w["win"].iloc[0])] + cut["win_b"].astype(int).tolist()
        lasts = [f - 1 for f in firsts[1:]] + [int(w["win"].iloc[-1])]
        mine = []
        for s, e, fw, lw in zip(bounds[:-1], bounds[1:], firsts, lasts):
            f0, f1 = frame_range(t, s, e)
            mine.append({"seg_id": seg.seg_id, "start_s": s, "end_s": e, "frame_start": f0, "frame_end": f1,
                         "n_frames": f1 - f0, "n_valid": int((~bad[f0:f1]).sum()),
                         "first_win": fw, "last_win": lw, "n_windows": lw - fw + 1})
        # the pieces must tile the segment: no gap, no shared time, no shared frame
        assert mine[0]["frame_start"] == seg.frame_start and mine[-1]["frame_end"] == seg.frame_end
        assert all(a["frame_end"] == b["frame_start"] for a, b in zip(mine[:-1], mine[1:]))
        rows += mine

    cols = ["piece_id", "seg_id", "start_s", "end_s", "frame_start", "frame_end", "n_frames", "n_valid",
            "first_win", "last_win", "n_windows"]
    if rows:
        pieces = pd.DataFrame(rows).sort_values("start_s", kind="stable").reset_index(drop=True)
    else:
        pieces = pd.DataFrame(columns=cols[1:])
    width = max(3, len(str(len(pieces))))
    pieces.insert(0, "piece_id", [f"p{i:0{width}d}" for i in range(1, len(pieces) + 1)])
    return pieces[cols]


#  result and main class

def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Times to 1 us, BIC values to 3 decimals; pandas writes the shortest form (4.125, not 4.125000)."""
    df = df.copy()
    for col in df.columns:
        if col.endswith("_s"):
            df[col] = df[col].astype(float).round(6)
        elif col in ("glr", "penalty", "delta_bic"):
            df[col] = df[col].astype(float).round(3)
    df.to_csv(path, index=False)


@dataclass
class SegmentationResult:
    """Everything one call of BicSegmenter.segment produces for one recording."""
    segments: pd.DataFrame    # one row per solo segment: frames, windows, pieces, status
    windows: pd.DataFrame     # the windows (start, end, frame rows, valid frames)
    pairs: pd.DataFrame       # one row per pair of neighbouring windows: BIC terms and decision
    pieces: pd.DataFrame      # runs of windows judged to be one voice
    warnings: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    frame_times: np.ndarray | None = None
    bad: np.ndarray | None = None

    def pieces_list(self) -> list[tuple[float, float, int, int]]:
        """[(start_s, end_s, frame_start, frame_end)] in time order; frame rows index the mfcc array."""
        return [(float(r.start_s), float(r.end_s), int(r.frame_start), int(r.frame_end))
                for r in self.pieces.itertuples(index=False)]

    def save(self, out_dir, stem: str) -> Path:
        """Write <stem>_segments/_windows/_pairs/_pieces.csv and <stem>_settings.json into out_dir."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("segments", "windows", "pairs", "pieces"):
            _write_csv(getattr(self, name), out / f"{stem}_{name}.csv")
        info = {"settings": self.settings, "warnings": self.warnings}
        (out / f"{stem}_settings.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        return out


class BicSegmenter:
    """Cuts solo speech into single-voice pieces: windows, then a BIC test per pair of neighbours."""

    def __init__(self, win_s=WIN_S, hop_s=HOP_S, min_win_s=MIN_WIN_S, lam=LAMBDA, peak_only=PEAK_ONLY,
                 min_side_frames=MIN_SIDE_FRAMES, var_floor=VAR_FLOOR, first_bic_column=FIRST_BIC_COLUMN,
                 sample_rate=SAMPLE_RATE, frame_length_ms=FRAME_LENGTH_MS, frame_shift_ms=FRAME_SHIFT_MS):
        """All settings of the method; the frame settings must match MFCC extraction."""
        self.win_s = win_s
        self.hop_s = hop_s
        self.min_win_s = min_win_s
        self.lam = lam
        self.peak_only = peak_only
        self.min_side_frames = min_side_frames
        self.var_floor = var_floor
        self.first_bic_column = first_bic_column
        self.sample_rate = sample_rate
        self.frame_length_ms = frame_length_ms
        self.frame_shift_ms = frame_shift_ms

    def segment(self, mfcc, segments: Iterable[tuple[float, float]], offset_s: float = 0.0,
                bad=None, frame_times=None, duration_s: float | None = None) -> SegmentationResult:
        """Run windows -> BIC per neighbouring pair -> decisions -> pieces for one recording.

        mfcc         (T, C) output of extract_recording_mfcc, column 0 = c0
        segments     solo segments [(start_s, end_s), ...] on the recording clock
        offset_s     recording time of the first sample of the signal given to feature extraction
        bad          optional (T,) bool: frames to leave out (clicks, clipping); NaN/Inf rows always are
        frame_times  optional (T,) frame centre times in s, used instead of the rebuilt grid
        duration_s   optional length in s of the signal given to feature extraction; if given, the rebuilt
                     frame times are checked against it (catches a sample-rate mismatch, e.g. 48 kHz
                     audio passed to an extractor set to 16 kHz, which would stretch every time 3x)
        """
        mfcc = np.asarray(mfcc, dtype=np.float64)
        if mfcc.ndim != 2:
            raise ValueError(f"mfcc must be a 2-D (frames, coefficients) array, got shape {mfcc.shape}")
        if mfcc.shape[1] <= self.first_bic_column:
            raise ValueError(f"mfcc has {mfcc.shape[1]} columns; BIC needs columns from {self.first_bic_column} on")
        n = len(mfcc)

        if frame_times is None:
            t = mfcc_frame_times(n, self.sample_rate, self.frame_length_ms, self.frame_shift_ms, offset_s)
        else:
            t = np.round(np.asarray(frame_times, dtype=np.float64), 6)
        if len(t) != n:
            raise ValueError(f"{n} MFCC frames but {len(t)} frame times")
        if np.any(np.diff(t) <= 0):
            raise ValueError("frame times must be strictly increasing")

        bad = np.zeros(n, dtype=bool) if bad is None else np.asarray(bad, dtype=bool).copy()
        if len(bad) != n:
            raise ValueError(f"{n} MFCC frames but {len(bad)} bad-frame flags")
        bad |= ~np.isfinite(mfcc).all(axis=1)          # frames with NaN/Inf cannot enter any statistic

        segs = _segment_table(segments)
        warnings = check_inputs(mfcc, t, bad, segs, self.first_bic_column)
        if duration_s is not None and n and abs(t[-1] - (offset_s + duration_s)) > 0.05:
            warnings.append(f"last MFCC frame is at {t[-1]:.2f} s but the signal ends at {offset_s + duration_s:.2f} s: "
                            f"does sample_rate={self.sample_rate} match the feature-extraction audio?")
        x = mfcc[:, self.first_bic_column:]

        seg_table, windows = make_windows(segs, t, bad, self.win_s, self.hop_s, self.min_win_s)
        pairs = decide(score_pairs(windows, x, t, bad, self.min_side_frames, self.var_floor),
                       self.lam, self.peak_only)
        pieces = build_pieces(seg_table, windows, pairs, t, bad)
        counts = pieces.groupby("seg_id").size()
        seg_table["n_pieces"] = seg_table["seg_id"].map(counts).fillna(0).astype(int)

        settings = dict(vars(self), offset_s=offset_s, n_frames=n, n_columns=mfcc.shape[1],
                        frame_times_given=frame_times is not None)
        return SegmentationResult(
            seg_table,
            windows,
            pairs,
            pieces,
            warnings,
            settings,
            t,
            bad,
        )
