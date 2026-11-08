"""Label-based score of the windowed SepFormer stage (diarization/separate_windows.py).

The reference labels are used ONLY to score; SepFormer sees audio + oracle VAD only. No close-talk audio.

Per window, n_ref = number of reference speakers with >= min_ref_s speech inside the window.

1. Count: does the stage give the right number of segments? target = min(n_ref, 2) (SepFormer has 2
   outputs). Reported per drop threshold (dB) for mode=all and mode=overlap:
     acc        share of windows with n_kept == target
     keep1|1    share of 1-speaker windows that give 1 segment
     keep2|2+   share of windows with 2+ speakers that give 2 segments
2. Separation (windows with n_ref >= 2, both outputs): frame energy envelope (dB, 20 ms frames, inside
   the VAD) of each output vs the 0/1 activity of each reference speaker; outputs matched 1-to-1 to
   speakers with the Hungarian algorithm.
     act_out   mean matched correlation of the outputs
     act_in    the same speakers' correlation with the unseparated window
     gain      act_out - act_in (> 0: the outputs follow single speakers better than the mixture)
     xcorr     mean |correlation| between the 2 output waveforms (lower = more different)
   Only speakers whose activity changes inside the window can be scored (a speaker who talks the
   whole window gives no correlation), so n_scored says how many windows count.

    ../.venv/Scripts/python.exe scripts/sepwin_score.py --session 20260924-5 --max-minutes 5
    ../.venv/Scripts/python.exe scripts/sepwin_score.py --session 20260924-5 --max-minutes 5 --win 1 --hop 0.5
Appends to results/sepwin_scores.csv.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diarization.audio import SAMPLE_RATE, load_vad                                   # noqa: E402
from diarization.separate_windows import (keep_outputs, levels_db, overlap_windows,  # noqa: E402
                                          separated_windows, vad_mask)
from src.config import RESULTS_DIR                                                     # noqa: E402
from src.evaluation import load_reference                                              # noqa: E402

FRAME = int(0.02 * SAMPLE_RATE)
THRESHOLDS = (3, 6, 10, 15, 20, 25, 30)


def env_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // FRAME
    return 10 * np.log10((x[: n * FRAME].astype(np.float64).reshape(n, FRAME) ** 2).mean(1) + 1e-12)


def corr(a, b) -> float:
    return 0.0 if a.std() < 1e-9 or b.std() < 1e-9 else float(np.corrcoef(a, b)[0, 1])


def ref_activity(ref: dict, t0: float, n_frames: int, min_ref_s: float):
    """(n_spk_in_window, n_frames) 0/1 activity of the speakers with >= min_ref_s speech in the window."""
    t = t0 + (np.arange(n_frames) + 0.5) * FRAME / SAMPLE_RATE
    act = []
    for ivs in ref.values():
        a = np.zeros(n_frames)
        for s, e in ivs:
            a[(t >= s) & (t < e)] = 1
        if a.sum() * FRAME / SAMPLE_RATE >= min_ref_s:
            act.append(a)
    return np.array(act).reshape(len(act), n_frames)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--session", default="20260924-5")
    p.add_argument("--tracks", nargs="+", default=["D1", "R1"])
    p.add_argument("--max-minutes", type=float, default=5.0)
    p.add_argument("--win", type=float, default=2.0)
    p.add_argument("--hop", type=float, default=1.0)
    p.add_argument("--wiener", type=float, default=None, help="Wiener gain floor before SepFormer (default: none)")
    p.add_argument("--min-ref-s", type=float, default=0.2)
    p.add_argument("--no-overlap-mode", action="store_true", help="skip the mode=overlap comparison")
    args = p.parse_args()

    rows = []
    for track in args.tracks:
        starts, mix, outputs = separated_windows(args.session, track, args.win, args.hop, wiener=args.wiener,
                                                 max_minutes=args.max_minutes)
        ref = load_reference(track, args.session)
        n_frames = mix.shape[1] // FRAME
        vm = vad_mask(load_vad(args.session, track), int((starts[-1] + args.win) * SAMPLE_RATE) + 1)
        acts = [ref_activity(ref, t, n_frames, args.min_ref_s) for t in starts]
        n_ref = np.array([len(a) for a in acts])
        target = np.minimum(np.maximum(n_ref, 1), 2)
        lv = levels_db(outputs)
        print(f"\n{args.session} {track}: {len(starts)} windows of {args.win:g} s (hop {args.hop:g} s); "
              f"reference speakers per window 1/2/3+: "
              f"{(n_ref <= 1).mean():.1%} / {(n_ref == 2).mean():.1%} / {(n_ref >= 3).mean():.1%}")

        # 2. separation quality (independent of the drop threshold)
        sc = []
        for w, a in enumerate(acts):
            if len(a) < 2:
                continue
            a0 = int(round(starts[w] * SAMPLE_RATE))
            inside = vm[a0: a0 + n_frames * FRAME][::FRAME][:n_frames]
            usable = [k for k in range(len(a)) if a[k][inside].std() > 0]
            if not usable or inside.sum() < 10:
                continue
            e_out = [env_db(o)[:n_frames][inside] for o in outputs[w]]
            e_in = env_db(mix[w])[:n_frames][inside]
            c = np.array([[corr(e, a[k][inside]) for k in usable] for e in e_out])
            r, k = linear_sum_assignment(-c)
            c_in = np.array([corr(e_in, a[j][inside]) for j in usable])
            sc.append((c[r, k].mean(), c_in[k].mean(), abs(corr(outputs[w, 0], outputs[w, 1]))))
        sc = np.array(sc).reshape(-1, 3)
        sep = dict(n_multi=int((n_ref >= 2).sum()), n_scored=len(sc),
                   act_out=sc[:, 0].mean() if len(sc) else np.nan, act_in=sc[:, 1].mean() if len(sc) else np.nan,
                   gain=(sc[:, 0] - sc[:, 1]).mean() if len(sc) else np.nan, xcorr=sc[:, 2].mean() if len(sc) else np.nan)
        print(f"  separation (windows with 2+ speakers, {sep['n_scored']}/{sep['n_multi']} scorable): "
              f"act_out {sep['act_out']:.3f}  act_in {sep['act_in']:.3f}  gain {sep['gain']:+.3f}  xcorr {sep['xcorr']:.3f}")

        # 1. segment count per drop threshold
        modes = {"all": None}
        if not args.no_overlap_mode:
            modes["overlap"] = overlap_windows(args.session, track, starts, args.win, len(vm))
            print(f"  overlap detector marks {modes['overlap'].mean():.1%} of the windows "
                  f"(SepFormer only needed there in mode=overlap)")
        print("  mode     drop_dB   acc   keep1|1  keep2|2+")
        for mode, mark in modes.items():
            for th in THRESHOLDS:
                k = keep_outputs(lv, th, mark)
                row = dict(time=datetime.now().isoformat(timespec="seconds"), session=args.session, track=track,
                           max_minutes=args.max_minutes, win_s=args.win, hop_s=args.hop,
                           wiener=args.wiener or "none", mode=mode, drop_db=th, n_windows=len(starts),
                           acc=(k == target).mean(), keep1_given1=(k[target == 1] == 1).mean(),
                           keep2_given2=(k[target == 2] == 2).mean(), **sep)
                rows.append(row)
                print(f"  {mode:8s} {th:6d}   {row['acc']:.3f}  {row['keep1_given1']:.3f}    {row['keep2_given2']:.3f}")

    out = RESULTS_DIR / "sepwin_scores.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, mode="a", header=not out.is_file(), index=False, float_format="%.3f")
    print(f"\nAppended {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
