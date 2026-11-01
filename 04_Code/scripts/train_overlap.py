"""Train the overlap detector (diarization/overlap.py) on the tune split, D1 and R1 together.

Saves outputs/models/overlap/loso_<session>.joblib (trained without that tune session) and
all_tune.joblib (all tune sessions, used for hold-out and other sessions), then prints frame-level
precision / recall / F1 of the detections: leave-one-out on tune, all_tune on hold-out.
Labels: frames with >= 2 reference speakers. Only VAD frames are used.

Usage (from 04_Code/):
    python scripts/train_overlap.py
    python scripts/train_overlap.py --threshold 0.4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 04_Code/
from diarization.audio import load_audio, load_vad  # noqa: E402
from diarization.features import frame_mask  # noqa: E402
from diarization.overlap import (detect, detector_features, posterior, reference_overlap,  # noqa: E402
                                 save_model, train)
from src.analysis_utils import setup_console  # noqa: E402
from src.config import HOLDOUT_SESSIONS, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsample", type=int, default=4, help="Use every N-th speech frame for training")
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for the printed scores")
    return p.parse_args()


def load(session, track):
    vad = load_vad(session, track)
    x = detector_features(load_audio(session, track), vad)
    speech = frame_mask(vad, len(x))
    y = reference_overlap(load_reference(track, session), len(x))
    return x, y, speech


def prf(pred, y, speech):
    tp = (pred & y & speech).sum()
    p = tp / max(pred[speech].sum(), 1)
    r = tp / max(y[speech].sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    setup_console()
    args = parse_args()
    data = {(s, t): load(s, t) for s in TUNE_SESSIONS + HOLDOUT_SESSIONS for t in TRACK_DEVICES}

    def fit(sessions):
        xs, ys = [], []
        for s in sessions:
            for t in TRACK_DEVICES:
                x, y, speech = data[(s, t)]
                idx = np.flatnonzero(speech)[:: args.subsample]
                xs.append(x[idx])
                ys.append(y[idx])
        return train(np.vstack(xs), np.concatenate(ys))

    for name, sessions, evaluate in [(f"loso_{s}", [o for o in TUNE_SESSIONS if o != s], [s]) for s in TUNE_SESSIONS] \
            + [("all_tune", list(TUNE_SESSIONS), list(HOLDOUT_SESSIONS))]:
        model = fit(sessions)
        save_model(model, name)
        for s in evaluate:
            for t in TRACK_DEVICES:
                x, y, speech = data[(s, t)]
                pred = detect(posterior(model, x, speech), speech, args.threshold)
                p, r, f = prf(pred, y, speech)
                print(f"{name:20} {t} {s}: overlap share {y[speech].mean():.2f}, detected {pred[speech].mean():.2f} | "
                      f"P {p:.2f} R {r:.2f} F1 {f:.2f}", flush=True)


if __name__ == "__main__":
    main()
