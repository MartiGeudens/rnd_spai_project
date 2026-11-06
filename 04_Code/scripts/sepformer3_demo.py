"""Input/output demo of the 3-speaker SepFormer (speechbrain/sepformer-wsj03mix, 8 kHz).

Takes one excerpt of a dev recording (D1 or R1, 16 kHz cache) and writes to
outputs/sepformer3_demo/<session>_<track>_<start>/:
  input.wav            the mixture (16 kHz)
  src0.wav .. src2.wav the 3 separated signals (16 kHz, RMS matched to the input)
  spectrograms.png     input and outputs side by side

Without --start, the excerpt is centred on the longest stretch where the reference has 3+
speakers at once. That uses the labels only to PICK a demo excerpt; the model itself gets
nothing but the array audio.

    ../.venv/Scripts/python.exe scripts/sepformer3_demo.py --session 20260924-5 --track D1
    ../.venv/Scripts/python.exe scripts/sepformer3_demo.py --session 20260924-5 --track R1 --start 120 --dur 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diarization.audio import SAMPLE_RATE, load_audio                     # noqa: E402
from sepformer_separation import SepformerSeparator                       # noqa: E402
from src.config import DATA_CACHE_DIR, OUTPUTS_DIR                          # noqa: E402
from src.evaluation import load_reference                                  # noqa: E402

MODEL = "speechbrain/sepformer-wsj03mix"


def longest_concurrent(ref: dict, k: int = 3) -> tuple[float, float]:
    """Longest interval where at least k reference speakers talk at once."""
    ev = sorted([(a, 1) for v in ref.values() for a, _ in v] + [(b, -1) for v in ref.values() for _, b in v],
                key=lambda x: (x[0], x[1]))
    n, best, start = 0, (0.0, 0.0), None
    for t, d in ev:
        n += d
        if n >= k and start is None:
            start = t
        elif n < k and start is not None:
            if t - start > best[1] - best[0]:
                best = (start, t)
            start = None
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--session", default="20260924-5")
    p.add_argument("--track", default="D1", choices=["D1", "R1"])
    p.add_argument("--start", type=float, help="excerpt start in s (default: around the longest 3-speaker stretch)")
    p.add_argument("--dur", type=float, default=6.0, help="excerpt length in s")
    args = p.parse_args()

    if args.start is None:
        a, b = longest_concurrent(load_reference(args.track, args.session), 3)
        print(f"Longest stretch with 3+ speakers: {a:.2f}-{b:.2f} s ({b - a:.2f} s)")
        args.start = max(0.0, (a + b) / 2 - args.dur / 2)

    audio = load_audio(args.session, args.track, max_minutes=(args.start + args.dur) / 60 + 0.1)
    i0, i1 = int(args.start * SAMPLE_RATE), int((args.start + args.dur) * SAMPLE_RATE)
    mix = audio[i0:i1]

    sep = SepformerSeparator(MODEL, savedir=str(DATA_CACHE_DIR / "pretrained_models"))
    est = sep.separate(mix, SAMPLE_RATE)                                  # (3, n) at 16 kHz
    print(f"Input  : {mix.shape[0]} samples, {SAMPLE_RATE} Hz, {args.dur:.1f} s (model runs at {sep.model_fs} Hz)")
    print(f"Output : {est.shape[0]} signals x {est.shape[1]} samples, {SAMPLE_RATE} Hz")

    out = OUTPUTS_DIR / "sepformer3_demo" / f"{args.session}_{args.track}_{args.start:.1f}"
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "input.wav", mix, SAMPLE_RATE)
    for k, s in enumerate(est):
        sf.write(out / f"src{k}.wav", s, SAMPLE_RATE)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sigs = [("input (mixture)", mix)] + [(f"src{k}", s) for k, s in enumerate(est)]
    fig, axes = plt.subplots(len(sigs), 1, figsize=(10, 2.2 * len(sigs)), sharex=True)
    for ax, (name, s) in zip(axes, sigs):
        ax.specgram(s, NFFT=512, Fs=SAMPLE_RATE, noverlap=384, cmap="magma", vmin=-130)
        ax.set_ylim(0, 4000)                       # the model works at 8 kHz: nothing above 4 kHz
        ax.set_ylabel("Hz")
        ax.set_title(name, loc="left", fontsize=9)
    axes[-1].set_xlabel(f"time in excerpt (s), starts at {args.start:.1f} s")
    fig.suptitle(f"SepFormer wsj03mix, {args.session} {args.track}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "spectrograms.png", dpi=120)
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
