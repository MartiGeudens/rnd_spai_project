"""Does filtering BEFORE SepFormer help the separation? (B1: Wiener / high-pass, then SepFormer)

Pre-filters (all on the 16 kHz track audio, allowed input only):
  none           raw audio
  wiener0.3      mild VAD-controlled Wiener filter, gain floor 0.3 (the pipeline's B1 setting)
  wiener0.1      strong Wiener filter, gain floor 0.1
  hp100          4th-order Butterworth high-pass at 100 Hz (rumble, footsteps; R1 has ~3x more)
  hp100+wiener0.3

Models: speechbrain/sepformer-wsj03mix (3 outputs, 8 kHz) and speechbrain/sepformer-whamr16k (2 outputs).

Test excerpts: 6 s windows around the longest stretches with >= 3 reference speakers at once in the
tune sessions. The labels only PICK the excerpts and SCORE the result; the model sees audio only.
No close-talk audio is used (not even for scoring).

Score (no clean references available, so label-based):
  For every output, its frame energy envelope (dB, 50 ms frames) is correlated with the 0/1
  activity of every reference speaker in the excerpt. Outputs are matched 1-to-1 to speakers
  with the Hungarian algorithm (maximum total correlation).
  act_out  mean matched correlation of the outputs        (higher = each output follows one speaker)
  act_in   the same correlation for the unseparated input  (baseline: no separation)
  gain     act_out - act_in                                (> 0: separation helps)
  xcorr    mean |correlation| between the output waveforms (lower = outputs more different)

    ../.venv/Scripts/python.exe scripts/sepformer_prefilter_test.py --n 6
Writes results/sepformer_prefilter.csv and, for the first excerpt, the WAVs to
outputs/sepformer_prefilter/ (to listen to).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diarization.audio import SAMPLE_RATE, load_audio, load_enhanced, load_vad  # noqa: E402
from sepformer_separation import SepformerSeparator                      # noqa: E402
from src.config import DATA_CACHE_DIR, OUTPUTS_DIR, RESULTS_DIR, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference                                 # noqa: E402

MODELS = ("speechbrain/sepformer-wsj03mix", "speechbrain/sepformer-whamr16k")
FILTERS = ("none", "wiener0.3", "wiener0.1", "hp100", "hp100+wiener0.3")
FRAME = int(0.05 * SAMPLE_RATE)


def stretches(ref: dict, k: int = 3, min_s: float = 1.0) -> list[tuple[float, float]]:
    """Intervals where at least k reference speakers talk at once, longest first."""
    ev = sorted([(a, 1) for v in ref.values() for a, _ in v] + [(b, -1) for v in ref.values() for _, b in v],
                key=lambda x: (x[0], x[1]))
    n, out, start = 0, [], None
    for t, d in ev:
        n += d
        if n >= k and start is None:
            start = t
        elif n < k and start is not None:
            if t - start >= min_s:
                out.append((start, t))
            start = None
    return sorted(out, key=lambda x: x[0] - x[1])


def highpass(x: np.ndarray, fc: float = 100.0) -> np.ndarray:
    sos = butter(4, fc, btype="highpass", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


_hp_wiener: dict = {}      # (session, track) -> high-passed + Wiener-filtered recording (memory only)


def prefilter(name: str, session: str, track: str, raw: np.ndarray, i0: int, i1: int) -> np.ndarray:
    if name == "none":
        return raw[i0:i1]
    if name == "hp100":
        pad = SAMPLE_RATE                     # filter a bit more than the excerpt: no edge effects
        a, b = max(0, i0 - pad), min(len(raw), i1 + pad)
        return highpass(raw[a:b])[i0 - a: i0 - a + (i1 - i0)]
    if name == "hp100+wiener0.3":
        # the Wiener filter estimates noise over the whole recording, so filter the whole recording
        if (session, track) not in _hp_wiener:
            from wiener_filter import adaptive_wiener_filter
            enh, _ = adaptive_wiener_filter(highpass(raw), SAMPLE_RATE, load_vad(session, track), minimum_gain=0.3)
            _hp_wiener.clear()                # keep one recording in memory (RAM)
            _hp_wiener[(session, track)] = enh.astype(np.float32)
        return _hp_wiener[(session, track)][i0:i1]
    return load_enhanced(session, track, float(name[len("wiener"):]))[i0:i1]


def envelope_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // FRAME
    e = (x[: n * FRAME].reshape(n, FRAME) ** 2).mean(1)
    return 10 * np.log10(e + 1e-10)


def activity(ref: dict, t0: float, n: int) -> tuple[list[str], np.ndarray]:
    t = t0 + (np.arange(n) + 0.5) * FRAME / SAMPLE_RATE
    spk, act = [], []
    for s, ivs in sorted(ref.items()):
        a = np.zeros(n)
        for b, e in ivs:
            a[(t >= b) & (t < e)] = 1
        if a.sum() * FRAME / SAMPLE_RATE >= 0.5:                     # speaks >= 0.5 s in the excerpt
            spk.append(s)
            act.append(a)
    return spk, np.array(act)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def score(mix: np.ndarray, est: np.ndarray, act: np.ndarray) -> dict:
    env = [envelope_db(s) for s in est]
    n = min(len(env[0]), act.shape[1])
    c = np.array([[corr(e[:n], a[:n]) for a in act] for e in env])  # outputs x speakers
    r, k = linear_sum_assignment(-c)
    env_in = envelope_db(mix)[:n]
    c_in = np.array([corr(env_in, a[:n]) for a in act])
    x = [abs(corr(est[i], est[j])) for i in range(len(est)) for j in range(i + 1, len(est))]
    return {"act_out": c[r, k].mean(), "act_in": c_in[k].mean(), "gain": c[r, k].mean() - c_in[k].mean(),
            "xcorr": float(np.mean(x))}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=6, help="number of test excerpts per track")
    p.add_argument("--dur", type=float, default=6.0)
    p.add_argument("--tracks", nargs="+", default=["D1", "R1"])
    args = p.parse_args()

    seps = {m: SepformerSeparator(m, savedir=str(DATA_CACHE_DIR / "pretrained_models")) for m in MODELS}
    rows, wav_dir = [], OUTPUTS_DIR / "sepformer_prefilter"
    for track in args.tracks:
        refs = {s: load_reference(track, s) for s in TUNE_SESSIONS}
        cand = sorted(((a, b, s) for s in TUNE_SESSIONS for a, b in stretches(refs[s])), key=lambda x: x[0] - x[1])
        for ex, (a, b, session) in enumerate(sorted(cand[: args.n], key=lambda x: x[2])):
            t0 = max(0.0, (a + b) / 2 - args.dur / 2)
            raw = load_audio(session, track)
            i0, i1 = int(t0 * SAMPLE_RATE), int((t0 + args.dur) * SAMPLE_RATE)
            spk, act = activity(refs[session], t0, (i1 - i0) // FRAME)
            for f in FILTERS:
                mix = prefilter(f, session, track, raw, i0, i1)
                for m, sep in seps.items():
                    est = sep.separate(mix, SAMPLE_RATE)
                    row = {"track": track, "session": session, "start": round(t0, 2), "n_spk": len(spk),
                           "filter": f, "model": m.split("/")[-1], "n_out": len(est), **score(mix, est, act)}
                    rows.append(row)
                    print(" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row.values()), flush=True)
                    if ex == 0:
                        d = wav_dir / f"{session}_{track}_{t0:.1f}"
                        d.mkdir(parents=True, exist_ok=True)
                        sf.write(d / f"input_{f}.wav", mix, SAMPLE_RATE)
                        for k, s in enumerate(est):
                            sf.write(d / f"{m.split('/')[-1]}_{f}_src{k}.wav", s, SAMPLE_RATE)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sepformer_prefilter.csv", index=False, float_format="%.3f")
    summary = df.groupby(["model", "track", "filter"])[["act_out", "act_in", "gain", "xcorr"]].mean()
    print("\nMean over excerpts:\n" + summary.round(3).to_string())


if __name__ == "__main__":
    main()
