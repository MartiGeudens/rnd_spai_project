"""B1 windowed speech separation: the whole recording, in short windows, through SepFormer.

Why short windows: the shorter the window, the fewer different speakers it holds. On the dev set
(D1) a 2 s window holds at most 2 speakers in 89 % of the windows with speech and at most 3 in 98 %
(1 s: 93 % / 99 %). sepformer-whamr16k has 2 outputs.

Steps per recording:
  1. windows of win_s seconds every hop_s seconds over the track (default 2 s / 1 s);
  2. samples outside the oracle VAD are set to 0; windows with less than min_speech_s speech are skipped;
  3. every window goes through speechbrain/sepformer-whamr16k (16 kHz, 2 outputs), in batches;
  4. the raw outputs (no rescaling) are cached per recording in data/sepwin16k/, so the choice of
     which outputs to keep can change without running SepFormer again.

Which outputs are kept (`segments()`):
  mode="all"      every speech window is separated; the weaker output is kept only when its level is
                  at most drop_db below the stronger one (otherwise the window holds one speaker and
                  the weak output is residue).
  mode="overlap"  comparison: only windows where the overlap detector (diarization/overlap.py) fires
                  for at least ov_min_s use the SepFormer outputs (with the same drop_db rule); all
                  other windows give the VAD-masked mixture as one segment.

Output for B2 (MFCC + clustering): a list of segments, one per kept output of each window, each an
independent piece of audio. The order of the 2 outputs is arbitrary per window (SepFormer has no
notion of speaker identity), so segments are NOT linked across windows: the clustering decides who is who.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.analysis_utils import recording_id
from src.config import DATA_CACHE_DIR, DEV_SESSIONS

from .audio import SAMPLE_RATE, load_audio, load_enhanced, load_vad

MODEL = "speechbrain/sepformer-whamr16k"
CACHE_DIR = DATA_CACHE_DIR / "sepwin16k"
_separator = None


@dataclass
class Segment:
    start: float            # window start (s)
    end: float              # window end (s)
    window: int             # window index
    out: int                # SepFormer output index (0/1), or -1 for the unseparated mixture
    level_db: float         # output level (dB, raw SepFormer scale)
    rel_db: float           # level relative to the stronger output of the same window (0 = strongest)
    signal: np.ndarray      # 16 kHz audio of the window (zeros outside the VAD)


def vad_mask(vad, n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, e in vad:
        m[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)] = True
    return m


def window_starts(n_samples: int, win_s: float, hop_s: float) -> np.ndarray:
    last = max(0.0, n_samples / SAMPLE_RATE - win_s)
    return np.round(np.arange(0.0, last + 1e-9, hop_s), 3)


def masked_windows(audio: np.ndarray, vad, win_s: float, hop_s: float, min_speech_s: float):
    """Starts (s) and (n, L) VAD-masked windows that hold at least min_speech_s speech."""
    L = int(round(win_s * SAMPLE_RATE))
    x = np.where(vad_mask(vad, len(audio)), audio, 0.0).astype(np.float32)
    keep_s, keep_w, m = [], [], vad_mask(vad, len(audio))
    for t in window_starts(len(audio), win_s, hop_s):
        a = int(round(t * SAMPLE_RATE))
        if m[a:a + L].sum() >= min_speech_s * SAMPLE_RATE:
            keep_s.append(t)
            keep_w.append(x[a:a + L])
    return np.array(keep_s), (np.stack(keep_w) if keep_w else np.zeros((0, L), np.float32))


def run_sepformer(chunks: np.ndarray, batch: int = 16) -> np.ndarray:
    """(n, L) mono 16 kHz -> (n, 2, L) raw SepFormer outputs."""
    global _separator
    import torch
    if _separator is None:
        from sepformer_separation import SepformerSeparator
        _separator = SepformerSeparator(MODEL, savedir=str(DATA_CACHE_DIR / "pretrained_models"))
    out = np.zeros((len(chunks), 2, chunks.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(chunks), batch):
            x = torch.from_numpy(chunks[i:i + batch]).to(_separator.device)
            est = _separator.model.separate_batch(x).cpu().numpy()          # (b, T, 2)
            T = min(est.shape[1], chunks.shape[1])
            out[i:i + batch, :, :T] = est[:, :T, :].transpose(0, 2, 1)
    return out


def separated_windows(session: str, track: str, win_s: float = 2.0, hop_s: float = 1.0,
                      min_speech_s: float = 0.2, wiener: float | None = None,
                      max_minutes: float | None = None, verbose: bool = True):
    """Starts (n,), VAD-masked mixtures (n, L) and raw SepFormer outputs (n, 2, L).

    Cached per recording and setting (dev sessions only); a run on the first N minutes stores those
    windows, and a later longer run only separates the windows that are still missing."""
    audio = load_enhanced(session, track, wiener) if wiener else load_audio(session, track)
    if max_minutes:
        audio = audio[: int(max_minutes * 60 * SAMPLE_RATE)]
    vad = load_vad(session, track)
    starts, mix = masked_windows(audio, vad, win_s, hop_s, min_speech_s)

    tag = f"w{wiener:g}" if wiener else "raw"
    path = CACHE_DIR / f"{recording_id(session, track)}_{tag}_win{win_s:g}_hop{hop_s:g}.npz"
    cached: dict[float, np.ndarray] = {}
    if path.is_file():
        with np.load(path) as z:
            cached = dict(zip(np.round(z["starts"], 3), z["outputs"].astype(np.float32) / 32767 * z["scale"]))
    todo = [i for i, t in enumerate(starts) if t not in cached]
    if todo:
        if verbose:
            print(f"  SepFormer: {len(todo)} windows of {win_s:g} s ({session} {track})", flush=True)
        for i, est in zip(todo, run_sepformer(mix[todo])):
            cached[starts[i]] = est
        if session in DEV_SESSIONS:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            all_s = np.array(sorted(cached))
            outs = np.stack([cached[t] for t in all_s])
            scale = float(np.abs(outs).max()) or 1.0
            np.savez(path, starts=all_s, scale=scale, outputs=np.round(outs / scale * 32767).astype(np.int16))
    outputs = np.stack([cached[t] for t in starts]) if len(starts) else np.zeros((0, 2, mix.shape[1]), np.float32)
    return starts, mix, outputs


def levels_db(outputs: np.ndarray) -> np.ndarray:
    """(n, 2) level of every output in dB (raw SepFormer scale)."""
    return 10 * np.log10((outputs.astype(np.float64) ** 2).mean(axis=2) + 1e-12)


def overlap_windows(session: str, track: str, starts: np.ndarray, win_s: float, n_samples: int,
                    threshold: float = 0.5, ov_min_s: float = 0.1) -> np.ndarray:
    """Boolean per window: the overlap detector finds at least ov_min_s overlap in it."""
    from . import overlap as ov
    from .features import HOP_S, frame_mask
    raw = load_audio(session, track)[:n_samples]
    vad = load_vad(session, track)
    x = ov.detector_features(raw, vad)
    speech = frame_mask(vad, len(x))
    mask = ov.detect(ov.posterior(ov.load_model(session), x, speech), speech, threshold)
    n = int(round(win_s / HOP_S))
    return np.array([mask[int(round(t / HOP_S)): int(round(t / HOP_S)) + n].sum() * HOP_S >= ov_min_s
                     for t in starts])


def keep_outputs(lv: np.ndarray, drop_db: float, separate: np.ndarray | None = None) -> np.ndarray:
    """Number of segments per window (1 or 2): 2 when the weaker output is within drop_db of the
    stronger one (and, if given, the window is marked for separation)."""
    rel = lv.min(axis=1) - lv.max(axis=1)
    n = np.where(rel >= -drop_db, 2, 1)
    return np.where(separate, n, 1) if separate is not None else n


def segments(session: str, track: str, mode: str = "all", drop_db: float = 15.0, win_s: float = 2.0,
             hop_s: float = 1.0, min_speech_s: float = 0.2, wiener: float | None = None,
             max_minutes: float | None = None) -> list[Segment]:
    """The separated segments of one recording, input for B2 (see module docstring)."""
    starts, mix, outputs = separated_windows(session, track, win_s, hop_s, min_speech_s, wiener, max_minutes)
    lv = levels_db(outputs)
    sep = None
    if mode == "overlap":
        sep = overlap_windows(session, track, starts, win_s, int((starts[-1] + win_s) * SAMPLE_RATE) if len(starts) else 0)
    elif mode != "all":
        raise ValueError(f"mode must be 'all' or 'overlap', not {mode!r}")
    n_keep = keep_outputs(lv, drop_db, sep)
    segs = []
    for w, t in enumerate(starts):
        if sep is not None and not sep[w]:
            lvl = float(10 * np.log10((mix[w].astype(np.float64) ** 2).mean() + 1e-12))
            segs.append(Segment(t, t + win_s, w, -1, lvl, 0.0, mix[w]))
            continue
        order = np.argsort(-lv[w])[: n_keep[w]]
        for k in order:
            segs.append(Segment(t, t + win_s, w, int(k), float(lv[w, k]), float(lv[w, k] - lv[w].max()),
                                outputs[w, k]))
    return segs


def export_wav(segs: list[Segment], out_dir) -> "Path":
    """One 16 kHz 16-bit mono WAV per segment + segments.csv (file, start, end, window, out, level_db,
    rel_db). Every WAV is peak-normalised to -1 dBFS (SepFormer's output scale is arbitrary; the
    original levels stay in the CSV). out=-1 means the unseparated (VAD-masked) mixture."""
    from pathlib import Path

    import pandas as pd
    import soundfile as sf

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in segs:
        name = f"w{s.window:05d}_{s.start:08.2f}_o{s.out}.wav".replace("o-1", "mix")
        peak = float(np.abs(s.signal).max()) or 1.0
        sf.write(out_dir / name, s.signal / peak * 10 ** (-1 / 20), SAMPLE_RATE, subtype="PCM_16")
        rows.append(dict(file=name, start=s.start, end=s.end, window=s.window, out=s.out,
                         level_db=round(s.level_db, 2), rel_db=round(s.rel_db, 2)))
    pd.DataFrame(rows).to_csv(out_dir / "segments.csv", index=False)
    return out_dir
