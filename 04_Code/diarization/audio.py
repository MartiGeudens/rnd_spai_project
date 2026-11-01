"""Pipeline input: the track's audio at 16 kHz (cached) and the oracle VAD.

Allowed input only: the D1 or R1 audio and the oracle VAD (union of all TextGrid tiers,
no speaker identity). The 16 kHz copies are cached for the dev set only, in
04_Code/data/cache16k/<session>_<track>.wav (the full dataset is never converted).
Wiener-filtered versions (B1) are cached the same way in 04_Code/data/wiener16k/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.analysis_utils import (find_file, read_lab, read_textgrid, recording_id, session_dir,
                                speaker_intervals, union)
from src.config import ANALYSIS_DIR, DATA_CACHE_DIR, DATASET_ROOT, DEV_SESSIONS

SAMPLE_RATE = 16000
CACHE_DIR = DATA_CACHE_DIR / "cache16k"
WIENER_DIR = DATA_CACHE_DIR / "wiener16k"


def cache_path(session: str, track: str) -> Path:
    return CACHE_DIR / f"{recording_id(session, track)}.wav"


def load_audio(session: str, track: str, data_root=DATASET_ROOT, max_minutes: float | None = None) -> np.ndarray:
    """Mono float32 audio at 16 kHz. Dev-set recordings are cached after the first read."""
    path = cache_path(session, track)
    if not path.is_file():
        wav = find_file(session_dir(data_root, session), track, ".wav")
        if wav is None:
            raise FileNotFoundError(f"No {track} WAV for session {session}")
        audio, fs = sf.read(wav, dtype="float32", always_2d=False)
        if audio.ndim != 1:
            raise ValueError(f"{wav}: expected mono audio, got shape {audio.shape}")
        if fs != SAMPLE_RATE:
            g = np.gcd(fs, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // g, fs // g).astype(np.float32)
        if session not in DEV_SESSIONS:                  # never cache converted copies beyond the dev set
            return audio[: int(max_minutes * 60 * SAMPLE_RATE)] if max_minutes else audio
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
    if max_minutes:
        audio, _ = sf.read(path, dtype="float32", frames=int(max_minutes * 60 * SAMPLE_RATE))
    else:
        audio, _ = sf.read(path, dtype="float32")
    return audio


def load_vad(session: str, track: str, data_root=DATASET_ROOT) -> list[tuple[float, float]]:
    """Oracle VAD of the track: union of the speech of all TextGrid tiers (identities dropped).

    Uses the replica outputs/dataset_analysis/vad/<track>/<session>.lab when it exists
    (built by scripts/dataset_analysis/reference.py), otherwise the track's own TextGrid.
    """
    lab = ANALYSIS_DIR / "vad" / track / f"{session}.lab"
    if lab.is_file():
        return read_lab(lab)
    tg = find_file(session_dir(data_root, session), track, ".TextGrid")
    return union(speaker_intervals(read_textgrid(tg)))


def load_enhanced(session: str, track: str, min_gain: float, max_minutes: float | None = None) -> np.ndarray:
    """16 kHz audio after the VAD-controlled Wiener filter (wiener_filter.py), noise PSD from the
    oracle-VAD pauses. Computed on the whole recording and cached for dev sessions; `min_gain` is the
    gain floor (higher = milder). Needs ~3 GB RAM per recording while filtering."""
    from wiener_filter import adaptive_wiener_filter

    path = WIENER_DIR / f"{recording_id(session, track)}_g{min_gain:g}.wav"
    if not path.is_file():
        audio = load_audio(session, track)
        enhanced, _ = adaptive_wiener_filter(audio, SAMPLE_RATE, load_vad(session, track), minimum_gain=min_gain)
        if session not in DEV_SESSIONS:
            return enhanced[: int(max_minutes * 60 * SAMPLE_RATE)] if max_minutes else enhanced
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, enhanced, SAMPLE_RATE, subtype="PCM_16")   # filter output peaks at <= 1
    frames = int(max_minutes * 60 * SAMPLE_RATE) if max_minutes else -1
    audio, _ = sf.read(path, dtype="float32", frames=frames)
    return audio
