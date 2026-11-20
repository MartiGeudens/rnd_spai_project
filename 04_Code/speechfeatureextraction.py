"""Batched MFCC extraction for separated 2-second segment WAV files.

The input is a folder containing segments.csv and the WAV files named in that
CSV.  Processing is two-pass: the first pass calculates recording-level CMVN
statistics, and the second pass yields normalised features one bounded batch at
a time.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16000
FRAME_LENGTH_MS = 20
FRAME_SHIFT_MS = 10
DEFAULT_BATCH_SIZE = 16


@dataclass
class SegmentFeatures:
    file: str
    start: float
    end: float
    window: int
    out: int
    level_db: float
    rel_db: float
    features: np.ndarray
    frame_times: np.ndarray


def pre_emphasis(signal: np.ndarray, coefficient: float = 0.97) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    if signal.size == 0:
        return signal
    return np.append(signal[0], signal[1:] - coefficient * signal[:-1])


def frame_and_window(signal: np.ndarray) -> np.ndarray:
    """Split a signal into 20 ms frames with a 10 ms shift."""
    frame_length = int(round(FRAME_LENGTH_MS / 1000 * SAMPLE_RATE))
    frame_step = int(round(FRAME_SHIFT_MS / 1000 * SAMPLE_RATE))
    signal_length = len(signal)

    if signal_length == 0:
        return np.zeros((0, frame_length), dtype=np.float32)

    num_frames = 1 + max(0, int(np.ceil((signal_length - frame_length) / frame_step)))
    padded_length = (num_frames - 1) * frame_step + frame_length
    padded = np.pad(np.asarray(signal, dtype=np.float32),
                    (0, max(0, padded_length - signal_length)))

    starts = np.arange(num_frames) * frame_step
    indices = starts[:, None] + np.arange(frame_length)[None, :]
    frames = padded[indices]

    n = np.arange(frame_length)
    hamming = 0.53836 - (1 - 0.53836) * np.cos(2 * np.pi * n / frame_length)
    return (frames * hamming).astype(np.float32)


def raw_mfcc(signal: np.ndarray, num_ceps: int = 12,
             num_filters: int = 40, fft_size: int = 512) -> np.ndarray:
    """Return MFCC frames without CMVN."""
    signal = np.asarray(signal, dtype=np.float32)
    frames = frame_and_window(pre_emphasis(signal))
    if len(frames) == 0:
        return np.zeros((0, num_ceps), dtype=np.float32)

    magnitudes = np.absolute(np.fft.rfft(frames, fft_size))
    power = (1.0 / fft_size) * (magnitudes ** 2)

    def hz_to_mel(hz: float) -> float:
        return 2595 * np.log10(1 + hz / 700)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700 * (10 ** (mel / 2595) - 1)

    low_mel = hz_to_mel(0)
    high_mel = hz_to_mel(SAMPLE_RATE / 2)
    mel_points = np.linspace(low_mel, high_mel, num_filters + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((fft_size + 1) * hz_points / SAMPLE_RATE).astype(int)

    filterbank = np.zeros((num_filters, fft_size // 2 + 1), dtype=np.float32)
    for m in range(1, num_filters + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, centre):
            filterbank[m - 1, k] = (k - left) / max(centre - left, 1)
        for k in range(centre, right):
            filterbank[m - 1, k] = (right - k) / max(right - centre, 1)

    mel_spectrum = np.dot(power, filterbank.T)
    mel_spectrum = np.where(mel_spectrum == 0, np.finfo(np.float32).eps, mel_spectrum)
    log_spectrum = np.log10(mel_spectrum)

    num_frames, num_bands = log_spectrum.shape
    mfcc = np.zeros((num_frames, num_ceps), dtype=np.float32)
    for n in range(num_ceps):
        cosine = np.cos((np.pi / num_bands) * n * (np.arange(num_bands) + 0.5))
        mfcc[:, n] = log_spectrum @ cosine
    return mfcc


def mfcc_frame_times(n_frames: int, start_s: float = 0.0) -> np.ndarray:
    """Absolute centre time of every MFCC frame on the recording timeline."""
    frame_length = int(round(FRAME_LENGTH_MS / 1000 * SAMPLE_RATE))
    frame_step = int(round(FRAME_SHIFT_MS / 1000 * SAMPLE_RATE))
    return start_s + (np.arange(n_frames) * frame_step + frame_length / 2) / SAMPLE_RATE


def vad_frame_mask(n_frames: int, start_s: float, vad_intervals) -> np.ndarray:
    """Keep frames whose centres fall inside an oracle-VAD interval."""
    if vad_intervals is None:
        return np.ones(n_frames, dtype=bool)

    frame_times = mfcc_frame_times(n_frames, start_s=start_s)
    mask = np.zeros(n_frames, dtype=bool)
    for vad_start, vad_end in vad_intervals:
        mask |= (frame_times >= vad_start) & (frame_times < vad_end)
    return mask


def load_segment_csv(segment_dir) -> tuple[Path, "pandas.DataFrame"]:
    """Load segments.csv and validate every referenced WAV file."""
    import pandas as pd

    segment_dir = Path(segment_dir)
    csv_path = segment_dir / "segments.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    frame = pd.read_csv(csv_path)
    required = {"file", "start", "end", "window", "out"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    for _, row in frame.iterrows():
        wav_path = segment_dir / str(row["file"])
        if not wav_path.is_file():
            raise FileNotFoundError(wav_path)
    return segment_dir, frame


def iter_segment_feature_batches(segment_dir, vad_intervals=None,
                                 num_ceps: int = 12, batch_size: int = DEFAULT_BATCH_SIZE,
                                 normalize=None) :
    """Yield bounded batches of raw or recording-normalised segment features."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    import soundfile as sf

    segment_dir, frame = load_segment_csv(segment_dir)
    rows = list(frame.itertuples(index=False))
    for first in range(0, len(rows), batch_size):
        batch = []
        for row in rows[first:first + batch_size]:
            signal, sample_rate = sf.read(
                segment_dir / row.file, dtype="float32", always_2d=False)
            if sample_rate != SAMPLE_RATE:
                raise ValueError(
                    f"{row.file}: sample rate {sample_rate} Hz, "
                    f"expected {SAMPLE_RATE} Hz")
            if signal.ndim != 1:
                raise ValueError(f"{row.file}: expected mono audio")

            raw = raw_mfcc(signal, num_ceps=num_ceps)
            start = float(row.start)
            mask = vad_frame_mask(len(raw), start, vad_intervals)
            values = raw[mask]
            frame_times = mfcc_frame_times(len(raw), start_s=start)[mask]

            if normalize is not None:
                mean, std = normalize
                values = ((values - mean) / std).astype(np.float32)

            batch.append(SegmentFeatures(
                file=str(row.file),
                start=start,
                end=float(row.end),
                window=int(row.window),
                out=int(row.out),
                level_db=float(getattr(row, "level_db", 0.0)),
                rel_db=float(getattr(row, "rel_db", 0.0)),
                features=values,
                frame_times=frame_times,
            ))
        yield batch


def compute_recording_cmvn(segment_dir, vad_intervals=None,
                           num_ceps: int = 12,
                           batch_size: int = DEFAULT_BATCH_SIZE):
    """Calculate mean and standard deviation over all oracle-VAD speech frames."""
    sum_values = np.zeros(num_ceps, dtype=np.float64)
    sum_squares = np.zeros(num_ceps, dtype=np.float64)
    frame_count = 0

    for batch in iter_segment_feature_batches(
            segment_dir, vad_intervals, num_ceps, batch_size, normalize=None):
        for segment in batch:
            values = np.asarray(segment.features, dtype=np.float64)
            if values.size:
                sum_values += values.sum(axis=0)
                sum_squares += np.square(values).sum(axis=0)
                frame_count += len(values)

    if frame_count == 0:
        raise ValueError("No MFCC frames fall inside the supplied oracle VAD")

    mean = sum_values / frame_count
    variance = np.maximum(
        sum_squares / frame_count - mean * mean,
        0.0,
    )
    std = np.sqrt(variance) + 1e-8
    return mean.astype(np.float32), std.astype(np.float32)


def process_segment_csv(segment_dir, vad_intervals=None,
                        num_ceps: int = 12,
                        batch_size: int = DEFAULT_BATCH_SIZE,
                        cmvn: bool = True):
    """Yield recording-normalised feature batches for a segment folder."""
    normalize = None
    if cmvn:
        normalize = compute_recording_cmvn(
            segment_dir, vad_intervals, num_ceps, batch_size)

    yield from iter_segment_feature_batches(
        segment_dir, vad_intervals, num_ceps, batch_size, normalize)


def save_segment_features(segment_dir, out_dir, vad_intervals=None,
                          num_ceps: int = 12,
                          batch_size: int = DEFAULT_BATCH_SIZE,
                          cmvn: bool = True) -> Path:
    """Save one `.npy` feature array per segment and a metadata CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    metadata = []
    segment_index = 0
    for batch in process_segment_csv(
            segment_dir, vad_intervals, num_ceps, batch_size, cmvn):
        for segment in batch:
            feature_name = f"feature_{segment_index:06d}.npy"
            np.save(out_dir / feature_name, segment.features)
            metadata.append({
                "file": segment.file,
                "feature_file": feature_name,
                "start": segment.start,
                "end": segment.end,
                "window": segment.window,
                "out": segment.out,
                "level_db": segment.level_db,
                "rel_db": segment.rel_db,
                "frame_count": len(segment.features),
            })
            segment_index += 1

    csv_path = out_dir / "segment_features.csv"
    pd.DataFrame(metadata).to_csv(csv_path, index=False)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract batched MFCC features from separated segment WAVs")
    parser.add_argument("segment_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-ceps", type=int, default=12)
    parser.add_argument("--vad-json", type=Path,
                        help="JSON list [[start_s, end_s], ...]")
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()

    vad_intervals = None
    if args.vad_json:
        vad_intervals = [tuple(interval)
                         for interval in json.loads(args.vad_json.read_text())]

    csv_path = save_segment_features(
        args.segment_dir,
        args.out,
        vad_intervals,
        args.num_ceps,
        args.batch_size,
        cmvn=not args.raw,
    )
    print(csv_path)


if __name__ == "__main__":
    main()
