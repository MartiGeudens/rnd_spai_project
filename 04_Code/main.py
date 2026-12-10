"""
Offline batch pipeline for ESD-ON speaker diarization.

Pipeline:
    1. Load one complete D1 or R1 recording and resample it to 16 kHz.
    2. Load and validate Oracle VAD intervals.
    3. Detect overlap using the trained audio-only overlap detector.
    4. Apply adaptive Wiener filtering to the complete recording
       (gain floor --wiener-floor, default 0.3).
    5. Run SepFormer on all or a limited subset of detected overlap regions.
    6. Extract full-recording MFCCs in bounded frame batches with CMVN.
    7. Run BIC solo-speech segmentation, GMM scoring and clustering.
    8. Apply Hungarian overlap assignment.
    9. Apply Viterbi temporal tracking.
   10. Build and save the final diarization timeline.

Execution model:
    This is an offline batch pipeline. Each stage finishes before the next
    stage begins. Every stage works on the 16 kHz signal.

Saved B1 results:
    b1/ holds the detected overlap regions (overlap_regions.csv), the 16 kHz
    Wiener output (wiener16k.wav), the separated regions
    (separated_regions.npz) and the B1 settings (b1_settings.json).
    --reuse-b1 loads them instead of running overlap detection, Wiener
    filtering and SepFormer again, for example to compare B2 settings on
    exactly the same B1 output. Reuse is refused when the saved B1 settings
    or the Oracle VAD file differ from the current ones.

B2 settings:
    --bic-lambda, --ahc-method, --ahc-theta, --ahc-theta-mode, --k-min,
    --k-max and --stream-mode default to the module defaults: BIC lambda 2,
    average linkage, stop threshold set per recording (relative, theta -0.1),
    1-10 speakers, streams scored only. The first setting (lambda 1, readapt,
    absolute theta 0, 2-8 speakers, streams clustered) is still available
    through these options. --variant names the output folder b2/<variant>/,
    so results of several settings are kept side by side.

Evaluation set:
    --eval-root reads the evaluation-set layout instead of session folders:
    EAR1_Test_<track>_audio/<session>.wav and the oracle VAD table
    EAR1_Test_oracle_vad/<track>/oracle_vad.tsv (columns session_id, start_s,
    end_s). Each row of that table is one speech turn with the name removed,
    so rows overlap where people talk at the same time.

Overlap source:
    --overlap-source detector (default) finds the overlap regions with the
    trained overlap detector. --overlap-source vad takes them from the oracle
    VAD instead: wherever two or more VAD rows (evaluation table) or speaker
    tiers (TextGrid) are active at the same time. The speech regions are the
    union of the rows in both cases.

Smoke testing:
    --max-regions limits only the number of detected overlap regions sent to
    SepFormer. --max-region-duration clips only those selected regions.
    The Wiener filter still receives the complete Oracle VAD so that speech
    outside the smoke-test regions is not mistaken for noise.
    A trained overlap model and a track-specific UBM are required for a full
    run; train the overlap detector with scripts/train_overlap_trainset.py
    (default model), or with scripts/train_overlap.py for --overlap-model tune.

Examples:
    Full B1:
        python main.py --data-root "data/example" \
            --session "OneDrive_1_10-23-2026" \
            --track D1 --stop-after b1

    Short B1 smoke test:
        python main.py --data-root "data/example" \
            --session "OneDrive_1_10-23-2026" \
            --track D1 --max-regions 3 \
            --max-region-duration 3 \
            --stop-after b1

    Repeated quick test without Wiener filtering:
        python main.py --data-root "data/example" \
            --session "OneDrive_1_10-23-2026" \
            --track D1 --max-regions 2 \
            --max-region-duration 2 \
            --skip-wiener --stop-after b1

    Other B2 settings on the saved B1 results of an earlier run (here the
    first setting, with the fixed stop threshold theta = 0):
        python main.py --session 20260923-2 --track D1 --ubm ubm_512.pkl \
            --reuse-b1 --bic-lambda 1 --ahc-method readapt \
            --ahc-theta-mode absolute --ahc-theta 0 --k-min 2 --k-max 8 \
            --stream-mode cluster --variant first --stop-after b2

    The first overlap-detector models instead of the default one:
        python main.py --session 20260923-2 --track D1 --ubm ubm_512.pkl \
            --overlap-model tune
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.analysis_utils import (
    count_profile,
    find_file,
    merge,
    read_textgrid,
    session_dir,
    speaker_intervals,
    union,
)
from src.config import (
    DATASET_ROOT,
    OUTPUTS_DIR,
    TRACK_DEVICES,
    TUNE_SESSIONS,
)

from wiener_filter import adaptive_wiener_filter
from sepformer_separation import SepformerSeparator
from speechfeatureextraction import (
    DEFAULT_FRAME_BATCH_SIZE,
    SAMPLE_RATE,
    extract_recording_mfcc,
    resample_audio,
)

from ahc_clustering import (
    K_MAX,
    K_MIN,
    METHOD as AHC_METHOD,
    THETA as AHC_THETA,
    THETA_MODE as AHC_THETA_MODE,
    AhcClusterer,
)
from bic_segmentation import LAMBDA as BIC_LAMBDA
from bic_segmentation import BicSegmenter, solo_segments
from diarization import overlap as overlap_detector
from diarization.features import frame_mask
from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm
from overlap_assignment import assign_overlap_speakers
from speaker_candidates import (
    STREAM_MODE,
    CandidateSet,
    CandidateBuilder,
    extend_with_streams,
    stream_features,
    streams_from_regions,
)
from speaker_tracking import track_speakers_over_time
from timeline_builder import (
    build_speaker_timeline,
    write_timeline_text,
)


# =============================================================================
# Pipeline settings
# =============================================================================

WIENER_MIN_GAIN = 0.3   # gain floor of the team's tested B1 setting; 0.1 was found to hurt

SEPARATOR_MODEL = "speechbrain/sepformer-whamr16k"
SEPARATOR_OUTPUT_RATE = 16_000
SEPARATOR_CONTEXT_SECONDS = 0.5

# Saved B1 results (see the module docstring).
B1_SETTINGS_FILE = "b1_settings.json"
B1_REGIONS_FILE = "overlap_regions.csv"
B1_WIENER_FILE = "wiener16k.wav"
B1_SEPARATED_FILE = "separated_regions.npz"
B1_REUSE_KEYS = (
    "vad_sha1",
    "sample_rate",
    "skip_wiener",
    "wiener_floor",
    "overlap_source",
    "overlap_model",
    "overlap_threshold",
    "separator_model",
    "separator_context",
    "max_regions",
    "max_region_duration",
)
# Value of a reuse key in B1 results saved before that key existed.
B1_REUSE_DEFAULTS = {"overlap_model": "tune", "overlap_source": "detector"}

# Where the overlap regions come from: "detector" (the trained overlap detector) or "vad" (two or
# more oracle-VAD rows active at the same time).
OVERLAP_SOURCE = "detector"
OVERLAP_SOURCES = ("detector", "vad")

# Evaluation-set layout (--eval-root).
EVAL_AUDIO_FOLDER = "EAR1_Test_{track}_audio"
EVAL_VAD_FOLDER = "EAR1_Test_oracle_vad"
EVAL_VAD_FILE = "oracle_vad.tsv"

# Overlap-detector models: "trainset" (default) = one model trained on the training set
# (scripts/train_overlap_trainset.py); "tune" = the first models, per session (leave-one-out for
# a tune session, all_tune otherwise; scripts/train_overlap.py).
OVERLAP_MODEL = "trainset"
OVERLAP_MODEL_FILES = {"tune": None, "trainset": "trainset"}

MFCC_NUM_CEPS = 20
MFCC_BATCH_FRAMES = DEFAULT_FRAME_BATCH_SIZE

HUNGARIAN_MINIMUM_SCORE: float | None = None
HUNGARIAN_MINIMUM_MARGIN: float | None = None

VITERBI_SWITCH_PENALTY = 0.25
VITERBI_TEMPERATURE = 1.0
VITERBI_HINT_STRENGTH = 0.10


# =============================================================================
# Arguments
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Read command-line arguments."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATASET_ROOT,
        help=(
            "Dataset root. Default: EAR1_DATASET_ROOT "
            "or the value in src/config.py."
        ),
    )

    parser.add_argument(
        "--eval-root",
        type=Path,
        default=None,
        help=(
            "Evaluation-set folder (EAR1_Test_<track>_audio/<session>.wav and "
            "EAR1_Test_oracle_vad/<track>/oracle_vad.tsv). Replaces --data-root."
        ),
    )

    parser.add_argument(
        "--session",
        default=TUNE_SESSIONS[0],
        help="Session identifier, for example 20260908-1.",
    )

    parser.add_argument(
        "--track",
        choices=TRACK_DEVICES,
        default="R1",
        help="D1 for the fixed track or R1 for the moving track.",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS_DIR / "pipeline",
        help="Root directory for pipeline outputs.",
    )

    parser.add_argument(
        "--model",
        default=SEPARATOR_MODEL,
        choices=[
            "speechbrain/sepformer-wham",
            "speechbrain/sepformer-whamr",
            "speechbrain/sepformer-whamr16k",
            "speechbrain/sepformer-wsj03mix",
        ],
        help="SpeechBrain SepFormer checkpoint.",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="SepFormer device. Default: CUDA when available.",
    )

    parser.add_argument(
        "--separator-context",
        type=float,
        default=SEPARATOR_CONTEXT_SECONDS,
        help="Context around each separated region in seconds.",
    )

    parser.add_argument(
        "--mfcc-batch-size",
        "--mfcc-batch-frames",
        dest="mfcc_batch_frames",
        type=int,
        default=MFCC_BATCH_FRAMES,
        help="Number of recording frames processed per MFCC batch.",
    )

    parser.add_argument(
        "--num-ceps",
        type=int,
        default=MFCC_NUM_CEPS,
        help="Number of MFCC coefficients.",
    )

    parser.add_argument(
        "--ubm",
        type=Path,
        default=None,
        help="Track-specific diagonal GMM UBM file required for B2 scoring.",
    )

    parser.add_argument(
        "--overlap-source",
        choices=OVERLAP_SOURCES,
        default=OVERLAP_SOURCE,
        help=(
            "detector: overlap regions from the trained overlap detector; vad: wherever two "
            "or more oracle-VAD rows (or TextGrid speaker tiers) are active at once. "
            f"Default: {OVERLAP_SOURCE}."
        ),
    )

    parser.add_argument(
        "--overlap-model",
        choices=sorted(OVERLAP_MODEL_FILES),
        default=OVERLAP_MODEL,
        help=(
            "trainset: one detector trained on the training set; tune: the first detector "
            "models, trained on the tune sessions (leave-one-out for a tune session). "
            f"Default: {OVERLAP_MODEL}."
        ),
    )

    parser.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.5,
        help="Decision threshold for the trained audio-only overlap detector.",
    )

    parser.add_argument(
        "--wiener-floor",
        type=float,
        default=WIENER_MIN_GAIN,
        help=(
            "Minimum Wiener gain (gain floor) in [0, 1]; higher is milder. "
            f"Default: {WIENER_MIN_GAIN}."
        ),
    )

    parser.add_argument(
        "--save-wiener",
        action="store_true",
        help=(
            "Kept for compatibility: the 16 kHz Wiener output is now "
            f"always saved as b1/{B1_WIENER_FILE}."
        ),
    )

    parser.add_argument(
        "--reuse-b1",
        action="store_true",
        help=(
            "Load the saved B1 results (overlap regions, Wiener output, "
            "separated regions) instead of computing them again."
        ),
    )

    parser.add_argument(
        "--variant",
        default="default",
        help="Name of the B2 output folder b2/<variant>/ (letters, digits, _ . -).",
    )

    parser.add_argument(
        "--bic-lambda",
        type=float,
        default=BIC_LAMBDA,
        help=f"BIC penalty weight. Default: {BIC_LAMBDA}.",
    )

    parser.add_argument(
        "--ahc-method",
        choices=["readapt", "average"],
        default=AHC_METHOD,
        help=f"Clustering method. Default: {AHC_METHOD}.",
    )

    parser.add_argument(
        "--ahc-theta",
        type=float,
        default=AHC_THETA,
        help=(
            "Clustering stop threshold: a CLR value (--ahc-theta-mode absolute), or c in "
            "mean + c * spread of the recording's seed-pair CLRs (relative). "
            f"Default: {AHC_THETA}."
        ),
    )

    parser.add_argument(
        "--ahc-theta-mode",
        choices=["absolute", "relative"],
        default=AHC_THETA_MODE,
        help=(
            "absolute: --ahc-theta is the stop threshold on the merge CLR; relative: the threshold "
            "is set per recording from its seed-pair CLRs. "
            f"Default: {AHC_THETA_MODE}."
        ),
    )

    parser.add_argument(
        "--k-min",
        type=int,
        default=K_MIN,
        help=f"Fewest speakers the clustering may return. Default: {K_MIN}.",
    )

    parser.add_argument(
        "--k-max",
        type=int,
        default=K_MAX,
        help=f"Most speakers the clustering may return. Default: {K_MAX}.",
    )

    parser.add_argument(
        "--stream-mode",
        choices=["cluster", "score"],
        default=STREAM_MODE,
        help=(
            "cluster: separated streams join the GMM scoring and clustering; "
            "score: they are only scored against the final speaker models. "
            f"Default: {STREAM_MODE}."
        ),
    )

    parser.add_argument(
        "--skip-wiener",
        action="store_true",
        help=(
            "Skip Wiener filtering during a quick smoke test. "
            "The original audio is passed to SepFormer."
        ),
    )

    parser.add_argument(
        "--max-regions",
        type=int,
        default=None,
        help=(
            "Send only the first N detected overlap regions to SepFormer. "
            "The complete Oracle VAD is still used by the Wiener filter."
        ),
    )

    parser.add_argument(
        "--max-region-duration",
        type=float,
        default=None,
        help=(
            "Clip each selected SepFormer region to at most this many seconds. "
            "Only intended for smoke testing."
        ),
    )

    parser.add_argument(
        "--stop-after",
        choices=["b1", "features", "b2", "b3"],
        default="b3",
        help="Stop after the selected stage.",
    )

    return parser.parse_args()


# =============================================================================
# General helpers
# =============================================================================

def print_stage(title: str) -> None:
    """Print a consistent pipeline-stage heading."""

    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def select_processing_regions(
    intervals: list[tuple[float, float]],
    max_regions: int | None,
    max_region_duration: float | None,
) -> list[tuple[float, float]]:
    """
    Select a limited subset of regions for SepFormer smoke testing.

    Recording-clock timestamps are preserved.

    This function does not alter the full Oracle VAD list used by the
    Wiener filter.
    """
    if max_regions is not None and max_regions <= 0:
        raise ValueError("--max-regions must be greater than zero.")

    if (
        max_region_duration is not None
        and max_region_duration <= 0
    ):
        raise ValueError(
            "--max-region-duration must be greater than zero."
        )

    selected = list(intervals)

    if max_regions is not None:
        selected = selected[:max_regions]

    if max_region_duration is not None:
        selected = [
            (
                start_time,
                min(
                    end_time,
                    start_time + max_region_duration,
                ),
            )
            for start_time, end_time in selected
        ]

    return [
        (start_time, end_time)
        for start_time, end_time in selected
        if end_time > start_time
    ]


# =============================================================================
# Input and Oracle VAD
# =============================================================================

def load_vad_rows(
    vad_path: Path,
    session: str,
    recording_duration: float,
) -> list[tuple[float, float]]:
    """
    Oracle-VAD rows of one recording, clipped to the recording, not merged.

    Evaluation table (.tsv): the rows of this session, one per speech turn.
    TextGrid: the merged speech intervals of each speaker tier, names removed.
    Rows overlap where two or more people talk at the same time.
    """
    if not vad_path.is_file():
        raise FileNotFoundError(
            f"Oracle VAD file not found:\n{vad_path}"
        )

    if vad_path.suffix.lower() == ".tsv":
        rows = []
        with vad_path.open(encoding="utf-8", newline="") as input_file:
            for row in csv.DictReader(input_file, delimiter="\t"):
                if row["session_id"].strip() == session:
                    rows.append((float(row["start_s"]), float(row["end_s"])))
    else:
        rows = [
            interval
            for intervals in speaker_intervals(read_textgrid(vad_path)).values()
            for interval in intervals
        ]

    clipped = [
        (max(0.0, float(start)), min(recording_duration, float(end)))
        for start, end in rows
    ]
    return sorted(
        (start, end) for start, end in clipped if end > start
    )


def vad_overlap_regions(
    vad_rows: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Overlap regions from the oracle VAD: wherever two or more rows are active at once."""
    bounds, counts = count_profile(
        {index: [row] for index, row in enumerate(vad_rows)}
    )
    return merge(
        (float(bounds[i]), float(bounds[i + 1]))
        for i in range(len(counts))
        if counts[i] >= 2
    )


def load_oracle_vad(
    textgrid_path: Path,
    recording_duration: float,
    session: str | None = None,
) -> list[tuple[float, float]]:
    """
    Load Oracle VAD as the union of all speaker tiers (TextGrid) or of all
    rows of the session (evaluation table, .tsv; needs the session).

    Speaker identities are removed. Intervals are clipped to the recording.
    """
    if not textgrid_path.is_file():
        raise FileNotFoundError(
            f"Oracle VAD file not found:\n{textgrid_path}"
        )

    if textgrid_path.suffix.lower() == ".tsv":
        if session is None:
            raise ValueError("an oracle VAD table (.tsv) needs the session id")
        intervals = merge(
            load_vad_rows(textgrid_path, session, recording_duration)
        )
    else:
        intervals = union(
            speaker_intervals(
                read_textgrid(textgrid_path)
            )
        )

    validated: list[tuple[float, float]] = []

    for start_time, end_time in intervals:
        clipped_start = max(
            0.0,
            float(start_time),
        )

        clipped_end = min(
            recording_duration,
            float(end_time),
        )

        if clipped_end > clipped_start:
            validated.append(
                (clipped_start, clipped_end)
            )

    validated.sort(
        key=lambda interval: (
            interval[0],
            interval[1],
        )
    )

    if not validated:
        raise ValueError(
            f"No valid speech intervals were found in:\n{textgrid_path}"
        )

    return validated


def detect_overlap_regions(
    audio: np.ndarray,
    sample_rate: int,
    speech_intervals: list[tuple[float, float]],
    session: str,
    threshold: float,
    model_name: str = OVERLAP_MODEL,
) -> list[tuple[float, float]]:
    """Detect overlap from audio features, restricted to oracle-VAD speech frames."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--overlap-threshold must be between 0 and 1.")

    model = overlap_detector.load_model(session, OVERLAP_MODEL_FILES[model_name])
    audio16 = resample_audio(audio, sample_rate, SAMPLE_RATE)
    features = overlap_detector.detector_features(audio16, speech_intervals)
    speech_mask = frame_mask(speech_intervals, len(features))
    probabilities = overlap_detector.posterior(model, features, speech_mask)
    mask = overlap_detector.detect(
        probabilities,
        speech_mask,
        threshold=threshold,
    )
    return overlap_detector.mask_to_regions(mask)


def session_paths(
    data_root: Path,
    session: str,
    track: str,
    eval_root: Path | None = None,
) -> tuple[Path, Path]:
    """Audio file and Oracle VAD file (TextGrid, or the evaluation table) of one recording."""

    if eval_root is not None:
        audio_folder = eval_root / EVAL_AUDIO_FOLDER.format(track=track)
        audio_path = (
            find_file(audio_folder, session, ".wav")
            or audio_folder / f"{session}.wav"
        )
        return audio_path, eval_root / EVAL_VAD_FOLDER / track / EVAL_VAD_FILE

    folder = session_dir(
        data_root,
        session,
    )

    audio_path = (
        find_file(folder, track, ".wav")
        or folder / f"{track}.wav"
    )

    vad_path = (
        find_file(folder, track, ".TextGrid")
        or folder / f"{track}.TextGrid"
    )

    return audio_path, vad_path


def load_session_input(
    data_root: Path,
    session: str,
    track: str,
    eval_root: Path | None = None,
) -> tuple[
    np.ndarray,
    int,
    list[tuple[float, float]],
    Path,
    Path,
    int,
]:
    """Load one recording at 16 kHz and its corresponding Oracle VAD.

    Returns the 16 kHz audio, its sample rate, the Oracle VAD, both file
    paths and the sample rate of the original file.
    """

    audio_path, vad_path = session_paths(
        data_root,
        session,
        track,
        eval_root,
    )

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found:\n{audio_path}"
        )

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float32",
        always_2d=False,
    )

    audio = np.asarray(
        audio,
        dtype=np.float32,
    )

    if audio.ndim != 1:
        raise ValueError(
            f"Expected mono audio, received shape {audio.shape}."
        )

    if audio.size == 0:
        raise ValueError("The input recording is empty.")

    # Every stage works at 16 kHz: resample once here (48 kHz -> 16 kHz).
    original_sample_rate = int(sample_rate)
    audio = resample_audio(
        audio,
        original_sample_rate,
        SAMPLE_RATE,
    )
    sample_rate = SAMPLE_RATE

    recording_duration = audio.size / sample_rate

    vad_intervals = load_oracle_vad(
        textgrid_path=vad_path,
        recording_duration=recording_duration,
        session=session,
    )

    return (
        audio,
        sample_rate,
        vad_intervals,
        audio_path,
        vad_path,
        original_sample_rate,
    )


def print_pipeline_summary(
    session: str,
    track: str,
    audio_path: Path,
    vad_path: Path,
    sample_rate: int,
    audio: np.ndarray,
    speech_intervals: list[tuple[float, float]],
    processing_intervals: list[tuple[float, float]],
    original_sample_rate: int | None = None,
) -> None:
    """Print an input and smoke-test summary."""

    recording_duration = len(audio) / sample_rate

    speech_duration = sum(
        end_time - start_time
        for start_time, end_time in speech_intervals
    )

    selected_duration = sum(
        end_time - start_time
        for start_time, end_time in processing_intervals
    )

    print_stage("PIPELINE INPUT")

    print(f"Session:                {session}")
    print(f"Track:                  {track}")
    print(f"Audio:                  {audio_path}")
    print(f"Oracle VAD:             {vad_path}")
    if original_sample_rate is not None and original_sample_rate != sample_rate:
        print(f"Sample rate:            {original_sample_rate} Hz "
              f"(processed at {sample_rate} Hz)")
    else:
        print(f"Sample rate:            {sample_rate} Hz")
    print(f"Recording duration:     {recording_duration:.2f} s")
    print(f"Oracle speech regions:  {len(speech_intervals)}")
    print(f"Oracle speech duration: {speech_duration:.2f} s")
    print(
        f"Speech coverage:        "
        f"{100.0 * speech_duration / recording_duration:.2f}%"
    )
    print(f"SepFormer regions:      {len(processing_intervals)}")
    print(f"SepFormer duration:     {selected_duration:.2f} s")


# =============================================================================
# B1: Wiener filtering and SepFormer
# =============================================================================

def validate_separation_results(
    separation_results: list[dict],
) -> None:
    """Validate the B1-to-B2 interface."""

    for region_index, region in enumerate(
        separation_results
    ):
        required = {
            "start",
            "end",
            "fs",
            "sources",
        }

        missing = required.difference(region)

        if missing:
            raise RuntimeError(
                f"Region {region_index} is missing fields: "
                f"{sorted(missing)}"
            )

        if int(region["fs"]) != SEPARATOR_OUTPUT_RATE:
            raise RuntimeError(
                f"Region {region_index} has sample rate "
                f"{region['fs']} Hz instead of "
                f"{SEPARATOR_OUTPUT_RATE} Hz."
            )

        sources = np.asarray(region["sources"])

        if sources.ndim != 2:
            raise RuntimeError(
                f"Region {region_index} has shape "
                f"{sources.shape}; expected sources x samples."
            )

        if sources.shape[0] == 0 or sources.shape[1] == 0:
            raise RuntimeError(
                f"Region {region_index} contains empty output."
            )

        if not np.all(np.isfinite(sources)):
            raise RuntimeError(
                f"Region {region_index} contains invalid samples."
            )


def run_b1(
    audio: np.ndarray,
    sample_rate: int,
    full_speech_intervals: list[tuple[float, float]],
    separation_intervals: list[tuple[float, float]],
    separator_model: str,
    separator_device: str | None,
    separator_context: float,
    skip_wiener: bool = False,
    wiener_floor: float = WIENER_MIN_GAIN,
) -> dict[str, Any]:
    """
    Execute Block 1 as an offline batch.

    The full Oracle VAD is always used by the Wiener filter. A smaller subset
    may be supplied to SepFormer for smoke testing.
    """
    timings: dict[str, float] = {}

    print_stage("B1.1 ADAPTIVE WIENER FILTER")
    start = time.perf_counter()

    if skip_wiener:
        print("Wiener filtering skipped for this smoke test.")

        enhanced_audio = np.asarray(
            audio,
            dtype=np.float32,
        ).copy()

        wiener_debug = None
    else:
        print(f"Gain floor: {wiener_floor}")
        enhanced_audio, wiener_debug = adaptive_wiener_filter(
            audio=audio,
            sample_rate=sample_rate,
            speech_intervals=full_speech_intervals,
            minimum_gain=wiener_floor,
        )
        # float32, as saved in b1/: a later --reuse-b1 run then sees identical samples.
        enhanced_audio = np.asarray(enhanced_audio, dtype=np.float32)

        if enhanced_audio.shape != audio.shape:
            raise RuntimeError(
                "Wiener output shape does not match the input."
            )

        if not np.all(np.isfinite(enhanced_audio)):
            raise RuntimeError(
                "Wiener output contains invalid samples."
            )

        print(
            f"Speech frames: "
            f"{int(wiener_debug.speech_mask.sum())}"
        )
        print(
            f"Noise frames:  "
            f"{int((~wiener_debug.speech_mask).sum())}"
        )

    timings["wiener_s"] = round(time.perf_counter() - start, 2)

    print_stage("B1.2 SEPFORMER SEPARATION")
    start = time.perf_counter()

    print(f"Model:   {separator_model}")
    print(f"Regions: {len(separation_intervals)}")

    if not separation_intervals:
        print("No overlap regions detected; SepFormer is not needed.")
        timings["sepformer_s"] = 0.0
        return {
            "enhanced_audio": enhanced_audio,
            "wiener_debug": wiener_debug,
            "speech_intervals": full_speech_intervals,
            "separation_intervals": separation_intervals,
            "separation_results": [],
            "separator_sample_rate": SEPARATOR_OUTPUT_RATE,
            "timings": timings,
        }

    separator = SepformerSeparator(
        source=separator_model,
        savedir=str(
            OUTPUTS_DIR / "pretrained_models"
        ),
        device=separator_device,
    )

    print(f"Device:  {separator.device}")
    print(f"Model sample rate: {separator.model_fs} Hz")

    separation_results = separator.separate_regions(
        audio=enhanced_audio,
        fs=sample_rate,
        regions=separation_intervals,
        context=separator_context,
        out_fs=SEPARATOR_OUTPUT_RATE,
    )

    validate_separation_results(
        separation_results
    )

    number_of_streams = sum(
        np.asarray(region["sources"]).shape[0]
        for region in separation_results
    )

    print(f"Separated regions: {len(separation_results)}")
    print(f"Separated streams: {number_of_streams}")

    timings["sepformer_s"] = round(time.perf_counter() - start, 2)
    print(f"SepFormer time:    {timings['sepformer_s']:.1f} s")

    return {
        "enhanced_audio": enhanced_audio,
        "wiener_debug": wiener_debug,
        "speech_intervals": full_speech_intervals,
        "separation_intervals": separation_intervals,
        "separation_results": separation_results,
        "separator_sample_rate": SEPARATOR_OUTPUT_RATE,
        "timings": timings,
    }


# =============================================================================
# B1 separated-output archive
# =============================================================================

def save_sepformer_segments(
    separation_results: list[dict],
    segment_directory: Path,
) -> Path:
    """
    Save the separated waveforms and metadata for inspection or reuse.

    Output:
        segment_directory/
            segments.csv
            window_000000_out_00.wav
            window_000000_out_01.wav
            ...
    """
    segment_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata: list[dict[str, Any]] = []

    for window_index, region in enumerate(
        separation_results
    ):
        start_time = float(region["start"])
        end_time = float(region["end"])
        sample_rate = int(region["fs"])

        sources = np.asarray(
            region["sources"],
            dtype=np.float32,
        )

        rms_values = np.sqrt(
            np.mean(
                np.square(
                    sources,
                    dtype=np.float64,
                ),
                axis=1,
            )
            + 1e-12
        )

        strongest_rms = max(
            float(np.max(rms_values)),
            1e-12,
        )

        for output_index, source in enumerate(sources):
            source_rms = max(
                float(rms_values[output_index]),
                1e-12,
            )

            level_db = 20.0 * np.log10(
                source_rms
            )

            rel_db = 20.0 * np.log10(
                source_rms / strongest_rms
            )

            filename = (
                f"window_{window_index:06d}_"
                f"out_{output_index:02d}.wav"
            )

            sf.write(
                segment_directory / filename,
                source,
                sample_rate,
            )

            metadata.append(
                {
                    "file": filename,
                    "start": start_time,
                    "end": end_time,
                    "window": window_index,
                    "out": output_index,
                    "level_db": level_db,
                    "rel_db": rel_db,
                }
            )

    csv_path = segment_directory / "segments.csv"

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as output_file:
        field_names = [
            "file",
            "start",
            "end",
            "window",
            "out",
            "level_db",
            "rel_db",
        ]

        writer = csv.DictWriter(
            output_file,
            fieldnames=field_names,
        )

        writer.writeheader()
        writer.writerows(metadata)

    print(f"Segment manifest: {csv_path}")
    print(f"Segment WAVs:     {len(metadata)}")

    return csv_path


# =============================================================================
# B1 results on disk (--reuse-b1)
# =============================================================================

def file_sha1(path: Path) -> str:
    """SHA-1 of a file: identifies the exact Oracle VAD file a B1 result belongs to."""

    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def save_b1_results(
    b1_directory: Path,
    settings: dict[str, Any],
    overlap_intervals: list[tuple[float, float]],
    b1_result: dict[str, Any],
) -> Path:
    """
    Save everything B2 needs from B1, so B2 can run again without B1.

    Output:
        b1_directory/
            overlap_regions.csv      all detected overlap regions (start, end)
            wiener16k.wav            16 kHz Wiener output, float32
            separated_regions.npz    start, end, lengths, fs and the sources of
                                     every separated region, concatenated
            b1_settings.json         settings, counts and timings; written last,
                                     so it marks a complete set of files
    """
    b1_directory.mkdir(parents=True, exist_ok=True)

    with (b1_directory / B1_REGIONS_FILE).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["start", "end"])
        # repr() keeps the exact float values, so a reused run sees the same regions.
        writer.writerows(
            (repr(float(start_time)), repr(float(end_time)))
            for start_time, end_time in overlap_intervals
        )

    sf.write(
        b1_directory / B1_WIENER_FILE,
        np.asarray(b1_result["enhanced_audio"], dtype=np.float32),
        SAMPLE_RATE,
        subtype="FLOAT",
    )

    regions = b1_result["separation_results"]
    source_arrays = [
        np.asarray(region["sources"], dtype=np.float32)
        for region in regions
    ]
    source_counts = {array.shape[0] for array in source_arrays}
    if len(source_counts) > 1:
        raise RuntimeError(
            f"Separated regions have different numbers of sources: {sorted(source_counts)}"
        )

    np.savez(
        b1_directory / B1_SEPARATED_FILE,
        start=np.array([float(region["start"]) for region in regions], dtype=np.float64),
        end=np.array([float(region["end"]) for region in regions], dtype=np.float64),
        lengths=np.array([array.shape[1] for array in source_arrays], dtype=np.int64),
        fs=np.int64(SEPARATOR_OUTPUT_RATE),
        sources=(
            np.concatenate(source_arrays, axis=1)
            if source_arrays
            else np.zeros((0, 0), dtype=np.float32)
        ),
    )

    info = dict(
        settings,
        n_overlap_regions=len(overlap_intervals),
        overlap_seconds=round(
            sum(end_time - start_time for start_time, end_time in overlap_intervals),
            3,
        ),
        n_separated_regions=len(regions),
        n_sources=(source_arrays[0].shape[0] if source_arrays else 0),
        timings_s=b1_result.get("timings", {}),
        created=datetime.now().isoformat(timespec="seconds"),
    )

    settings_path = b1_directory / B1_SETTINGS_FILE
    settings_path.write_text(
        json.dumps(info, indent=2),
        encoding="utf-8",
    )

    print(f"B1 results saved: {b1_directory}")
    return settings_path


def load_b1_results(
    b1_directory: Path,
    expected: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[float, float]], dict[str, Any]]:
    """
    Load the files written by save_b1_results().

    Returns (saved settings, overlap regions, B1 result dictionary with the
    same keys run_b1() returns). Refuses files made with other settings.
    """
    settings_path = b1_directory / B1_SETTINGS_FILE

    if not settings_path.is_file():
        raise FileNotFoundError(
            f"No saved B1 results in {b1_directory}; "
            "run once without --reuse-b1 first."
        )

    saved = json.loads(settings_path.read_text(encoding="utf-8"))

    differences = [
        f"{key}: saved {saved.get(key, B1_REUSE_DEFAULTS.get(key))!r}, "
        f"requested {expected.get(key)!r}"
        for key in B1_REUSE_KEYS
        if saved.get(key, B1_REUSE_DEFAULTS.get(key)) != expected.get(key)
    ]

    if differences:
        raise ValueError(
            "The saved B1 results were made with other settings or another "
            "Oracle VAD file; run without --reuse-b1 to recompute them.\n  "
            + "\n  ".join(differences)
        )

    with (b1_directory / B1_REGIONS_FILE).open(
        encoding="utf-8",
        newline="",
    ) as input_file:
        overlap_intervals = [
            (float(row["start"]), float(row["end"]))
            for row in csv.DictReader(input_file)
        ]

    enhanced_audio, wiener_rate = sf.read(
        b1_directory / B1_WIENER_FILE,
        dtype="float32",
        always_2d=False,
    )

    if wiener_rate != SAMPLE_RATE:
        raise RuntimeError(
            f"{B1_WIENER_FILE} is at {wiener_rate} Hz, expected {SAMPLE_RATE} Hz."
        )

    with np.load(b1_directory / B1_SEPARATED_FILE, allow_pickle=False) as data:
        starts = data["start"]
        ends = data["end"]
        lengths = data["lengths"]
        sources = data["sources"]
        fs = int(data["fs"])

    offsets = np.concatenate([[0], np.cumsum(lengths)])
    separation_results = [
        {
            "start": float(starts[index]),
            "end": float(ends[index]),
            "fs": fs,
            "sources": sources[:, offsets[index]:offsets[index + 1]],
        }
        for index in range(len(starts))
    ]

    validate_separation_results(separation_results)

    if len(overlap_intervals) != saved.get("n_overlap_regions"):
        raise RuntimeError(f"{B1_REGIONS_FILE} does not match {B1_SETTINGS_FILE}.")

    b1_result = {
        "enhanced_audio": enhanced_audio,
        "wiener_debug": None,
        "speech_intervals": None,          # filled in by the caller
        "separation_intervals": [
            (region["start"], region["end"])
            for region in separation_results
        ],
        "separation_results": separation_results,
        "separator_sample_rate": fs,
        "timings": {},
    }

    print(f"Overlap regions:   {len(overlap_intervals)}")
    print(f"Separated regions: {len(separation_results)}")
    print(f"Saved on:          {saved.get('created')}")

    return saved, overlap_intervals, b1_result


# =============================================================================
# B2: full-recording MFCC, BIC, GMM and clustering
# =============================================================================

def run_b2(
    enhanced_audio: np.ndarray,
    sample_rate: int,
    speech_intervals: list[tuple[float, float]],
    overlap_intervals: list[tuple[float, float]],
    separation_results: list[dict],
    feature_directory: Path,
    num_ceps: int,
    batch_frames: int,
    ubm_path: Path | None,
    stop_after_features: bool = False,
    variant_directory: Path | None = None,
    bic_lambda: float = BIC_LAMBDA,
    ahc_method: str = AHC_METHOD,
    ahc_theta: float = AHC_THETA,
    k_min: int = K_MIN,
    k_max: int = K_MAX,
    stream_mode: str = STREAM_MODE,
    ahc_theta_mode: str = AHC_THETA_MODE,
) -> CandidateSet | None:
    """
    Extract one full-recording MFCC matrix, then run BIC, GMM clustering and
    candidate construction. Separated streams share the recording CMVN stats.

    The MFCC matrix goes to feature_directory; the BIC, GMM and clustering
    files of these settings go to variant_directory (default: the same folder).

    stream_mode "cluster": the streams join the GMM scoring and clustering.
    stream_mode "score":   the clustering uses solo speech only; the streams
                           are scored against the final speaker models.
    """
    if variant_directory is None:
        variant_directory = feature_directory
    if stream_mode not in ("cluster", "score"):
        raise ValueError(f"stream_mode must be 'cluster' or 'score', not {stream_mode!r}")
    timings: dict[str, float] = {}
    start = time.perf_counter()

    if num_ceps != MFCC_NUM_CEPS:
        raise ValueError(
            f"the configured UBM uses {MFCC_NUM_CEPS} coefficients; "
            f"--num-ceps must be {MFCC_NUM_CEPS}, not {num_ceps}"
        )
    if ubm_path is None and not stop_after_features:
        raise ValueError(
            "B2 GMM scoring requires a track-specific UBM; pass it with --ubm."
        )

    print_stage("B2.1 FULL-RECORDING MFCC EXTRACTION")

    audio16 = resample_audio(
        enhanced_audio,
        sample_rate,
        SAMPLE_RATE,
    )
    mfcc, stats = extract_recording_mfcc(
        audio16,
        num_ceps=num_ceps,
        batch_frames=batch_frames,
    )

    feature_directory.mkdir(parents=True, exist_ok=True)
    feature_path = feature_directory / "recording_mfcc.npy"
    np.save(feature_path, mfcc)
    mean, std = stats
    stats_path = feature_directory / "recording_mfcc_cmvn.json"
    stats_path.write_text(
        json.dumps(
            {
                "sample_rate": SAMPLE_RATE,
                "num_ceps": num_ceps,
                "frame_length_ms": 20,
                "frame_shift_ms": 10,
                "frame_count": len(mfcc),
                "cmvn_population": "all recording frames",
                "mean": mean.tolist(),
                "std": std.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Recording MFCCs: {feature_path}")
    timings["mfcc_s"] = round(time.perf_counter() - start, 2)

    if stop_after_features:
        return None

    print_stage("B2.2 BIC SOLO-SPEECH SEGMENTATION")
    start = time.perf_counter()
    variant_directory.mkdir(parents=True, exist_ok=True)

    print(f"BIC lambda: {bic_lambda}")
    seg_result = BicSegmenter(lam=bic_lambda).segment(
        mfcc,
        solo_segments(speech_intervals, overlap_intervals),
        duration_s=len(audio16) / SAMPLE_RATE,
    )
    seg_result.save(variant_directory, "recording_bic")
    for warning in seg_result.warnings:
        print(f"warning: {warning}")

    stream_set = stream_features(
        streams_from_regions(separation_results),
        stats,
        num_ceps=num_ceps,
    )
    for warning in stream_set.warnings:
        print(f"warning: {warning}")
    timings["bic_s"] = round(time.perf_counter() - start, 2)

    if stream_mode == "cluster":
        mfcc_x, seg_x = extend_with_streams(mfcc, seg_result, stream_set)
    else:
        mfcc_x, seg_x = mfcc, seg_result

    print_stage("B2.3 GMM SCORING AND CLUSTERING")
    start = time.perf_counter()
    print(f"Clustering: {ahc_method}, theta {ahc_theta} ({ahc_theta_mode}), K {k_min}..{k_max}; "
          f"streams: {stream_mode}")
    scorer = GmmSpeakerScorer(load_ubm(ubm_path))
    scores = scorer.score(mfcc_x, seg_x)
    scores.save(variant_directory, "recording")
    for warning in scores.warnings:
        print(f"warning: {warning}")
    timings["gmm_s"] = round(time.perf_counter() - start, 2)

    start = time.perf_counter()
    clusters = AhcClusterer(
        scorer,
        method=ahc_method,
        theta=ahc_theta,
        theta_mode=ahc_theta_mode,
        k_min=k_min,
        k_max=k_max,
    ).cluster(mfcc_x, seg_x, scores)
    clusters.save(variant_directory, "recording")
    for warning in clusters.warnings:
        print(f"warning: {warning}")
    print(f"Speakers found: {clusters.k}")
    timings["clustering_s"] = round(time.perf_counter() - start, 2)

    start = time.perf_counter()
    candidate_set = CandidateBuilder(
        scorer,
        stream_mode=stream_mode,
    ).build(
        clusters,
        seg_x,
        mfcc_x,
        speech_intervals,
        stream_set,
    )
    for warning in candidate_set.warnings:
        print(f"warning: {warning}")
    timings["candidates_s"] = round(time.perf_counter() - start, 2)

    candidate_set.warnings = (
        seg_result.warnings
        + stream_set.warnings
        + scores.warnings
        + clusters.warnings
        + candidate_set.warnings
    )
    candidate_set.settings.update(
        {
            "num_ceps": num_ceps,
            "sample_rate": SAMPLE_RATE,
            "overlap_regions": len(overlap_intervals),
            "separated_regions": len(separation_results),
            "bic_lambda": bic_lambda,
            "ahc_method": ahc_method,
            "ahc_theta": ahc_theta,
            "ahc_theta_mode": ahc_theta_mode,
            "ahc_threshold": clusters.settings.get("threshold"),
            "k_min": k_min,
            "k_max": k_max,
            "timings_s": timings,
        }
    )
    return candidate_set


# =============================================================================
# B3
# =============================================================================

def run_b3(
    candidate_set: CandidateSet,
    output_directory: Path,
) -> list[Any]:
    """Execute Hungarian assignment, Viterbi tracking and timeline building."""

    candidates = candidate_set.candidates

    if not candidates:
        raise ValueError(
            "B2 returned no speaker candidates."
        )

    print_stage("B3.1 HUNGARIAN OVERLAP ASSIGNMENT")

    assigned = assign_overlap_speakers(
        candidates=candidates,
        minimum_score=HUNGARIAN_MINIMUM_SCORE,
        minimum_margin=HUNGARIAN_MINIMUM_MARGIN,
    )

    print(f"Assigned candidates: {len(assigned)}")

    print_stage("B3.2 VITERBI TEMPORAL TRACKING")

    tracked = track_speakers_over_time(
        assigned_candidates=assigned,
        switch_penalty=VITERBI_SWITCH_PENALTY,
        temperature=VITERBI_TEMPERATURE,
        use_hungarian_hint=True,
        hungarian_hint_strength=VITERBI_HINT_STRENGTH,
    )

    print(f"Tracked candidates: {len(tracked)}")

    print_stage("B3.3 TIMELINE BUILDING")

    timeline = build_speaker_timeline(
        tracked_candidates=tracked,
        merge_gap_seconds=0.0,
        label_prefix="SPEAKER",
        include_rejected=False,
    )

    timeline_path = (
        output_directory
        / "speaker_timeline.txt"
    )

    write_timeline_text(
        timeline=timeline,
        output_path=timeline_path,
    )

    print(f"Timeline entries: {len(timeline)}")
    print(f"Timeline:         {timeline_path}")

    return timeline


# =============================================================================
# Complete orchestration
# =============================================================================

def main() -> None:
    """Execute the offline batch pipeline."""

    args = parse_args()

    if args.num_ceps != MFCC_NUM_CEPS:
        raise ValueError(
            f"the GMM pipeline requires --num-ceps {MFCC_NUM_CEPS}."
        )
    if args.mfcc_batch_frames <= 0:
        raise ValueError("--mfcc-batch-frames must be positive.")
    if not 0.0 <= args.overlap_threshold <= 1.0:
        raise ValueError("--overlap-threshold must be between 0 and 1.")
    if not 0.0 <= args.wiener_floor <= 1.0:
        raise ValueError("--wiener-floor must be between 0 and 1.")
    if args.k_min < 1 or args.k_max < args.k_min:
        raise ValueError("--k-min must be at least 1 and --k-max at least --k-min.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.variant):
        raise ValueError("--variant may contain only letters, digits, '_', '.' and '-'.")
    if args.stop_after not in {"b1", "features"}:
        if args.ubm is None:
            raise ValueError(
                "The full pipeline requires a track-specific UBM; pass it with --ubm."
            )
        if not args.ubm.is_file():
            raise FileNotFoundError(f"UBM file not found: {args.ubm}")

    session_output_directory = (
        args.out_dir
        / args.session
        / args.track
    )

    b1_directory = (
        session_output_directory
        / "b1"
    )

    segment_directory = (
        b1_directory
        / "separated_segments"
    )

    b2_directory = (
        session_output_directory
        / "b2"
    )

    feature_directory = (
        b2_directory
        / "features"
    )

    variant_directory = (
        b2_directory
        / args.variant
    )

    b3_directory = (
        session_output_directory
        / "b3"
    )

    for directory in (
        b1_directory,
        feature_directory,
        b3_directory,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    audio_path, vad_path = session_paths(
        args.data_root,
        args.session,
        args.track,
        args.eval_root,
    )

    if not vad_path.is_file():
        raise FileNotFoundError(
            f"Oracle VAD file not found:\n{vad_path}"
        )

    # Settings a saved B1 result must match before --reuse-b1 may use it.
    b1_settings = {
        "session": args.session,
        "track": args.track,
        "audio_file": audio_path.name,
        "vad_file": vad_path.name,
        "vad_sha1": file_sha1(vad_path),
        "sample_rate": SAMPLE_RATE,
        "skip_wiener": args.skip_wiener,
        "wiener_floor": None if args.skip_wiener else args.wiener_floor,
        "overlap_source": args.overlap_source,
        "overlap_model": args.overlap_model,
        "overlap_threshold": args.overlap_threshold,
        "separator_model": args.model,
        "separator_context": args.separator_context,
        "max_regions": args.max_regions,
        "max_region_duration": args.max_region_duration,
    }

    # ---------------------------------------------------------------------
    # B1
    # ---------------------------------------------------------------------

    if args.reuse_b1:
        print_stage("B1 RESULTS REUSED")

        b1_saved, overlap_intervals, b1_result = load_b1_results(
            b1_directory,
            b1_settings,
        )

        sample_rate = SAMPLE_RATE
        speech_intervals = load_oracle_vad(
            textgrid_path=vad_path,
            recording_duration=len(b1_result["enhanced_audio"]) / SAMPLE_RATE,
            session=args.session,
        )
        b1_result["speech_intervals"] = speech_intervals
        b1_timings = b1_saved.get("timings_s", {})
    else:
        start = time.perf_counter()

        (
            audio,
            sample_rate,
            speech_intervals,
            audio_path,
            vad_path,
            original_sample_rate,
        ) = load_session_input(
            data_root=args.data_root,
            session=args.session,
            track=args.track,
            eval_root=args.eval_root,
        )

        load_seconds = round(time.perf_counter() - start, 2)
        start = time.perf_counter()

        if args.overlap_source == "vad":
            overlap_intervals = vad_overlap_regions(
                load_vad_rows(
                    vad_path,
                    args.session,
                    audio.size / sample_rate,
                )
            )
            print(
                "Overlap regions taken from the oracle VAD "
                "(two or more rows active)."
            )
        else:
            overlap_intervals = detect_overlap_regions(
                audio=audio,
                sample_rate=sample_rate,
                speech_intervals=speech_intervals,
                session=args.session,
                threshold=args.overlap_threshold,
                model_name=args.overlap_model,
            )
        processing_intervals = select_processing_regions(
            intervals=overlap_intervals,
            max_regions=args.max_regions,
            max_region_duration=args.max_region_duration,
        )

        overlap_seconds = round(time.perf_counter() - start, 2)
        print(f"Detected overlap regions: {len(overlap_intervals)}")

        print_pipeline_summary(
            session=args.session,
            track=args.track,
            audio_path=audio_path,
            vad_path=vad_path,
            sample_rate=sample_rate,
            audio=audio,
            speech_intervals=speech_intervals,
            processing_intervals=processing_intervals,
            original_sample_rate=original_sample_rate,
        )

        b1_result = run_b1(
            audio=audio,
            sample_rate=sample_rate,
            full_speech_intervals=speech_intervals,
            separation_intervals=processing_intervals,
            separator_model=args.model,
            separator_device=args.device,
            separator_context=args.separator_context,
            skip_wiener=args.skip_wiener,
            wiener_floor=args.wiener_floor,
        )

        b1_result["timings"] = {
            "load_s": load_seconds,
            "overlap_detection_s": overlap_seconds,
            **b1_result["timings"],
        }
        b1_timings = b1_result["timings"]

        save_b1_results(
            b1_directory,
            b1_settings,
            overlap_intervals,
            b1_result,
        )

        save_sepformer_segments(
            separation_results=b1_result["separation_results"],
            segment_directory=segment_directory,
        )

        del audio
        gc.collect()

    if args.stop_after == "b1":
        print_stage("PIPELINE STOPPED AFTER B1")
        return

    # ---------------------------------------------------------------------
    # B2
    # ---------------------------------------------------------------------

    candidate_set = run_b2(
        enhanced_audio=b1_result["enhanced_audio"],
        sample_rate=sample_rate,
        speech_intervals=speech_intervals,
        overlap_intervals=overlap_intervals,
        separation_results=b1_result["separation_results"],
        feature_directory=feature_directory,
        num_ceps=args.num_ceps,
        batch_frames=args.mfcc_batch_frames,
        ubm_path=args.ubm,
        stop_after_features=args.stop_after == "features",
        variant_directory=variant_directory,
        bic_lambda=args.bic_lambda,
        ahc_method=args.ahc_method,
        ahc_theta=args.ahc_theta,
        k_min=args.k_min,
        k_max=args.k_max,
        stream_mode=args.stream_mode,
        ahc_theta_mode=args.ahc_theta_mode,
    )

    if candidate_set is None:
        print_stage(
            "PIPELINE STOPPED AFTER BATCHED MFCC EXTRACTION"
        )
        return

    # Each stage printed its warnings already; all of them are also saved
    # in the candidates settings file.
    candidate_set.settings.update(
        {
            "variant": args.variant,
            "ubm": args.ubm.name,
            "b1_reused": args.reuse_b1,
            "b1_timings_s": b1_timings,
        }
    )

    candidate_set.save(
        out_dir=variant_directory,
        stem=f"{args.session}_{args.track}",
    )
    print(f"Candidates:        {variant_directory}")

    if args.stop_after == "b2":
        print_stage("PIPELINE STOPPED AFTER B2")
        return

    del b1_result["separation_results"]
    del b1_result["enhanced_audio"]
    gc.collect()

    # ---------------------------------------------------------------------
    # B3
    # ---------------------------------------------------------------------

    timeline = run_b3(
        candidate_set=candidate_set,
        output_directory=b3_directory,
    )

    print_stage("PIPELINE COMPLETE")

    print(f"Session:           {args.session}")
    print(f"Track:             {args.track}")
    print(f"Speaker intervals: {len(timeline)}")
    print(f"Output directory:  {session_output_directory}")


if __name__ == "__main__":
    main()