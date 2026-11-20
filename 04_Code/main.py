"""
Offline batch pipeline for ESD-ON speaker diarization.

Pipeline:
    1. Load one complete D1 or R1 recording.
    2. Load and validate Oracle VAD intervals.
    3. Apply adaptive Wiener filtering to the complete recording.
    4. Run SepFormer on every Oracle speech interval.
    5. Save the separated 16 kHz segments and segments.csv.
    6. Extract batched MFCC features with recording-level CMVN.
    7. Run B2 speaker scoring and clustering.
    8. Convert the B2 result into speaker candidates.
    9. Apply Hungarian overlap assignment.
   10. Apply Viterbi temporal tracking.
   11. Build and save the final diarization timeline.

Execution model:
    This is an offline batch pipeline. Each stage finishes before the next
    stage begins. The system does not make real-time or streaming decisions.

Important:
    - SepFormer currently processes all Oracle VAD regions, including
      single-speaker regions.
    - SepFormer returns fixed-count outputs. B2 must reject inactive,
      duplicate, or unreliable separated outputs.
    - The current timeline text file is intended for development.
      An official-format writer, such as RTTM, can be added later.
"""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.analysis_utils import (
    find_file,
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
    process_segment_csv,
    save_segment_features,
)

from overlap_assignment import assign_overlap_speakers
from speaker_tracking import track_speakers_over_time
from timeline_builder import (
    build_speaker_timeline,
    write_timeline_text,
)


# =============================================================================
# Pipeline settings
# =============================================================================

SEPARATOR_MODEL = "speechbrain/sepformer-whamr16k"
SEPARATOR_OUTPUT_RATE = 16_000
SEPARATOR_CONTEXT_SECONDS = 0.5

MFCC_NUM_CEPS = 20
MFCC_BATCH_SIZE = 16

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
        help="Context around each speech interval in seconds.",
    )

    parser.add_argument(
        "--mfcc-batch-size",
        type=int,
        default=MFCC_BATCH_SIZE,
        help="Number of segment WAVs processed per MFCC batch.",
    )

    parser.add_argument(
        "--num-ceps",
        type=int,
        default=MFCC_NUM_CEPS,
        help="Number of MFCC coefficients.",
    )

    parser.add_argument(
        "--save-wiener",
        action="store_true",
        help="Save the complete Wiener-filtered WAV.",
    )

    parser.add_argument(
        "--stop-after",
        choices=["b1", "features", "b2", "b3"],
        default="b3",
        help="Stop after the selected stage for development.",
    )

    return parser.parse_args()


# =============================================================================
# Input and Oracle VAD
# =============================================================================

def load_oracle_vad(
    textgrid_path: Path,
    recording_duration: float,
) -> list[tuple[float, float]]:
    """
    Load Oracle VAD as the union of all speaker tiers.

    Speaker identities are removed. Intervals are clipped to the recording.
    """
    if not textgrid_path.is_file():
        raise FileNotFoundError(
            f"Oracle VAD TextGrid not found:\n{textgrid_path}"
        )

    intervals = union(
        speaker_intervals(
            read_textgrid(textgrid_path)
        )
    )

    validated: list[tuple[float, float]] = []

    for start, end in intervals:
        clipped_start = max(0.0, float(start))
        clipped_end = min(
            recording_duration,
            float(end),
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


def load_session_input(
    data_root: Path,
    session: str,
    track: str,
) -> tuple[np.ndarray, int, list[tuple[float, float]], Path, Path]:
    """Load one recording and its corresponding Oracle VAD."""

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

    recording_duration = audio.size / sample_rate

    vad_intervals = load_oracle_vad(
        textgrid_path=vad_path,
        recording_duration=recording_duration,
    )

    return (
        audio,
        sample_rate,
        vad_intervals,
        audio_path,
        vad_path,
    )


# =============================================================================
# B1: Wiener filtering and SepFormer
# =============================================================================

def run_b1(
    audio: np.ndarray,
    sample_rate: int,
    speech_intervals: list[tuple[float, float]],
    separator_model: str,
    separator_device: str | None,
    separator_context: float,
) -> dict[str, Any]:
    """
    Execute Block 1 as an offline batch.

    Input:
        - Complete mono recording
        - Original recording sample rate
        - Complete Oracle VAD interval list

    Output:
        - Complete Wiener-filtered recording
        - Wiener debugging information
        - Complete list of separated 16 kHz regions
        - Original Oracle VAD interval list
    """
    print_stage("B1.1 ADAPTIVE WIENER FILTER")

    enhanced_audio, wiener_debug = adaptive_wiener_filter(
        audio=audio,
        sample_rate=sample_rate,
        speech_intervals=speech_intervals,
    )

    if enhanced_audio.shape != audio.shape:
        raise RuntimeError(
            "Wiener output shape does not match the input."
        )

    if not np.all(np.isfinite(enhanced_audio)):
        raise RuntimeError(
            "Wiener output contains invalid samples."
        )

    print(
        f"Speech frames: {int(wiener_debug.speech_mask.sum())}"
    )
    print(
        f"Noise frames:  {int((~wiener_debug.speech_mask).sum())}"
    )

    print_stage("B1.2 SEPFORMER SEPARATION")

    print(f"Model:   {separator_model}")

    separator = SepformerSeparator(
        source=separator_model,
        savedir=str(
            OUTPUTS_DIR / "pretrained_models"
        ),
        device=separator_device,
    )

    print(f"Device:  {separator.device}")
    print(f"Regions: {len(speech_intervals)}")

    # The full recording remains at its original rate.
    # SepFormer resamples each selected interval internally and returns
    # separated sources at 16 kHz.
    separation_results = separator.separate_regions(
        audio=enhanced_audio,
        fs=sample_rate,
        regions=speech_intervals,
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

    return {
        "enhanced_audio": enhanced_audio,
        "wiener_debug": wiener_debug,
        "speech_intervals": speech_intervals,
        "separation_results": separation_results,
        "separator_sample_rate": SEPARATOR_OUTPUT_RATE,
    }


def validate_separation_results(
    separation_results: list[dict],
) -> None:
    """Validate the B1-to-B2 separation-result interface."""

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


# =============================================================================
# B1-to-B2 disk interchange
# =============================================================================

def save_sepformer_segments(
    separation_results: list[dict],
    segment_directory: Path,
) -> Path:
    """
    Save B1 separation results in the folder format required by the batched
    speechfeatureextraction.py implementation.

    Output:
        segment_directory/
            segments.csv
            window_000000_out_00.wav
            window_000000_out_01.wav
            ...

    segments.csv columns:
        file, start, end, window, out, level_db, rel_db
    """
    segment_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata: list[dict[str, Any]] = []

    for window_index, region in enumerate(
        separation_results
    ):
        start = float(region["start"])
        end = float(region["end"])
        sample_rate = int(region["fs"])

        sources = np.asarray(
            region["sources"],
            dtype=np.float32,
        )

        rms_values = np.sqrt(
            np.mean(
                np.square(sources, dtype=np.float64),
                axis=1,
            )
            + 1e-12
        )

        strongest_rms = max(
            float(np.max(rms_values)),
            1e-12,
        )

        for output_index, source in enumerate(sources):
            level_db = 20.0 * np.log10(
                max(float(rms_values[output_index]), 1e-12)
            )

            rel_db = 20.0 * np.log10(
                max(float(rms_values[output_index]), 1e-12)
                / strongest_rms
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
                    "start": start,
                    "end": end,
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
# B2: batched MFCC, GMM scoring and clustering
# =============================================================================

def run_b2(
    segment_directory: Path,
    feature_directory: Path,
    speech_intervals: list[tuple[float, float]],
    num_ceps: int,
    batch_size: int,
) -> Any:
    """
    Execute Block 2.

    This is the deliberate compatibility boundary for B2.

    Current completed part:
        - Two-pass, recording-level-CMVN MFCC extraction
        - Bounded feature batches
        - One .npy feature file per separated segment
        - segment_features.csv metadata

    Remaining connection:
        The final GMM and clustering wrapper should consume feature_directory
        and return CandidateSet.

    Expected B2 output:
        CandidateSet with:
            candidate_set.candidates
            candidate_set.warnings
            candidate_set.settings
    """
    print_stage("B2.1 BATCHED MFCC EXTRACTION")

    feature_csv = save_segment_features(
        segment_dir=segment_directory,
        out_dir=feature_directory,
        vad_intervals=speech_intervals,
        num_ceps=num_ceps,
        batch_size=batch_size,
        cmvn=True,
    )

    print(f"Feature manifest: {feature_csv}")

    print_stage("B2.2 GMM SCORING AND CLUSTERING")

    # ---------------------------------------------------------------------
    # TODO: Replace this section with the finalized batch B2 public function.
    #
    # Recommended final interface:
    #
    # from b2_pipeline import run_speaker_analysis
    #
    # candidate_set = run_speaker_analysis(
    #     feature_dir=feature_directory,
    #     feature_csv=feature_csv,
    #     vad_intervals=speech_intervals,
    # )
    #
    # return candidate_set
    # ---------------------------------------------------------------------

    raise NotImplementedError(
        "\nBatched MFCC extraction completed successfully.\n"
        "The final batch GMM/clustering wrapper is not connected yet.\n"
        "Replace the TODO inside run_b2() with the finalized B2 function."
    )


# =============================================================================
# B3: assignment, tracking and final timeline
# =============================================================================

def run_b3(
    candidate_set: Any,
    output_directory: Path,
) -> list:
    """
    Execute Block 3 on the complete B2 candidate list.

    Input:
        CandidateSet produced by B2.

    Output:
        Final chronological diarization timeline.
    """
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

    print(f"Candidate count: {len(assigned)}")

    print_stage("B3.2 VITERBI TEMPORAL TRACKING")

    tracked = track_speakers_over_time(
        assigned_candidates=assigned,
        switch_penalty=VITERBI_SWITCH_PENALTY,
        temperature=VITERBI_TEMPERATURE,
        use_hungarian_hint=True,
        hungarian_hint_strength=VITERBI_HINT_STRENGTH,
        preserve_overlap_assignments=True,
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
# General helpers
# =============================================================================

def print_stage(title: str) -> None:
    """Print a consistent stage heading."""

    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def print_pipeline_summary(
    session: str,
    track: str,
    audio_path: Path,
    vad_path: Path,
    sample_rate: int,
    audio: np.ndarray,
    speech_intervals: list[tuple[float, float]],
) -> None:
    """Print an input summary."""

    recording_duration = len(audio) / sample_rate

    speech_duration = sum(
        end - start
        for start, end in speech_intervals
    )

    print_stage("PIPELINE INPUT")

    print(f"Session:          {session}")
    print(f"Track:            {track}")
    print(f"Audio:            {audio_path}")
    print(f"Oracle VAD:       {vad_path}")
    print(f"Sample rate:      {sample_rate} Hz")
    print(f"Duration:         {recording_duration:.2f} s")
    print(f"Speech intervals: {len(speech_intervals)}")
    print(f"Speech duration:  {speech_duration:.2f} s")
    print(
        f"Speech coverage:  "
        f"{100.0 * speech_duration / recording_duration:.2f}%"
    )


# =============================================================================
# Complete orchestration
# =============================================================================

def main() -> None:
    """Execute the complete offline batch pipeline."""

    args = parse_args()

    (
        audio,
        sample_rate,
        speech_intervals,
        audio_path,
        vad_path,
    ) = load_session_input(
        data_root=args.data_root,
        session=args.session,
        track=args.track,
    )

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

    b3_directory = (
        session_output_directory
        / "b3"
    )

    for directory in (
        b1_directory,
        segment_directory,
        feature_directory,
        b3_directory,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    print_pipeline_summary(
        session=args.session,
        track=args.track,
        audio_path=audio_path,
        vad_path=vad_path,
        sample_rate=sample_rate,
        audio=audio,
        speech_intervals=speech_intervals,
    )

    # ---------------------------------------------------------------------
    # B1
    # ---------------------------------------------------------------------

    b1_result = run_b1(
        audio=audio,
        sample_rate=sample_rate,
        speech_intervals=speech_intervals,
        separator_model=args.model,
        separator_device=args.device,
        separator_context=args.separator_context,
    )

    if args.save_wiener:
        wiener_path = (
            b1_directory
            / f"{args.session}_{args.track}_wiener.wav"
        )

        sf.write(
            wiener_path,
            b1_result["enhanced_audio"],
            sample_rate,
        )

        print(f"Wiener WAV: {wiener_path}")

    save_sepformer_segments(
        separation_results=(
            b1_result["separation_results"]
        ),
        segment_directory=segment_directory,
    )

    if args.stop_after == "b1":
        print_stage("PIPELINE STOPPED AFTER B1")
        return

    # The complete original and enhanced recordings are no longer required.
    del audio
    del b1_result["enhanced_audio"]
    gc.collect()

    # ---------------------------------------------------------------------
    # B2
    # ---------------------------------------------------------------------

    try:
        candidate_set = run_b2(
            segment_directory=segment_directory,
            feature_directory=feature_directory,
            speech_intervals=speech_intervals,
            num_ceps=args.num_ceps,
            batch_size=args.mfcc_batch_size,
        )
    except NotImplementedError as error:
        print(error)

        if args.stop_after in {"features", "b2", "b3"}:
            print_stage(
                "PIPELINE STOPPED AT THE B2 COMPATIBILITY BOUNDARY"
            )
            return

        raise

    for warning in candidate_set.warnings:
        print(f"warning: {warning}")

    candidate_set.save(
        out_dir=b2_directory,
        stem=f"{args.session}_{args.track}",
    )

    if args.stop_after == "b2":
        print_stage("PIPELINE STOPPED AFTER B2")
        return

    # Separated waveforms are no longer needed after B2 has created candidates.
    del b1_result["separation_results"]
    gc.collect()

    # ---------------------------------------------------------------------
    # B3
    # ---------------------------------------------------------------------

    timeline = run_b3(
        candidate_set=candidate_set,
        output_directory=b3_directory,
    )

    print_stage("PIPELINE COMPLETE")

    print(f"Session:          {args.session}")
    print(f"Track:            {args.track}")
    print(f"Speaker intervals:{len(timeline):>8}")
    print(f"Output directory: {session_output_directory}")


if __name__ == "__main__":
    main()