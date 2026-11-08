"""
Main execution file for the audio-processing pipeline.

Current workflow:
    1. Load a mono D1 or R1 WAV recording.
    2. Load the matching Oracle VAD information from a TextGrid.
    3. Extract and validate the annotated speech intervals.
    4. Apply the VAD-controlled adaptive Wiener filter.
    5. Save the enhanced audio with unchanged timing and sample rate.

Usage (from 04_Code/):
    python main.py --session 20260908-1 --track R1
    python main.py --data-root "D:/EAR1 dataset" --session 20260923-2 --track D1
Output: outputs/wiener/<session>_<track>_wiener.wav
"""

import argparse
from pathlib import Path

import soundfile as sf

from src.analysis_utils import find_file, read_textgrid, session_dir, speaker_intervals, union
from src.config import DATASET_ROOT, OUTPUTS_DIR, TRACK_DEVICES, TUNE_SESSIONS
from wiener_filter import adaptive_wiener_filter


# ---------------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATASET_ROOT,
                        help="Dataset folder (read-only). Default: EAR1_DATASET_ROOT or src/config.py.")
    parser.add_argument("--session", default=TUNE_SESSIONS[0], help="Session ID, e.g. 20260908-1.")
    parser.add_argument("--track", default="R1", choices=TRACK_DEVICES, help="D1 (fixed) or R1 (moving).")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "wiener")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# TextGrid Oracle VAD loader
# ---------------------------------------------------------------------------

def load_textgrid_speech_intervals(
    textgrid_path: Path,
) -> list[tuple[float, float]]:
    """
    Oracle VAD from a TextGrid: the union of the speech of all speaker tiers.

    Speaker identities are dropped here; they are only used for scoring.

    Parameters
    ----------
    textgrid_path:
        Path to the TextGrid of the track's own device (D1 or R1).

    Returns
    -------
    speech_intervals:
        Sorted, merged list of (start_time, end_time) speech intervals in seconds.
    """
    if not textgrid_path.exists():
        raise FileNotFoundError(
            f"TextGrid file not found:\n{textgrid_path}"
        )

    speech_intervals = union(speaker_intervals(read_textgrid(textgrid_path)))

    if not speech_intervals:
        raise ValueError(
            f"No speech intervals were found in:\n{textgrid_path}"
        )

    return speech_intervals


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Load D1 or R1 audio and Oracle VAD, apply Wiener filtering, and save the result.
    """
    args = parse_args()
    folder = session_dir(args.data_root, args.session)
    input_path = find_file(folder, args.track, ".wav") or folder / f"{args.track}.wav"
    vad_path = find_file(folder, args.track, ".TextGrid") or folder / f"{args.track}.TextGrid"
    output_path = args.out_dir / f"{args.session}_{args.track}_wiener.wav"

    # -----------------------------------------------------------------------
    # Check input files
    # -----------------------------------------------------------------------

    if not input_path.exists():
        raise FileNotFoundError(
            f"Audio file not found:\n{input_path}"
        )

    if not vad_path.exists():
        raise FileNotFoundError(
            f"Oracle VAD file not found:\n{vad_path}"
        )

    # -----------------------------------------------------------------------
    # Load audio
    # -----------------------------------------------------------------------

    audio, sample_rate = sf.read(
        input_path,
        dtype="float32",
        always_2d=False,
    )

    if audio.ndim != 1:
        raise ValueError(
            f"Expected mono audio, but the file has shape {audio.shape}."
        )

    recording_duration = len(audio) / sample_rate

    print("=" * 65)
    print("INPUT AUDIO")
    print("=" * 65)
    print(f"File:        {input_path}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Samples:     {len(audio)}")
    print(f"Duration:    {recording_duration:.2f} seconds")

    # -----------------------------------------------------------------------
    # Load actual Oracle VAD intervals
    # -----------------------------------------------------------------------

    speech_intervals = load_textgrid_speech_intervals(vad_path)

    # Remove or clip intervals that extend beyond the recording.
    validated_intervals: list[tuple[float, float]] = []

    for start_time, end_time in speech_intervals:
        start_time = max(0.0, start_time)
        end_time = min(recording_duration, end_time)

        if end_time > start_time:
            validated_intervals.append((start_time, end_time))

    if not validated_intervals:
        raise ValueError(
            "No valid speech intervals remain after checking them against "
            "the audio duration."
        )

    total_speech_duration = sum(
        end_time - start_time
        for start_time, end_time in validated_intervals
    )

    speech_percentage = (
        100.0 * total_speech_duration / recording_duration
    )

    print()
    print("=" * 65)
    print("ORACLE VAD")
    print("=" * 65)
    print(f"File:             {vad_path}")
    print(f"Speech intervals: {len(validated_intervals)}")
    print(f"Speech duration:  {total_speech_duration:.2f} seconds")
    print(f"Speech coverage:  {speech_percentage:.2f}%")

    print("\nFirst five speech intervals:")

    for start_time, end_time in validated_intervals[:5]:
        print(
            f"  {start_time:9.3f} s -> "
            f"{end_time:9.3f} s "
            f"({end_time - start_time:.3f} s)"
        )

    # -----------------------------------------------------------------------
    # Apply Wiener filter
    # -----------------------------------------------------------------------

    print()
    print("=" * 65)
    print("WIENER FILTER")
    print("=" * 65)
    print("Processing audio...")

    enhanced_audio, debug_info = adaptive_wiener_filter(
        audio=audio,
        sample_rate=sample_rate,
        speech_intervals=validated_intervals,
    )

    # -----------------------------------------------------------------------
    # Validate filter output
    # -----------------------------------------------------------------------

    if len(enhanced_audio) != len(audio):
        raise RuntimeError(
            "The Wiener-filter output does not have the same number of "
            "samples as the input."
        )

    speech_frame_count = int(debug_info.speech_mask.sum())
    noise_frame_count = int((~debug_info.speech_mask).sum())
    total_frame_count = speech_frame_count + noise_frame_count

    frame_speech_percentage = (
        100.0 * speech_frame_count / total_frame_count
        if total_frame_count > 0
        else 0.0
    )

    print(f"Speech frames:    {speech_frame_count}")
    print(f"Noise frames:     {noise_frame_count}")
    print(f"Speech-frame %:   {frame_speech_percentage:.2f}%")

    # -----------------------------------------------------------------------
    # Write output
    # -----------------------------------------------------------------------

    args.out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    sf.write(
        output_path,
        enhanced_audio,
        sample_rate,
    )

    print()
    print("=" * 65)
    print("OUTPUT")
    print("=" * 65)
    print(f"Written:     {output_path}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Samples:     {len(enhanced_audio)}")
    print("Wiener filtering completed successfully.")


if __name__ == "__main__":
    main()