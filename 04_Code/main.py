"""
Main execution file for the audio-processing pipeline.

Current workflow:
    1. Load a mono D1 or R1 WAV recording.
    2. Load the matching Oracle VAD information from a TextGrid.
    3. Extract and validate the annotated speech intervals.
    4. Apply the VAD-controlled adaptive Wiener filter.
    5. Save the enhanced audio with unchanged timing and sample rate.
"""

from pathlib import Path
import re

import soundfile as sf

from wiener_filter import adaptive_wiener_filter


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "example"
    / "OneDrive_1_10-23-2026"
)

OUTPUT_DIR = BASE_DIR / "outputs"


# ---------------------------------------------------------------------------
# TextGrid Oracle VAD loader
# ---------------------------------------------------------------------------

def load_textgrid_speech_intervals(
    textgrid_path: Path,
) -> list[tuple[float, float]]:
    """
    Extract speech intervals from a Praat TextGrid file.

    Any interval with a nonempty label is treated as speech, except for labels
    commonly used to indicate silence or background noise.

    Parameters
    ----------
    textgrid_path:
        Path to the matching Oracle VAD TextGrid file.

    Returns
    -------
    speech_intervals:
        List of (start_time, end_time) speech intervals in seconds.
    """
    if not textgrid_path.exists():
        raise FileNotFoundError(
            f"TextGrid file not found:\n{textgrid_path}"
        )

    textgrid_text = textgrid_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    # Matches interval blocks in a standard long-format Praat TextGrid.
    interval_pattern = re.compile(
        r"intervals\s*\[\d+\]\s*:"
        r".*?"
        r"xmin\s*=\s*([0-9eE.+-]+)"
        r".*?"
        r"xmax\s*=\s*([0-9eE.+-]+)"
        r".*?"
        r'text\s*=\s*"(.*?)"',
        flags=re.DOTALL,
    )

    # Labels that should not be interpreted as speech.
    nonspeech_labels = {
        "",
        "sil",
        "silence",
        "noise",
        "nonspeech",
        "non-speech",
        "background",
        "sp",
        "<sil>",
        "<noise>",
        "<nonspeech>",
    }

    speech_intervals: list[tuple[float, float]] = []

    for match in interval_pattern.finditer(textgrid_text):
        start_time = float(match.group(1))
        end_time = float(match.group(2))
        label = match.group(3).strip().lower()

        if end_time <= start_time:
            continue

        if label in nonspeech_labels:
            continue

        speech_intervals.append((start_time, end_time))

    if not speech_intervals:
        raise ValueError(
            f"No speech intervals were found in:\n{textgrid_path}\n\n"
            "The TextGrid may use another structure or different labels. "
            "Open the TextGrid and inspect its tier names and interval labels."
        )

    # Sort intervals in chronological order.
    speech_intervals.sort(key=lambda interval: interval[0])

    # Merge intervals that overlap or touch.
    merged_intervals: list[tuple[float, float]] = []

    for start_time, end_time in speech_intervals:
        if not merged_intervals:
            merged_intervals.append((start_time, end_time))
            continue

        previous_start, previous_end = merged_intervals[-1]

        if start_time <= previous_end:
            merged_intervals[-1] = (
                previous_start,
                max(previous_end, end_time),
            )
        else:
            merged_intervals.append((start_time, end_time))

    return merged_intervals


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Load R1 audio and Oracle VAD, apply Wiener filtering, and save the result.
    """
    input_path = DATA_DIR / "R1.wav"
    vad_path = DATA_DIR / "R1.TextGrid"
    output_path = OUTPUT_DIR / "R1_wiener.wav"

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

    OUTPUT_DIR.mkdir(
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