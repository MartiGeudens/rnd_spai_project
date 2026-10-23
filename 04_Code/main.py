from pathlib import Path

import soundfile as sf

from wiener_filter import adaptive_wiener_filter


def main() -> None:
    input_path = Path("data/example/OneDrive_1_10-23-2026/R1.wav")
    output_path = Path("outputs/R1_wiener.wav")

    audio, sample_rate = sf.read(
        input_path,
        dtype="float32",
        always_2d=False,
    )

    if audio.ndim != 1:
        raise ValueError("Expected a mono R1 or D1 recording.")

    # Later, load these intervals from the official VAD file.
    speech_intervals = [
        (1.24, 3.81),
        (4.10, 6.54),
        (8.92, 11.37),
    ]

    enhanced_audio, debug_info = adaptive_wiener_filter(
        audio=audio,
        sample_rate=sample_rate,
        speech_intervals=speech_intervals,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, enhanced_audio, sample_rate)

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Speech frames: {debug_info.speech_mask.sum()}")
    print(f"Noise frames: {(~debug_info.speech_mask).sum()}")


if __name__ == "__main__":
    main()