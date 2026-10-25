from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.signal import stft, istft



"""
This module reduces background noise using a VAD-controlled adaptive Wiener filter.

Oracle nonspeech regions are used to estimate and update the noise spectrum.
The estimated noise is then suppressed while preserving speech regions and timing.

Main function:
    adaptive_wiener_filter(audio, sample_rate, speech_intervals)

Inputs:
    audio             : 1D NumPy array containing mono audio
    sample_rate       : Sampling frequency in Hz
    speech_intervals  : List of (start, end) speech times in seconds

Returns:
    enhanced_audio    : Noise-reduced audio with unchanged timing and length (.wav file)
    debug_info        : VAD mask, noise PSD history, frequency bins, times, and gain history
"""


@dataclass
class WienerDebugInfo:
    """Intermediate Wiener-filter information for inspection and plotting."""

    frequencies: np.ndarray
    times: np.ndarray
    speech_mask: np.ndarray
    noise_psd: np.ndarray
    gain: np.ndarray


def _intervals_to_frame_mask(
    frame_times: np.ndarray,
    speech_intervals: Iterable[tuple[float, float]],
) -> np.ndarray:
    """
    Convert speech intervals in seconds to a Boolean frame-level mask.

    True means speech is present.
    False means the frame is considered noise-only.
    """
    mask = np.zeros(frame_times.shape, dtype=bool)

    for start_time, end_time in speech_intervals:
        if start_time < 0:
            raise ValueError("Speech-interval start times must be nonnegative.")

        if end_time <= start_time:
            raise ValueError(
                f"Invalid speech interval ({start_time}, {end_time})."
            )

        mask |= (frame_times >= start_time) & (frame_times < end_time)

    return mask


def adaptive_wiener_filter(
    audio: np.ndarray,
    sample_rate: int,
    speech_intervals: Iterable[tuple[float, float]],
    frame_duration: float = 0.032,
    frame_overlap: float = 0.75,
    noise_smoothing: float = 0.95,
    speech_smoothing: float = 0.80,
    minimum_gain: float = 0.10,
    vad_margin: float = 0.05,
) -> tuple[np.ndarray, WienerDebugInfo]:
    """
    Apply VAD-controlled adaptive short-time Wiener filtering.

    Parameters
    ----------
    audio:
        One-dimensional mono audio waveform.
    sample_rate:
        Audio sample rate in hertz.
    speech_intervals:
        Iterable of (start_time, end_time) speech intervals in seconds.
    frame_duration:
        STFT frame duration in seconds.
    frame_overlap:
        Fractional overlap between consecutive frames.
    noise_smoothing:
        Exponential smoothing factor used for noise PSD updates.
        Larger values adapt more slowly.
    speech_smoothing:
        Smoothing factor applied to the noisy power spectrum.
    minimum_gain:
        Gain floor. Prevents complete suppression and reduces artefacts.
    vad_margin:
        Number of seconds added before and after every speech interval.
        This prevents speech boundaries from entering the noise estimate.

    Returns
    -------
    enhanced_audio:
        Enhanced waveform with the same length as the input.
    debug_info:
        Intermediate arrays useful for validation and plots.
    """
    audio = np.asarray(audio, dtype=np.float64).squeeze()

    if audio.ndim != 1:
        raise ValueError("audio must be a one-dimensional mono signal.")

    if audio.size == 0:
        raise ValueError("audio cannot be empty.")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    if not 0.0 <= frame_overlap < 1.0:
        raise ValueError("frame_overlap must be in [0, 1).")

    if not 0.0 <= noise_smoothing < 1.0:
        raise ValueError("noise_smoothing must be in [0, 1).")

    if not 0.0 <= speech_smoothing < 1.0:
        raise ValueError("speech_smoothing must be in [0, 1).")

    if not 0.0 <= minimum_gain <= 1.0:
        raise ValueError("minimum_gain must be in [0, 1].")

    intervals = [
        (
            max(0.0, start_time - vad_margin),
            end_time + vad_margin,
        )
        for start_time, end_time in speech_intervals
    ]

    frame_length = max(64, int(round(frame_duration * sample_rate)))
    hop_length = max(1, int(round(frame_length * (1.0 - frame_overlap))))
    overlap_length = frame_length - hop_length

    frequencies, times, spectrum = stft(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=frame_length,
        noverlap=overlap_length,
        nfft=frame_length,
        boundary="zeros",
        padded=True,
    )

    speech_mask = _intervals_to_frame_mask(times, intervals)
    noise_mask = ~speech_mask

    if not np.any(noise_mask):
        raise ValueError(
            "No nonspeech frames were found. "
            "The Wiener filter needs noise-only frames for initialization."
        )

    noisy_power = np.abs(spectrum) ** 2
    epsilon = np.finfo(np.float64).eps

    # Initialize from the first available nonspeech frames.
    initial_noise_indices = np.flatnonzero(noise_mask)[:20]
    noise_estimate = np.mean(
        noisy_power[:, initial_noise_indices],
        axis=1,
    )
    noise_estimate = np.maximum(noise_estimate, epsilon)

    # Smoothed observation-power estimate.
    observed_power = noisy_power[:, 0].copy()

    noise_psd_history = np.zeros_like(noisy_power)
    gain_history = np.zeros_like(noisy_power)
    enhanced_spectrum = np.zeros_like(spectrum)

    for frame_index in range(spectrum.shape[1]):
        current_power = noisy_power[:, frame_index]

        observed_power = (
            speech_smoothing * observed_power
            + (1.0 - speech_smoothing) * current_power
        )

        if noise_mask[frame_index]:
            noise_estimate = (
                noise_smoothing * noise_estimate
                + (1.0 - noise_smoothing) * current_power
            )

        noise_estimate = np.maximum(noise_estimate, epsilon)

        # Estimate speech power by subtracting estimated noise power.
        speech_power = np.maximum(
            observed_power - noise_estimate,
            0.0,
        )

        wiener_gain = speech_power / (
            speech_power + noise_estimate + epsilon
        )

        # Avoid complete suppression and strong musical-noise artefacts.
        wiener_gain = np.clip(
            wiener_gain,
            minimum_gain,
            1.0,
        )

        # During oracle nonspeech, slightly stronger suppression is acceptable.
        if noise_mask[frame_index]:
            wiener_gain = np.minimum(wiener_gain, 0.35)

        enhanced_spectrum[:, frame_index] = (
            wiener_gain * spectrum[:, frame_index]
        )

        noise_psd_history[:, frame_index] = noise_estimate
        gain_history[:, frame_index] = wiener_gain

    _, enhanced_audio = istft(
        enhanced_spectrum,
        fs=sample_rate,
        window="hann",
        nperseg=frame_length,
        noverlap=overlap_length,
        nfft=frame_length,
        input_onesided=True,
        boundary=True,
    )

    # Match the original length.
    if enhanced_audio.size < audio.size:
        enhanced_audio = np.pad(
            enhanced_audio,
            (0, audio.size - enhanced_audio.size),
        )
    else:
        enhanced_audio = enhanced_audio[:audio.size]

    # Restore approximately the original active-signal RMS.
    input_rms = np.sqrt(np.mean(audio**2) + epsilon)
    output_rms = np.sqrt(np.mean(enhanced_audio**2) + epsilon)

    if output_rms > epsilon:
        enhanced_audio *= input_rms / output_rms

    # Prevent numerical clipping when writing floating-point audio.
    peak = np.max(np.abs(enhanced_audio))
    if peak > 1.0:
        enhanced_audio /= peak

    debug_info = WienerDebugInfo(
        frequencies=frequencies,
        times=times,
        speech_mask=speech_mask,
        noise_psd=noise_psd_history,
        gain=gain_history,
    )

    return enhanced_audio.astype(np.float32), debug_info