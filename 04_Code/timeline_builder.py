"""
Final timeline-building stage for the diarization pipeline.

Input:
    Candidate dictionaries produced by speaker_tracking.py. Each candidate
    must contain:
        - start_time: candidate start time in seconds
        - end_time: candidate end time in seconds
        - tracked_speaker: final speaker-cluster index
        - optionally tracking_score
        - optionally assignment_accepted

Output:
    A chronological list of diarization intervals:
        - start_time
        - end_time
        - speaker_index
        - speaker_label, for example SPEAKER_03
        - confidence
        - source_segment_ids

Adjacent or slightly separated intervals belonging to the same speaker can be
merged. Simultaneous intervals from different speakers remain separate, which
preserves overlapping speech in the final timeline.
"""

from __future__ import annotations

from typing import Any

import numpy as np


Candidate = dict[str, Any]
TimelineEntry = dict[str, Any]


def _validate_candidate(candidate: Candidate) -> None:
    """Check that one tracked candidate contains the required information."""

    required_fields = {
        "start_time",
        "end_time",
        "tracked_speaker",
    }

    missing_fields = required_fields.difference(candidate)

    if missing_fields:
        raise ValueError(
            f"Candidate '{candidate.get('segment_id', 'unknown')}' "
            f"is missing fields: {sorted(missing_fields)}"
        )

    start_time = float(candidate["start_time"])
    end_time = float(candidate["end_time"])

    if not np.isfinite(start_time) or not np.isfinite(end_time):
        raise ValueError(
            f"Candidate '{candidate.get('segment_id', 'unknown')}' "
            "contains invalid timestamps."
        )

    if start_time < 0:
        raise ValueError("start_time cannot be negative.")

    if end_time <= start_time:
        raise ValueError(
            f"Invalid interval for "
            f"'{candidate.get('segment_id', 'unknown')}': "
            f"{start_time} to {end_time}."
        )

    speaker_index = candidate["tracked_speaker"]

    if speaker_index is None:
        raise ValueError(
            f"Candidate '{candidate.get('segment_id', 'unknown')}' "
            "does not have a tracked speaker."
        )

    if int(speaker_index) < 0:
        raise ValueError("tracked_speaker cannot be negative.")


def _candidate_confidence(candidate: Candidate) -> float | None:
    """
    Obtain the best available confidence value.

    The exact interpretation depends on B2:
        - cosine similarity: usually larger is better;
        - normalized GMM score: usually larger is better;
        - raw log likelihood: may be negative.

    This function preserves the supplied score without assuming it is a
    calibrated probability.
    """
    for field_name in (
        "tracking_score",
        "assignment_score",
        "confidence",
    ):
        value = candidate.get(field_name)

        if value is not None:
            value = float(value)

            if np.isfinite(value):
                return value

    return None


def _candidate_to_timeline_entry(
    candidate: Candidate,
    label_prefix: str,
) -> TimelineEntry:
    """Convert one tracked candidate into one timeline entry."""

    speaker_index = int(candidate["tracked_speaker"])

    segment_id = candidate.get("segment_id")

    source_segment_ids = (
        [str(segment_id)]
        if segment_id is not None
        else []
    )

    return {
        "start_time": float(candidate["start_time"]),
        "end_time": float(candidate["end_time"]),
        "speaker_index": speaker_index,
        "speaker_label": (
            f"{label_prefix}_{speaker_index:02d}"
        ),
        "confidence": _candidate_confidence(candidate),
        "source_segment_ids": source_segment_ids,
    }


def _combine_confidences(
    first_confidence: float | None,
    second_confidence: float | None,
    first_duration: float,
    second_duration: float,
) -> float | None:
    """
    Combine confidence scores using a duration-weighted average.

    This is a summary score only. It is not necessarily a probability.
    """
    if first_confidence is None:
        return second_confidence

    if second_confidence is None:
        return first_confidence

    total_duration = first_duration + second_duration

    if total_duration <= 0:
        return float(
            (first_confidence + second_confidence) / 2.0
        )

    return float(
        (
            first_confidence * first_duration
            + second_confidence * second_duration
        )
        / total_duration
    )


def _merge_same_speaker_intervals(
    entries: list[TimelineEntry],
    merge_gap_seconds: float,
) -> list[TimelineEntry]:
    """
    Merge adjacent intervals for one speaker.

    Intervals are merged when the next interval starts no more than
    merge_gap_seconds after the current interval ends. Overlapping intervals
    for the same speaker are also merged.
    """
    if not entries:
        return []

    ordered_entries = sorted(
        entries,
        key=lambda entry: (
            float(entry["start_time"]),
            float(entry["end_time"]),
        ),
    )

    merged: list[TimelineEntry] = [
        ordered_entries[0].copy()
    ]

    for current in ordered_entries[1:]:
        previous = merged[-1]

        gap = (
            float(current["start_time"])
            - float(previous["end_time"])
        )

        if gap <= merge_gap_seconds:
            previous_duration = (
                float(previous["end_time"])
                - float(previous["start_time"])
            )

            current_duration = (
                float(current["end_time"])
                - float(current["start_time"])
            )

            previous["confidence"] = _combine_confidences(
                first_confidence=previous["confidence"],
                second_confidence=current["confidence"],
                first_duration=previous_duration,
                second_duration=current_duration,
            )

            previous["end_time"] = max(
                float(previous["end_time"]),
                float(current["end_time"]),
            )

            previous["source_segment_ids"].extend(
                current["source_segment_ids"]
            )
        else:
            merged.append(current.copy())

    return merged


def build_speaker_timeline(
    tracked_candidates: list[Candidate],
    merge_gap_seconds: float = 0.0,
    label_prefix: str = "SPEAKER",
    include_rejected: bool = False,
) -> list[TimelineEntry]:
    """
    Build the final anonymous speaker timeline.

    Parameters
    ----------
    tracked_candidates:
        Output from track_speakers_over_time().

    merge_gap_seconds:
        Maximum gap allowed when merging consecutive intervals belonging to
        the same speaker. Start with 0.0 because the challenge uses precise
        Oracle VAD boundaries. A small value such as 0.02 or 0.05 seconds can
        be tested later.

    label_prefix:
        Prefix used for anonymous speaker labels.

    include_rejected:
        If False, candidates explicitly rejected by the assignment stage are
        excluded. Candidates without an assignment_accepted field are kept.

    Returns
    -------
    timeline:
        Chronological diarization intervals. Different speakers may have
        overlapping intervals.
    """
    if merge_gap_seconds < 0:
        raise ValueError(
            "merge_gap_seconds cannot be negative."
        )

    if not label_prefix.strip():
        raise ValueError("label_prefix cannot be empty.")

    if not tracked_candidates:
        return []

    entries_by_speaker: dict[int, list[TimelineEntry]] = {}

    for candidate in tracked_candidates:
        _validate_candidate(candidate)

        assignment_accepted = candidate.get(
            "assignment_accepted"
        )

        if (
            not include_rejected
            and assignment_accepted is False
        ):
            continue

        entry = _candidate_to_timeline_entry(
            candidate=candidate,
            label_prefix=label_prefix,
        )

        speaker_index = int(entry["speaker_index"])

        entries_by_speaker.setdefault(
            speaker_index,
            [],
        ).append(entry)

    timeline: list[TimelineEntry] = []

    for speaker_entries in entries_by_speaker.values():
        timeline.extend(
            _merge_same_speaker_intervals(
                entries=speaker_entries,
                merge_gap_seconds=merge_gap_seconds,
            )
        )

    timeline.sort(
        key=lambda entry: (
            float(entry["start_time"]),
            float(entry["end_time"]),
            int(entry["speaker_index"]),
        )
    )

    return timeline

def write_timeline_text(
    timeline: list[TimelineEntry],
    output_path: str,
) -> None:
    """
    Write a human-readable timeline for development and debugging.

    Output line format:
        start_time end_time speaker_label confidence
    """
    with open(output_path, "w", encoding="utf-8") as output_file:
        for entry in timeline:
            confidence = entry["confidence"]

            confidence_text = (
                f"{confidence:.6f}"
                if confidence is not None
                else "NA"
            )

            output_file.write(
                f"{entry['start_time']:.3f} "
                f"{entry['end_time']:.3f} "
                f"{entry['speaker_label']} "
                f"{confidence_text}\n"
            )