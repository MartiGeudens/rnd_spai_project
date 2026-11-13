"""
Hungarian overlap-assignment stage for the diarization pipeline.

Input:
    A list of candidate dictionaries produced by B2. Each candidate must contain:
        - segment_id: unique identifier
        - start_time: segment start time in seconds
        - end_time: segment end time in seconds
        - overlap_group: identifier shared by simultaneous separated sources
        - source_index: index of the separator output
        - speaker_scores: score against every B2 speaker cluster

    Higher speaker scores must indicate a better match.

Output:
    A copy of the candidate list with these additional fields:
        - assigned_speaker: assigned speaker-cluster index or None
        - assignment_score: score of the selected assignment
        - assignment_margin: difference from the next-best speaker score
        - assignment_accepted: whether the assignment passed the thresholds
        - assignment_method: "hungarian" or "independent"

Simultaneous candidates in the same overlap group are assigned to different
speaker clusters using the Hungarian algorithm.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


Candidate = dict[str, Any]


def _validate_candidate(candidate: Candidate) -> None:
    """Validate the required fields of one B2 candidate."""

    required_fields = {
        "segment_id",
        "start_time",
        "end_time",
        "overlap_group",
        "source_index",
        "speaker_scores",
    }

    missing_fields = required_fields.difference(candidate)

    if missing_fields:
        raise ValueError(
            f"Candidate '{candidate.get('segment_id', 'unknown')}' "
            f"is missing fields: {sorted(missing_fields)}"
        )

    start_time = float(candidate["start_time"])
    end_time = float(candidate["end_time"])

    if start_time < 0:
        raise ValueError("start_time cannot be negative.")

    if end_time <= start_time:
        raise ValueError(
            f"Invalid interval for '{candidate['segment_id']}': "
            f"{start_time} to {end_time}."
        )

    scores = np.asarray(
        candidate["speaker_scores"],
        dtype=np.float64,
    )

    if scores.ndim != 1:
        raise ValueError(
            f"speaker_scores for '{candidate['segment_id']}' "
            "must be a one-dimensional sequence."
        )

    if scores.size == 0:
        raise ValueError(
            f"speaker_scores for '{candidate['segment_id']}' cannot be empty."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            f"speaker_scores for '{candidate['segment_id']}' "
            "contain NaN or infinite values."
        )


def _calculate_margin(
    scores: np.ndarray,
    assigned_speaker: int,
) -> float:
    """
    Calculate the margin between the assigned score and the best alternative.

    A large positive margin indicates a confident assignment.
    """
    assigned_score = float(scores[assigned_speaker])

    if scores.size == 1:
        return float("inf")

    alternative_scores = np.delete(
        scores,
        assigned_speaker,
    )

    return assigned_score - float(np.max(alternative_scores))


def _store_assignment(
    candidate: Candidate,
    speaker_index: int,
    method: str,
    minimum_score: float | None,
    minimum_margin: float | None,
) -> Candidate:
    """Add assignment information to a candidate dictionary."""

    result = deepcopy(candidate)

    scores = np.asarray(
        result["speaker_scores"],
        dtype=np.float64,
    )

    selected_score = float(scores[speaker_index])
    margin = _calculate_margin(scores, speaker_index)

    score_passed = (
        minimum_score is None
        or selected_score >= minimum_score
    )

    margin_passed = (
        minimum_margin is None
        or margin >= minimum_margin
    )

    accepted = score_passed and margin_passed

    result["assigned_speaker"] = (
        int(speaker_index) if accepted else None
    )
    result["assignment_score"] = selected_score
    result["assignment_margin"] = margin
    result["assignment_accepted"] = accepted
    result["assignment_method"] = method

    return result


def _assign_one_group(
    candidates: list[Candidate],
    minimum_score: float | None,
    minimum_margin: float | None,
) -> list[Candidate]:
    """
    Assign all simultaneous sources in one overlap group.

    The Hungarian algorithm maximizes the total speaker score while ensuring
    that two simultaneous sources are not assigned to the same speaker.
    """
    if not candidates:
        return []

    number_of_sources = len(candidates)

    score_matrix = np.vstack(
        [
            np.asarray(
                candidate["speaker_scores"],
                dtype=np.float64,
            )
            for candidate in candidates
        ]
    )

    number_of_speakers = score_matrix.shape[1]

    if number_of_sources > number_of_speakers:
        raise ValueError(
            f"Overlap group '{candidates[0]['overlap_group']}' has "
            f"{number_of_sources} sources but only "
            f"{number_of_speakers} speaker clusters."
        )

    # scipy.optimize.linear_sum_assignment minimizes cost.
    # Negating the scores converts maximization into minimization.
    cost_matrix = -score_matrix

    source_indices, speaker_indices = linear_sum_assignment(
        cost_matrix
    )

    assignments_by_source = {
        int(source_index): int(speaker_index)
        for source_index, speaker_index in zip(
            source_indices,
            speaker_indices,
            strict=True,
        )
    }

    assigned_candidates: list[Candidate] = []

    for source_position, candidate in enumerate(candidates):
        speaker_index = assignments_by_source[source_position]

        assigned_candidates.append(
            _store_assignment(
                candidate=candidate,
                speaker_index=speaker_index,
                method="hungarian",
                minimum_score=minimum_score,
                minimum_margin=minimum_margin,
            )
        )

    return assigned_candidates


def assign_overlap_speakers(
    candidates: list[Candidate],
    minimum_score: float | None = None,
    minimum_margin: float | None = None,
) -> list[Candidate]:
    """
    Assign B2 candidates to speaker clusters.

    Candidates with the same overlap_group are assigned jointly using the
    Hungarian algorithm. Candidates without an overlap group are assigned
    independently to their highest-scoring speaker.

    Parameters
    ----------
    candidates:
        Candidate dictionaries produced by B2.

    minimum_score:
        Optional minimum accepted speaker score. Set to None to disable this
        threshold.

    minimum_margin:
        Optional required difference between the assigned score and the
        candidate's next-best speaker score.

    Returns
    -------
    assigned_candidates:
        Chronologically sorted candidate dictionaries with assignment fields.
    """
    if not candidates:
        return []

    for candidate in candidates:
        _validate_candidate(candidate)

    number_of_speakers = len(candidates[0]["speaker_scores"])

    for candidate in candidates:
        if len(candidate["speaker_scores"]) != number_of_speakers:
            raise ValueError(
                "All candidates must contain the same number "
                "of speaker scores."
            )

    grouped_candidates: dict[Any, list[Candidate]] = defaultdict(list)
    independent_candidates: list[Candidate] = []

    for candidate in candidates:
        overlap_group = candidate["overlap_group"]

        if overlap_group is None:
            independent_candidates.append(candidate)
        else:
            grouped_candidates[overlap_group].append(candidate)

    results: list[Candidate] = []

    # Process simultaneous sources jointly.
    for group_candidates in grouped_candidates.values():
        results.extend(
            _assign_one_group(
                candidates=group_candidates,
                minimum_score=minimum_score,
                minimum_margin=minimum_margin,
            )
        )

    # Process ordinary single-source segments independently.
    for candidate in independent_candidates:
        scores = np.asarray(
            candidate["speaker_scores"],
            dtype=np.float64,
        )

        best_speaker = int(np.argmax(scores))

        results.append(
            _store_assignment(
                candidate=candidate,
                speaker_index=best_speaker,
                method="independent",
                minimum_score=minimum_score,
                minimum_margin=minimum_margin,
            )
        )

    results.sort(
        key=lambda item: (
            float(item["start_time"]),
            float(item["end_time"]),
            int(item["source_index"]),
        )
    )

    return results