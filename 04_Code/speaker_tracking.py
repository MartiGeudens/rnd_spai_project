"""
Viterbi speaker-tracking stage for the diarization pipeline.

Input:
    Candidate dictionaries produced by overlap_assignment.py. Each candidate
    must contain:
        - start_time and end_time
        - speaker_scores
        - source_index
        - optionally track_id
        - optionally assigned_speaker from the Hungarian stage

    Higher speaker scores must indicate a better match.

Output:
    A copy of the candidate list with these additional fields:
        - tracked_speaker: Viterbi-smoothed speaker-cluster index
        - tracked_label: formatted anonymous label, for example SPEAKER_03
        - tracking_score: original B2 score for the selected speaker
        - tracking_changed_assignment: whether Viterbi changed the local label

The Viterbi algorithm balances speaker-match scores against a penalty for
changing identity between consecutive observations in the same source track.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any

import numpy as np


Candidate = dict[str, Any]


def _scores_to_emission_costs(
    score_matrix: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Convert arbitrary higher-is-better scores into nonnegative costs.

    Scores are normalized separately for every candidate. The best speaker
    receives cost 0, while weaker matches receive larger costs.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    scores = np.asarray(score_matrix, dtype=np.float64)

    row_maximum = np.max(
        scores,
        axis=1,
        keepdims=True,
    )

    emission_costs = (
        row_maximum - scores
    ) / temperature

    return emission_costs


def _run_viterbi(
    emission_costs: np.ndarray,
    transition_costs: np.ndarray,
    initial_costs: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Find the minimum-cost state sequence using dynamic programming.

    Returns the selected speaker indices and the total path cost.
    """
    number_of_segments, number_of_speakers = emission_costs.shape

    accumulated_costs = np.full(
        (number_of_segments, number_of_speakers),
        np.inf,
        dtype=np.float64,
    )

    backpointers = np.zeros(
        (number_of_segments, number_of_speakers),
        dtype=np.int64,
    )

    if initial_costs is None:
        initial_costs = np.zeros(
            number_of_speakers,
            dtype=np.float64,
        )

    accumulated_costs[0] = (
        initial_costs + emission_costs[0]
    )

    for segment_index in range(1, number_of_segments):
        for current_speaker in range(number_of_speakers):
            candidate_costs = (
                accumulated_costs[segment_index - 1]
                + transition_costs[:, current_speaker]
            )

            best_previous_speaker = int(
                np.argmin(candidate_costs)
            )

            accumulated_costs[
                segment_index,
                current_speaker,
            ] = (
                candidate_costs[best_previous_speaker]
                + emission_costs[
                    segment_index,
                    current_speaker,
                ]
            )

            backpointers[
                segment_index,
                current_speaker,
            ] = best_previous_speaker

    final_speaker = int(
        np.argmin(accumulated_costs[-1])
    )

    total_path_cost = float(
        accumulated_costs[-1, final_speaker]
    )

    path = np.zeros(
        number_of_segments,
        dtype=np.int64,
    )

    path[-1] = final_speaker

    for segment_index in range(
        number_of_segments - 2,
        -1,
        -1,
    ):
        path[segment_index] = backpointers[
            segment_index + 1,
            path[segment_index + 1],
        ]

    return path, total_path_cost


def _build_transition_costs(
    number_of_speakers: int,
    switch_penalty: float,
) -> np.ndarray:
    """
    Create a transition-cost matrix.

    Staying with the same speaker costs zero. Changing speaker adds the
    configured switch penalty.
    """
    if switch_penalty < 0:
        raise ValueError("switch_penalty cannot be negative.")

    transition_costs = np.full(
        (number_of_speakers, number_of_speakers),
        switch_penalty,
        dtype=np.float64,
    )

    np.fill_diagonal(
        transition_costs,
        0.0,
    )

    return transition_costs


def _track_one_stream(
    candidates: list[Candidate],
    switch_penalty: float,
    temperature: float,
    use_hungarian_hint: bool,
    hungarian_hint_strength: float,
) -> tuple[list[Candidate], float]:
    """Apply Viterbi tracking to one chronological source stream."""

    ordered_candidates = sorted(
        candidates,
        key=lambda item: (
            float(item["start_time"]),
            float(item["end_time"]),
        ),
    )

    score_matrix = np.vstack(
        [
            np.asarray(
                candidate["speaker_scores"],
                dtype=np.float64,
            )
            for candidate in ordered_candidates
        ]
    )

    emission_costs = _scores_to_emission_costs(
        score_matrix=score_matrix,
        temperature=temperature,
    )

    number_of_speakers = score_matrix.shape[1]

    if use_hungarian_hint:
        for candidate_index, candidate in enumerate(
            ordered_candidates
        ):
            assigned_speaker = candidate.get("assigned_speaker")
            accepted = candidate.get(
                "assignment_accepted",
                False,
            )

            if assigned_speaker is not None and accepted:
                emission_costs[
                    candidate_index,
                    int(assigned_speaker),
                ] = max(
                    0.0,
                    emission_costs[
                        candidate_index,
                        int(assigned_speaker),
                    ]
                    - hungarian_hint_strength,
                )

    transition_costs = _build_transition_costs(
        number_of_speakers=number_of_speakers,
        switch_penalty=switch_penalty,
    )

    tracked_speakers, total_path_cost = _run_viterbi(
        emission_costs=emission_costs,
        transition_costs=transition_costs,
    )

    tracked_candidates: list[Candidate] = []

    for candidate, speaker_index in zip(
        ordered_candidates,
        tracked_speakers,
        strict=True,
    ):
        result = deepcopy(candidate)

        local_speaker = result.get("assigned_speaker")
        tracking_score = float(
            np.asarray(
                result["speaker_scores"],
                dtype=np.float64,
            )[speaker_index]
        )

        result["tracked_speaker"] = int(speaker_index)
        result["tracked_label"] = (
            f"SPEAKER_{speaker_index:02d}"
        )
        result["tracking_score"] = tracking_score
        result["tracking_changed_assignment"] = (
            local_speaker is not None
            and int(local_speaker) != int(speaker_index)
        )

        tracked_candidates.append(result)

    return tracked_candidates, total_path_cost


def track_speakers_over_time(
    assigned_candidates: list[Candidate],
    switch_penalty: float = 0.25,
    temperature: float = 1.0,
    use_hungarian_hint: bool = True,
    hungarian_hint_strength: float = 0.10,
) -> list[Candidate]:
    """
    Apply Viterbi temporal smoothing to Hungarian-assigned candidates.

    Candidates are grouped by track_id. If track_id is unavailable,
    source_index is used as a temporary fallback.

    Parameters
    ----------
    assigned_candidates:
        Output from assign_overlap_speakers().

    switch_penalty:
        Cost of changing speaker identity between consecutive observations.
        Larger values produce more stable labels.

    temperature:
        Scaling applied when converting B2 speaker scores into costs.
        Larger values reduce the influence of score differences.

    use_hungarian_hint:
        If True, accepted Hungarian assignments slightly reduce the emission
        cost of their assigned speaker.

    hungarian_hint_strength:
        Size of the cost reduction for an accepted Hungarian assignment.

    Returns
    -------
    tracked_candidates:
        Chronologically sorted candidates with Viterbi-smoothed labels.
    """
    if not assigned_candidates:
        return []

    if switch_penalty < 0:
        raise ValueError("switch_penalty cannot be negative.")

    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    if hungarian_hint_strength < 0:
        raise ValueError(
            "hungarian_hint_strength cannot be negative."
        )

    tracks: dict[Any, list[Candidate]] = defaultdict(list)

    expected_number_of_speakers: int | None = None

    for candidate in assigned_candidates:
        if "speaker_scores" not in candidate:
            raise ValueError(
                f"Candidate "
                f"'{candidate.get('segment_id', 'unknown')}' "
                "does not contain speaker_scores."
            )

        if "source_index" not in candidate:
            raise ValueError(
                f"Candidate "
                f"'{candidate.get('segment_id', 'unknown')}' "
                "does not contain source_index."
            )

        if "start_time" not in candidate or "end_time" not in candidate:
            raise ValueError(
                f"Candidate "
                f"'{candidate.get('segment_id', 'unknown')}' "
                "does not contain valid timing information."
            )

        scores = np.asarray(
            candidate["speaker_scores"],
            dtype=np.float64,
        )

        if scores.ndim != 1 or scores.size == 0:
            raise ValueError(
                "Every candidate must contain a nonempty "
                "one-dimensional speaker_scores sequence."
            )

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                f"Candidate "
                f"'{candidate.get('segment_id', 'unknown')}' "
                "nfinite speaker scores."
            )

        if expected_number_of_speakers is None:
            expected_number_of_speakers = int(scores.size)
        elif scores.size != expected_number_of_speakers:
            raise ValueError(
                "All candidates must contain the same number "
                "of speaker scores."
            )

        track_id = candidate.get("track_id")

        if track_id is None:
            track_key = candidate["source_index"]
        else:
            track_key = track_id

        tracks[track_key].append(candidate)

    tracked_results: list[Candidate] = []

    for track_key, track_candidates in tracks.items():
        tracked_track, total_cost = _track_one_stream(
            candidates=track_candidates,
            switch_penalty=switch_penalty,
            temperature=temperature,
            use_hungarian_hint=use_hungarian_hint,
            hungarian_hint_strength=hungarian_hint_strength,
        )

        for candidate in tracked_track:
            candidate["track_id"] = track_key
            candidate["track_path_cost"] = total_cost

        tracked_results.extend(tracked_track)

    tracked_results.sort(
        key=lambda item: (
            float(item["start_time"]),
            float(item["end_time"]),
            int(item["source_index"]),
        )
    )

    return tracked_results