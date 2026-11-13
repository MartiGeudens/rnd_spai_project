def track_speakers_over_time(
    assigned_candidates: list[dict],
    switch_penalty: float = 0.25,
) -> list
"""
    Smooth speaker labels across chronological segments.

    Input:
        Hungarian-assigned candidates and their full speaker-score vectors.

    Output:
        Candidates with:
        - tracked_speaker
        - tracking_cost
        - tracking_confidence
    """