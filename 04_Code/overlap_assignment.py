def assign_overlap_speakers(
    candidates: list[dict],
    minimum_score: float | None = None,
    minimum_margin: float | None = None,
) -> list
"""
    Assign simultaneous separated sources to different speaker clusters.

    Input:
        Candidate segments from B2, including:
        - start_time and end_time
        - overlap_group
        - source_index
        - speaker_scores

    Output:
        The same candidates with:
        - assigned_speaker
        - assignment_score
        - assignment_confidence
        - accepted
    """