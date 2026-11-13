def build_speaker_timeline(
    tracked_candidates: list[dict],
    merge_gap_seconds: float = 0.05,
) -> list
"""
    Convert tracked candidates into anonymous speaker intervals.

    Input:
        Chronological candidates with final tracked speaker labels.

    Output:
        Timeline entries containing:
        - start_time
        - end_time
        - speaker_label
        - confidence
    """