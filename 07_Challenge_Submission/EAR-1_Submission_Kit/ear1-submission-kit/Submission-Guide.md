# EAR-1 2026 Final Evaluation: Submission Format

[OpenBench competition #31](https://www.open-bench.net/community/competitions/31)

Submit one ZIP per task and microphone track. Put prediction files directly at the ZIP root. Do not include parent folders, audio, a README, or system files. Use the session IDs from your track's Eval package and cover every Eval session in that track.

| Track | Eval input | ZIP root | Metric |
|---|---|---|---|
| ESD-ON / D1 | D1 audio + Oracle VAD | One submission.rttm | DER |
| ESD-ON / R1 | R1 audio + Oracle VAD | One submission.rttm | DER |
| ESR-ON / D1 | D1 audio only | One .stm file per session | cpCER |
| ESR-ON / R1 | R1 audio only | One .stm file per session | cpCER |

## ESD-ON: RTTM

Put all sessions for that track in one submission.rttm. Use ten space-separated fields per row. Channel is 1. Use a real start time (in seconds, at least zero) and a strictly positive duration, not an end time. Every segment must satisfy 0 <= start < start + duration <= the corresponding audio duration. If inference uses padding, clip the output to the original audio duration. Use anonymous speaker labels consistently within each session. Overlapping speaker segments are allowed.

```text
SPEAKER EVAL001 1 0.43 2.11 <NA> <NA> spk01 <NA> <NA>
```

## ESR-ON: STM

Name each file <session>.stm, matching the session ID in its rows. Use UTF-8 without a BOM and one utterance per line. Each row has six fields: session ID, channel (1), anonymous speaker label, start time, end time, and transcript. The transcript is the last field and may contain spaces.

If you have timestamps, use seconds and require 0 <= start < end <= the corresponding audio duration. If inference uses padding, clip the output to the original audio duration. If you do not have timestamps, write `0 0` in columns 4 and 5. Keep each speaker's utterances in spoken order in the file. The 0 0 placeholder applies only to ESR-ON.

```text
EVAL001 1 spk01 0.43 2.54 Example transcript with timestamps
EVAL001 1 spk01 0 0 Example transcript without timestamps
```

These are two alternative examples, not two predictions for the same utterance.

## ESR-ON scoring and asterisks

Speaker matching is performed independently for each meeting. Final cpCER is the total number of character substitutions, deletions and insertions across all meetings divided by the total number of reference characters. Start and end times do not contribute to cpCER, but real timestamps must pass the recording-boundary checks above.

Asterisk (`*`) markers are removed from the reference transcripts before scoring. Other readable text in the same segment is retained. Submit complete recognition results without skipping any time intervals. No separate exclusion-interval list will be provided.

## Before uploading

Check your archive with unzip -l, then select the correct track on OpenBench and upload its ZIP. The four template ZIPs use placeholder data; replace it with your actual Eval predictions.

Each team may submit up to five times per track per day. The quota resets at 00:00 AoE (UTC-12). The leaderboard keeps the best valid score per track.

For help with an upload, include competition ID 31, the track, submission ID (if available), and the error message.
