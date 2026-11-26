# Speaker candidate tests (main.py up to B2)

Generated 2026-11-26T08:46 by `scripts/candidate_test_report.py` from `b2_der_results.csv` and the saved pipeline outputs.

## Setup

- `main.py` runs up to the candidate list (`--stop-after b2`); the assignment, tracking and timeline steps after it are not run.
- Input: the D1 or R1 recording resampled to 16 kHz, and the Oracle VAD from the track's TextGrid.
- B1: overlap detector threshold 0.5; Wiener filter at 16 kHz, gain floor 0.3; SepFormer `speechbrain/sepformer-whamr16k` on every detected overlap region, context 0.5 s.
- Speaker models: UBM `ubm_512.pkl`.
- Scored labelling: every candidate gets its clustering label, or, when it has none (gap stretches; streams in stream mode "score"), the speaker with the highest score. Streams of one overlap region are not assigned jointly and labels are not smoothed over time, so two streams of one region can get the same label.
- Scoring: `evaluate.py` (zero collar, overlap scored) against the same reference files as `results/der_results.csv`. The team rows below come from that file (their own pipeline) and are shown for comparison.
- Each B1 result is computed once per recording; all variants of a recording use the same B1 output.

Variants:

| Variant | B2 settings |
|---|---|
| V0 | current B2 defaults (BIC lambda 1, readapt, theta 0, 2-8 speakers, streams clustered) |
| V1 | average-linkage clustering |
| V2 | average-linkage clustering, BIC lambda 2 |
| V3 | as V2, streams scored only |
| V4 | as V2 with the reference speaker count (diagnostic, not a valid system) |

Team rows (from the descriptions in `results/der_results.csv`):

| Row | System |
|---|---|
| row 0 | all speech labelled as one speaker |
| row 1 | MFCC windows (1.5 s), AHC |
| row 3 | row 1 + GMM resegmentation (Viterbi) + Wiener filter (gain floor 0.3) |
| row 4a | row 3 + overlap detector, second-best GMM as the second speaker |
| row 4b | row 3 + overlap detector + SepFormer + Hungarian assignment |

## DER per recording (%)

Team rows from `results/der_results.csv`; V-columns from `results/b2_der_results.csv`.

### D1

| Recording | row 0 | row 1 | row 3 | row 4a | row 4b | V0 | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | 47.3 | 53.1 | 49.4 | 48.8 | 49.0 | 36.3 | – | 36.7 | 35.1 | – |
| 20260908-2 | 48.4 | 56.4 | 41.4 | 38.4 | 38.1 | 37.2 | – | 36.9 | 36.7 | – |
| 20260923-2 | 48.1 | 37.4 | 26.0 | 40.7 | 40.7 | 36.8 | 36.8 | 34.9 | 34.3 | 36.8 |
| 20260924-5 | 60.8 | 64.4 | 56.6 | 53.5 | 53.5 | 65.2 | – | 50.2 | 48.6 | – |
| 20260923-1 | 47.6 | 55.9 | 22.2 | 25.2 | 25.0 | 38.5 | – | 37.7 | 37.6 | – |
| 20260923-5 | 46.1 | 24.0 | 13.4 | 16.7 | 16.7 | 15.7 | – | 15.8 | 15.7 | – |
| 20260924-2 | 56.5 | 49.0 | 17.0 | 24.5 | 25.7 | 53.5 | – | 53.5 | 52.8 | – |
| **Tune, pooled** | 51.5 | 54.2 | 44.3 | 45.3 | 45.2 | 44.6 | – | 40.1 | 39.2 | – |
| **Hold-out, pooled** | 50.0 | 42.2 | 17.4 | 21.9 | 22.3 | 35.3 | – | 35.1 | 34.8 | – |

### R1

| Recording | row 0 | row 1 | row 3 | row 4a | row 4b | V0 | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | 47.3 | 57.0 | 41.8 | 39.5 | 39.9 | 36.3 | – | 36.8 | 34.3 | – |
| 20260908-2 | 48.4 | 59.9 | 49.3 | 45.2 | 46.5 | 37.1 | – | 36.9 | 35.7 | – |
| 20260923-2 | 47.9 | 47.9 | 31.3 | 40.6 | 40.8 | 42.7 | 42.7 | 46.1 | 46.1 | 43.1 |
| 20260924-5 | 60.9 | 61.0 | 60.9 | 57.9 | 58.1 | 61.7 | – | 49.8 | 48.1 | – |
| 20260923-1 | 47.4 | 60.6 | 60.3 | 61.5 | 61.5 | 43.1 | – | 43.0 | 43.1 | – |
| 20260923-5 | 46.1 | 24.1 | 28.0 | 29.2 | 30.5 | 36.4 | – | 36.8 | 37.3 | – |
| 20260924-2 | 56.5 | 47.6 | 39.2 | 41.1 | 41.5 | 51.5 | – | 51.7 | 51.0 | – |
| **Tune, pooled** | 51.5 | 57.2 | 47.3 | 46.5 | 47.1 | 44.7 | – | 42.2 | 40.8 | – |
| **Hold-out, pooled** | 49.9 | 43.3 | 41.8 | 43.3 | 43.8 | 43.5 | – | 43.7 | 43.6 | – |

## Error breakdown, pooled (%)

| Variant | Track | Sessions | DER | Miss | False alarm | Confusion | Speaker time (s) |
|---|---|---|---|---|---|---|---|
| V0 | D1 | 20260923-2 | 36.8 | 12.0 | 0.1 | 24.7 | 1358 |
| V1 | D1 | 20260923-2 | 36.8 | 12.0 | 0.1 | 24.7 | 1358 |
| V2 | D1 | 20260923-2 | 34.9 | 11.9 | 0.2 | 22.8 | 1358 |
| V3 | D1 | 20260923-2 | 34.3 | 11.1 | 2.1 | 21.1 | 1358 |
| V4 | D1 | 20260923-2 | 36.8 | 11.9 | 0.5 | 24.3 | 1358 |
| V0 | D1 | holdout | 35.3 | 4.0 | 1.7 | 29.6 | 3832 |
| V2 | D1 | holdout | 35.1 | 4.0 | 1.7 | 29.3 | 3832 |
| V3 | D1 | holdout | 34.8 | 3.9 | 1.5 | 29.4 | 3832 |
| V0 | D1 | tune | 44.6 | 22.5 | 0.2 | 21.9 | 6978 |
| V2 | D1 | tune | 40.1 | 22.4 | 0.2 | 17.5 | 6978 |
| V3 | D1 | tune | 39.2 | 21.0 | 0.9 | 17.3 | 6978 |
| V0 | R1 | 20260923-2 | 42.7 | 10.6 | 1.9 | 30.2 | 1355 |
| V1 | R1 | 20260923-2 | 42.7 | 10.6 | 1.9 | 30.2 | 1355 |
| V2 | R1 | 20260923-2 | 46.1 | 9.7 | 4.8 | 31.6 | 1355 |
| V3 | R1 | 20260923-2 | 46.1 | 10.0 | 4.8 | 31.3 | 1355 |
| V4 | R1 | 20260923-2 | 43.1 | 10.7 | 2.5 | 29.9 | 1355 |
| V0 | R1 | holdout | 43.5 | 4.2 | 1.2 | 38.0 | 3827 |
| V2 | R1 | holdout | 43.7 | 4.2 | 1.4 | 38.0 | 3827 |
| V3 | R1 | holdout | 43.6 | 4.2 | 1.4 | 38.1 | 3827 |
| V0 | R1 | tune | 44.7 | 22.2 | 0.5 | 21.9 | 6967 |
| V2 | R1 | tune | 42.2 | 21.9 | 1.1 | 19.2 | 6967 |
| V3 | R1 | tune | 40.8 | 20.4 | 1.4 | 19.0 | 6967 |

## Per recording and variant

Speakers: found by the clustering / in the reference. Largest label: share of the labelled speaker time that carries the most frequent label. Candidates: solo pieces / separated streams / gap stretches.

| Session | Track | Variant | DER | Miss | FA | Conf. | Speakers | Largest label (%) | Candidates | B2 time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | V0 | 36.3 | 19.4 | 0.1 | 16.8 | 2 / 4 | 54.7 | 816 / 504 / 452 | 2.1 |
| 20260908-1 | D1 | V2 | 36.7 | 19.4 | 0.1 | 17.1 | 2 / 4 | 53.7 | 792 / 504 / 452 | 2.1 |
| 20260908-1 | D1 | V3 | 35.1 | 18.1 | 1.0 | 16.0 | 2 / 4 | 55.0 | 792 / 504 / 452 | 1.3 |
| 20260908-2 | D1 | V0 | 37.2 | 22.7 | 0.5 | 14.1 | 2 / 4 | 61.6 | 995 / 674 / 592 | 3.4 |
| 20260908-2 | D1 | V2 | 36.9 | 22.5 | 0.5 | 14.0 | 2 / 4 | 62.3 | 948 / 674 / 592 | 3.3 |
| 20260908-2 | D1 | V3 | 36.7 | 22.0 | 0.5 | 14.3 | 2 / 4 | 61.0 | 948 / 674 / 592 | 2.0 |
| 20260923-2 | D1 | V0 | 36.8 | 12.0 | 0.1 | 24.7 | 2 / 4 | 56.1 | 650 / 1046 / 860 | 2.2 |
| 20260923-2 | D1 | V1 | 36.8 | 12.0 | 0.1 | 24.7 | 2 / 4 | 56.1 | 650 / 1046 / 860 | 2.2 |
| 20260923-2 | D1 | V2 | 34.9 | 11.9 | 0.2 | 22.8 | 2 / 4 | 55.4 | 537 / 1046 / 860 | 2.0 |
| 20260923-2 | D1 | V3 | 34.3 | 11.1 | 2.1 | 21.1 | 2 / 4 | 54.6 | 537 / 1046 / 860 | 0.7 |
| 20260923-2 | D1 | V4 | 36.8 | 11.9 | 0.5 | 24.3 | 4 / 4 | 54.5 | 537 / 1046 / 860 | 1.9 |
| 20260924-5 | D1 | V0 | 65.2 | 32.3 | 0.0 | 32.9 | 2 / 8 | 83.4 | 779 / 464 / 399 | 1.7 |
| 20260924-5 | D1 | V2 | 50.2 | 32.1 | 0.0 | 18.1 | 2 / 8 | 58.2 | 733 / 464 / 399 | 1.5 |
| 20260924-5 | D1 | V3 | 48.6 | 29.1 | 0.5 | 18.9 | 2 / 8 | 55.7 | 733 / 464 / 399 | 1.0 |
| 20260923-1 | D1 | V0 | 38.5 | 8.6 | 0.2 | 29.7 | 2 / 4 | 73.0 | 790 / 276 / 256 | 1.1 |
| 20260923-1 | D1 | V2 | 37.7 | 8.6 | 0.3 | 28.7 | 2 / 4 | 68.7 | 643 / 276 / 256 | 0.9 |
| 20260923-1 | D1 | V3 | 37.6 | 8.2 | 0.5 | 29.0 | 2 / 4 | 68.2 | 643 / 276 / 256 | 0.8 |
| 20260923-5 | D1 | V0 | 15.7 | 0.0 | 0.8 | 14.8 | 2 / 4 | 52.6 | 1027 / 232 / 224 | 1.7 |
| 20260923-5 | D1 | V2 | 15.8 | 0.0 | 0.9 | 14.9 | 2 / 4 | 51.9 | 808 / 232 / 224 | 1.3 |
| 20260923-5 | D1 | V3 | 15.7 | 0.0 | 0.7 | 15.0 | 2 / 4 | 51.8 | 808 / 232 / 224 | 1.3 |
| 20260924-2 | D1 | V0 | 53.5 | 3.9 | 4.0 | 45.6 | 2 / 7 | 84.8 | 795 / 506 / 472 | 1.3 |
| 20260924-2 | D1 | V2 | 53.5 | 4.0 | 3.9 | 45.6 | 2 / 7 | 86.5 | 724 / 506 / 472 | 1.2 |
| 20260924-2 | D1 | V3 | 52.8 | 4.0 | 3.4 | 45.4 | 2 / 7 | 87.2 | 724 / 506 / 472 | 0.9 |
| 20260908-1 | R1 | V0 | 36.3 | 19.2 | 0.4 | 16.7 | 2 / 4 | 56.8 | 836 / 478 / 432 | 2.1 |
| 20260908-1 | R1 | V2 | 36.8 | 19.2 | 0.4 | 17.2 | 2 / 4 | 56.3 | 804 / 478 / 432 | 2.0 |
| 20260908-1 | R1 | V3 | 34.3 | 16.9 | 1.0 | 16.4 | 2 / 4 | 58.9 | 804 / 478 / 432 | 1.4 |
| 20260908-2 | R1 | V0 | 37.1 | 22.8 | 0.2 | 14.1 | 2 / 4 | 60.9 | 1001 / 586 / 520 | 2.6 |
| 20260908-2 | R1 | V2 | 36.9 | 22.7 | 0.2 | 14.1 | 2 / 4 | 64.3 | 966 / 586 / 520 | 2.4 |
| 20260908-2 | R1 | V3 | 35.7 | 21.8 | 0.5 | 13.5 | 2 / 4 | 64.8 | 966 / 586 / 520 | 1.6 |
| 20260923-2 | R1 | V0 | 42.7 | 10.6 | 1.9 | 30.2 | 2 / 4 | 87.8 | 807 / 806 / 628 | 1.9 |
| 20260923-2 | R1 | V1 | 42.7 | 10.6 | 1.9 | 30.2 | 2 / 4 | 87.8 | 807 / 806 / 628 | 1.9 |
| 20260923-2 | R1 | V2 | 46.1 | 9.7 | 4.8 | 31.6 | 2 / 4 | 83.4 | 754 / 806 / 628 | 1.8 |
| 20260923-2 | R1 | V3 | 46.1 | 10.0 | 4.8 | 31.3 | 2 / 4 | 83.1 | 754 / 806 / 628 | 1.1 |
| 20260923-2 | R1 | V4 | 43.1 | 10.7 | 2.5 | 29.9 | 4 / 4 | 60.7 | 754 / 806 / 628 | 1.8 |
| 20260924-5 | R1 | V0 | 61.7 | 32.4 | 0.0 | 29.3 | 2 / 8 | 96.6 | 799 / 454 / 402 | 1.7 |
| 20260924-5 | R1 | V2 | 49.8 | 32.0 | 0.0 | 17.8 | 2 / 8 | 63.0 | 743 / 454 / 402 | 1.5 |
| 20260924-5 | R1 | V3 | 48.1 | 29.0 | 0.4 | 18.7 | 2 / 8 | 60.3 | 743 / 454 / 402 | 1.0 |
| 20260923-1 | R1 | V0 | 43.1 | 8.8 | 0.7 | 33.6 | 2 / 4 | 88.2 | 791 / 168 / 152 | 1.1 |
| 20260923-1 | R1 | V2 | 43.0 | 8.8 | 0.9 | 33.4 | 2 / 4 | 88.0 | 738 / 168 / 152 | 1.0 |
| 20260923-1 | R1 | V3 | 43.1 | 8.8 | 0.9 | 33.4 | 2 / 4 | 88.0 | 738 / 168 / 152 | 0.9 |
| 20260923-5 | R1 | V0 | 36.4 | 0.0 | 0.6 | 35.8 | 2 / 4 | 88.7 | 1039 / 212 / 198 | 1.7 |
| 20260923-5 | R1 | V2 | 36.8 | 0.0 | 1.1 | 35.6 | 2 / 4 | 88.0 | 901 / 212 / 198 | 1.4 |
| 20260923-5 | R1 | V3 | 37.3 | 0.0 | 1.6 | 35.7 | 2 / 4 | 87.6 | 901 / 212 / 198 | 1.4 |
| 20260924-2 | R1 | V0 | 51.5 | 4.5 | 2.3 | 44.7 | 2 / 7 | 88.0 | 782 / 264 / 248 | 1.2 |
| 20260924-2 | R1 | V2 | 51.7 | 4.5 | 2.3 | 45.0 | 2 / 7 | 88.0 | 699 / 264 / 248 | 1.0 |
| 20260924-2 | R1 | V3 | 51.0 | 4.3 | 1.6 | 45.1 | 2 / 7 | 88.6 | 699 / 264 / 248 | 1.0 |

## Overlap detection and B1 per recording

Precision: share of the detected overlap time that is reference overlap (two or more speakers). Recall: share of the reference overlap time that was detected.

| Session | Track | Regions | Detected (s) | Reference overlap (s) | Precision | Recall | Separated regions | Wiener (min) | SepFormer (min) | B1 total (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | 252 | 167 | 277 | 0.66 | 0.40 | 252 | 0.1 | 5.4 | 5.5 |
| 20260908-2 | D1 | 337 | 210 | 453 | 0.81 | 0.37 | 337 | 0.1 | 7.2 | 7.4 |
| 20260923-2 | D1 | 523 | 331 | 153 | 0.23 | 0.50 | 523 | 0.1 | 13.9 | 14.0 |
| 20260924-5 | D1 | 232 | 175 | 479 | 0.76 | 0.28 | 232 | 0.1 | 4.3 | 4.5 |
| 20260923-1 | D1 | 138 | 63 | 96 | 0.34 | 0.22 | 138 | 0.1 | 2.1 | 2.2 |
| 20260923-5 | D1 | 116 | 46 | 0 | 0.00 | 0.00 | 116 | 0.1 | 1.7 | 1.8 |
| 20260924-2 | D1 | 253 | 114 | 58 | 0.14 | 0.27 | 253 | 0.1 | 3.8 | 3.9 |
| 20260908-1 | R1 | 239 | 152 | 277 | 0.68 | 0.37 | 239 | 0.1 | 5.1 | 5.2 |
| 20260908-2 | R1 | 293 | 185 | 453 | 0.83 | 0.34 | 293 | 0.1 | 6.0 | 6.3 |
| 20260923-2 | R1 | 403 | 208 | 152 | 0.26 | 0.36 | 403 | 0.1 | 7.9 | 8.1 |
| 20260924-5 | R1 | 227 | 174 | 475 | 0.77 | 0.28 | 227 | 0.1 | 4.2 | 4.4 |
| 20260923-1 | R1 | 84 | 34 | 96 | 0.04 | 0.01 | 84 | 0.1 | 1.2 | 1.3 |
| 20260923-5 | R1 | 106 | 39 | 0 | 0.00 | 0.00 | 106 | 0.1 | 1.5 | 1.6 |
| 20260924-2 | R1 | 132 | 49 | 58 | 0.15 | 0.12 | 132 | 0.1 | 1.8 | 2.0 |

## Observations

### All 7 dev sessions, D1 and R1, variants V0, V2 and V3

- In all 42 runs the clustering ends at 2 speakers, the lower limit of the speaker count. The reference has
  4 speakers in five sessions, 7 in 20260924-2 and 8 in 20260924-5.
- Tune, pooled: V3 has the lowest DER on both tracks (D1 39.2 %, R1 40.8 %), then V2 (40.1 %, 42.2 %) and
  V0 (44.6 %, 44.7 %). Most of the difference comes from 20260924-5 (D1 65.2 → 48.6 %, R1 61.7 → 48.1 %), where
  V0 puts 83 % (D1) and 97 % (R1) of the labelled speaker time on one label. On the other three tune
  recordings V3 differs from V0 by −2.5 to +3.4 points.
- Hold-out, pooled: V0, V2 and V3 are within 0.5 points of each other (D1 34.8–35.3 %, R1 43.5–43.7 %).
- V3 compared with V2 (tune, pooled): miss 22.4 → 21.0 % (D1) and 21.9 → 20.4 % (R1); false alarm
  0.2 → 0.9 % and 1.1 → 1.4 %.
- Miss is 20–23 % on tune and about 4 % on hold-out (pooled). Reference overlap per recording is 152–479 s in
  the tune sessions and 0–96 s in the hold-out sessions; 20260923-5 has no reference overlap.
- Confusion, pooled: D1 17.3–21.9 % (tune) and 29.3–29.6 % (hold-out); R1 19.0–21.9 % and 38.0–38.1 %. On R1 one
  label carries about 88 % (87.6–88.7 %) of the labelled speaker time in each hold-out recording.
- Overlap detection: precision 0.66–0.83 and recall 0.28–0.40 on 20260908-1, 20260908-2 and 20260924-5, where
  less than the reference overlap is detected; 0.23–0.26 and 0.36–0.50 on 20260923-2. Hold-out: precision
  0.00–0.34 and recall 0.00–0.27; on 20260923-1 R1 precision 0.04 and recall 0.01 (D1: 0.34 and 0.22).
- Compared with the team's rows (pooled): V3 is below row 3 on tune (D1 39.2 vs 44.3 %, R1 40.8 vs 47.3 %),
  above it on hold-out D1 (34.8 vs 17.4 %) and close to it on hold-out R1 (43.6 vs 41.8 %).
- Run time: 104 min in total, including scoring, for the 12 recordings not run before (B1 and three B2
  variants each). B1 takes 1.3–14.0 min per recording, almost all of it SepFormer; B2 0.7–3.4 min per
  variant.

### 20260923-2, D1 and R1, variants V0–V4

- Confusion is the largest error: 21–25 % on D1 and 30–32 % on R1. With the reference speaker count given to
  the clustering (V4) it stays at 24.3 % (D1) and 29.9 % (R1).
- Miss stays close to that of the one-speaker labelling (row 0: 12.0 % D1, 11.9 % R1): 11.1–12.0 % on D1 and
  9.7–10.7 % on R1. On D1 the two streams of a separated region get different labels in 1–4 % of the 523 regions
  (V0–V2, V4) and in 14 % with stream mode "score" (V3). Most regions with two different labels are not
  reference overlap (V3: 40 s with two labels, 12 s of it reference overlap).
- On R1 the two streams get different labels more often (18–48 % of the 403 regions), again mostly outside
  reference overlap (V2: 95 s, 30 s of it reference overlap); false alarm rises to 1.9–4.8 %.
- The overlap detector marks 331 s (D1) and 208 s (R1) as overlap; the reference has 153 s and 152 s
  (precision 0.23 and 0.26, recall 0.50 and 0.36). These regions are taken out of the solo speech: of about
  1195 s of speech, solo pieces cover 696 s (D1) and 880 s (R1), separated regions 331 s and 208 s, and the
  remaining stretches (gap candidates, labelled by best score) 168 s and 105 s.
- Average linkage (V1) gives the same labelling as readapt (V0) on both tracks: both end in the same
  two-speaker split, at the lower limit of 2 speakers.
- BIC λ 2 (V2) lowers DER on D1 (36.8 → 34.9 %) and raises it on R1 (42.7 → 46.1 %).
- One label carries 83–88 % of the labelled speaker time on R1 (V0–V3) and 55–56 % on D1.
- On this recording the team's row 3 (MFCC windows, AHC, GMM resegmentation, Wiener) has 26.0 % (D1) and
  31.3 % (R1); row 4b has 40.7 % and 40.8 %.
- Run time: B1 14.0 min (D1) and 8.1 min (R1), of which SepFormer 13.9 and 7.9 min; B2 0.7–2.2 min per variant.
