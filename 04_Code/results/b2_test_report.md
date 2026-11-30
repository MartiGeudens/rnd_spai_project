# Speaker candidate tests (main.py up to B2)

Generated 2026-11-30T03:05 by `scripts/candidate_test_report.py` from `b2_der_results.csv` and the saved pipeline outputs.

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
| V5 | as V2, stop threshold relative to the recording (theta -0.1), 1-10 speakers |
| V6 | as V3, stop threshold relative to the recording (theta -0.1), 1-10 speakers |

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

| Recording | row 0 | row 1 | row 3 | row 4a | row 4b | V0 | V1 | V2 | V3 | V4 | V5 | V6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | 47.3 | 53.1 | 49.7 | 48.6 | 47.7 | 36.3 | – | 35.6 | 33.0 | 35.5 | 35.4 | 33.6 |
| 20260908-2 | 48.4 | 56.4 | 40.8 | 37.8 | 38.2 | 38.2 | – | 38.4 | 37.0 | 38.4 | 38.4 | 37.6 |
| 20260923-2 | 48.1 | 37.4 | 26.2 | 40.3 | 40.3 | 36.4 | 36.4 | 34.5 | 33.9 | 36.1 | 36.1 | 35.5 |
| 20260924-5 | 60.8 | 64.6 | 56.1 | 50.9 | 52.0 | 65.5 | – | 51.0 | 49.0 | 59.5 | 56.1 | 54.5 |
| 20260923-1 | 47.6 | 55.9 | 22.4 | 25.5 | 25.7 | 47.0 | – | 38.7 | 38.6 | 28.4 | 28.4 | 28.4 |
| 20260923-5 | 46.1 | 24.0 | 13.4 | 17.1 | 17.1 | 15.4 | – | 14.7 | 14.8 | 5.3 | 5.3 | 5.6 |
| 20260924-2 | 56.5 | 47.9 | 26.6 | 34.1 | 34.7 | 52.3 | – | 53.9 | 52.4 | 22.9 | 22.9 | 22.5 |
| **Tune, pooled** | 51.5 | 54.2 | 44.1 | 44.2 | 44.5 | 44.9 | – | 40.5 | 38.8 | 43.1 | 42.1 | 40.9 |
| **Hold-out, pooled** | 50.0 | 41.9 | 20.6 | 25.3 | 25.6 | 37.5 | – | 35.1 | 34.6 | 18.3 | 18.3 | 18.3 |

### R1

| Recording | row 0 | row 1 | row 3 | row 4a | row 4b | V0 | V1 | V2 | V3 | V4 | V5 | V6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | 47.3 | 57.0 | 42.1 | 39.1 | 39.1 | 36.1 | – | 36.9 | 34.9 | 37.7 | 38.0 | 35.9 |
| 20260908-2 | 48.4 | 59.9 | 50.8 | 45.1 | 46.2 | 37.4 | – | 37.5 | 36.2 | 43.1 | 37.0 | 37.1 |
| 20260923-2 | 47.9 | 47.6 | 32.9 | 41.8 | 41.6 | 51.3 | 51.3 | 51.0 | 46.4 | 49.3 | 37.4 | 32.5 |
| 20260924-5 | 60.9 | 61.0 | 61.1 | 57.6 | 57.5 | 61.5 | – | 49.4 | 47.8 | 58.8 | 58.0 | 51.2 |
| 20260923-1 | 47.4 | 41.1 | 48.6 | 52.6 | 52.6 | 38.2 | – | 37.9 | 38.0 | 13.9 | 15.3 | 15.2 |
| 20260923-5 | 46.1 | 20.8 | 24.4 | 25.6 | 26.4 | 35.6 | – | 35.7 | 36.1 | 2.9 | 3.1 | 3.2 |
| 20260924-2 | 56.5 | 47.6 | 39.5 | 42.6 | 42.6 | 51.3 | – | 51.5 | 50.3 | 17.2 | 17.6 | 16.9 |
| **Tune, pooled** | 51.5 | 57.2 | 48.2 | 46.6 | 46.9 | 46.4 | – | 43.2 | 41.0 | 47.4 | 43.0 | 39.8 |
| **Hold-out, pooled** | 49.9 | 36.0 | 37.0 | 39.7 | 40.0 | 41.6 | – | 41.6 | 41.4 | 11.1 | 11.7 | 11.5 |

## Error breakdown, pooled (%)

| Variant | Track | Sessions | DER | Miss | False alarm | Confusion | Speaker time (s) |
|---|---|---|---|---|---|---|---|
| V1 | D1 | 20260923-2 | 36.4 | 12.0 | 0.1 | 24.3 | 1358 |
| V0 | D1 | holdout | 37.5 | 4.2 | 1.3 | 32.0 | 3832 |
| V2 | D1 | holdout | 35.1 | 4.0 | 1.5 | 29.6 | 3832 |
| V3 | D1 | holdout | 34.6 | 3.8 | 1.6 | 29.2 | 3832 |
| V4 | D1 | holdout | 18.3 | 4.0 | 1.9 | 12.4 | 3832 |
| V5 | D1 | holdout | 18.3 | 4.0 | 1.9 | 12.5 | 3832 |
| V6 | D1 | holdout | 18.3 | 3.8 | 2.5 | 12.0 | 3832 |
| V0 | D1 | tune | 44.9 | 22.6 | 0.2 | 22.1 | 6978 |
| V2 | D1 | tune | 40.5 | 22.6 | 0.2 | 17.7 | 6978 |
| V3 | D1 | tune | 38.8 | 20.6 | 1.0 | 17.2 | 6978 |
| V4 | D1 | tune | 43.1 | 22.3 | 0.3 | 20.5 | 6978 |
| V5 | D1 | tune | 42.1 | 22.3 | 0.3 | 19.5 | 6978 |
| V6 | D1 | tune | 40.9 | 19.3 | 1.8 | 19.8 | 6978 |
| V1 | R1 | 20260923-2 | 51.3 | 11.5 | 2.5 | 37.3 | 1355 |
| V0 | R1 | holdout | 41.6 | 4.2 | 1.0 | 36.4 | 3827 |
| V2 | R1 | holdout | 41.6 | 4.2 | 0.9 | 36.4 | 3827 |
| V3 | R1 | holdout | 41.4 | 4.2 | 0.7 | 36.5 | 3827 |
| V4 | R1 | holdout | 11.1 | 4.0 | 1.9 | 5.1 | 3827 |
| V5 | R1 | holdout | 11.7 | 4.1 | 2.0 | 5.6 | 3827 |
| V6 | R1 | holdout | 11.5 | 4.0 | 1.8 | 5.7 | 3827 |
| V0 | R1 | tune | 46.4 | 22.4 | 0.6 | 23.3 | 6967 |
| V2 | R1 | tune | 43.2 | 22.1 | 0.8 | 20.3 | 6967 |
| V3 | R1 | tune | 41.0 | 20.3 | 1.6 | 19.2 | 6967 |
| V4 | R1 | tune | 47.4 | 21.9 | 0.8 | 24.7 | 6967 |
| V5 | R1 | tune | 43.0 | 21.9 | 0.9 | 20.2 | 6967 |
| V6 | R1 | tune | 39.8 | 19.1 | 2.3 | 18.4 | 6967 |

## Per recording and variant

Speakers: found by the clustering / in the reference. Largest label: share of the labelled speaker time that carries the most frequent label. Candidates: solo pieces / separated streams / gap stretches.

| Session | Track | Variant | DER | Miss | FA | Conf. | Speakers | Largest label (%) | Candidates | B2 time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | V0 | 36.3 | 19.5 | 0.1 | 16.7 | 2 / 4 | 53.7 | 807 / 494 / 445 | 1.6 |
| 20260908-1 | D1 | V2 | 35.6 | 19.4 | 0.2 | 16.0 | 2 / 4 | 60.4 | 781 / 494 / 445 | 1.5 |
| 20260908-1 | D1 | V3 | 33.0 | 17.3 | 1.3 | 14.4 | 2 / 4 | 63.4 | 781 / 494 / 445 | 1.0 |
| 20260908-1 | D1 | V4 | 35.5 | 19.2 | 0.5 | 15.8 | 4 / 4 | 46.9 | 781 / 494 / 445 | 1.5 |
| 20260908-1 | D1 | V5 | 35.4 | 19.2 | 0.5 | 15.7 | 5 / 4 | 46.9 | 781 / 494 / 445 | 1.6 |
| 20260908-1 | D1 | V6 | 33.6 | 15.6 | 2.3 | 15.7 | 5 / 4 | 45.7 | 781 / 494 / 445 | 1.0 |
| 20260908-2 | D1 | V0 | 38.2 | 22.9 | 0.4 | 14.9 | 2 / 4 | 60.5 | 1006 / 654 / 575 | 2.7 |
| 20260908-2 | D1 | V2 | 38.4 | 23.0 | 0.3 | 15.0 | 2 / 4 | 59.6 | 960 / 654 / 575 | 2.5 |
| 20260908-2 | D1 | V3 | 37.0 | 21.6 | 0.5 | 15.0 | 2 / 4 | 60.8 | 960 / 654 / 575 | 1.6 |
| 20260908-2 | D1 | V4 | 38.4 | 22.1 | 0.5 | 15.8 | 4 / 4 | 41.9 | 960 / 654 / 575 | 2.6 |
| 20260908-2 | D1 | V5 | 38.4 | 22.1 | 0.5 | 15.8 | 4 / 4 | 41.9 | 960 / 654 / 575 | 2.6 |
| 20260908-2 | D1 | V6 | 37.6 | 20.5 | 0.8 | 16.3 | 4 / 4 | 40.8 | 960 / 654 / 575 | 1.6 |
| 20260923-2 | D1 | V0 | 36.4 | 12.0 | 0.1 | 24.3 | 2 / 4 | 56.2 | 634 / 1050 / 855 | 1.7 |
| 20260923-2 | D1 | V1 | 36.4 | 12.0 | 0.1 | 24.3 | 2 / 4 | 56.2 | 634 / 1050 / 855 | 1.7 |
| 20260923-2 | D1 | V2 | 34.5 | 12.0 | 0.1 | 22.4 | 2 / 4 | 55.8 | 530 / 1050 / 855 | 1.5 |
| 20260923-2 | D1 | V3 | 33.9 | 11.1 | 2.2 | 20.6 | 2 / 4 | 55.1 | 530 / 1050 / 855 | 0.5 |
| 20260923-2 | D1 | V4 | 36.1 | 12.0 | 0.3 | 23.8 | 4 / 4 | 54.4 | 530 / 1050 / 855 | 1.5 |
| 20260923-2 | D1 | V5 | 36.1 | 12.0 | 0.3 | 23.8 | 4 / 4 | 54.4 | 530 / 1050 / 855 | 1.5 |
| 20260923-2 | D1 | V6 | 35.5 | 10.9 | 3.1 | 21.5 | 3 / 4 | 54.0 | 530 / 1050 / 855 | 0.5 |
| 20260924-5 | D1 | V0 | 65.5 | 32.3 | 0.0 | 33.2 | 2 / 8 | 82.9 | 785 / 490 / 421 | 1.7 |
| 20260924-5 | D1 | V2 | 51.0 | 32.2 | 0.0 | 18.8 | 2 / 8 | 55.7 | 734 / 490 / 421 | 1.6 |
| 20260924-5 | D1 | V3 | 49.0 | 29.0 | 0.5 | 19.4 | 2 / 8 | 53.0 | 734 / 490 / 421 | 1.0 |
| 20260924-5 | D1 | V4 | 59.5 | 32.3 | 0.0 | 27.2 | 8 / 8 | 40.8 | 734 / 490 / 421 | 1.6 |
| 20260924-5 | D1 | V5 | 56.1 | 32.3 | 0.0 | 23.7 | 4 / 8 | 42.5 | 734 / 490 / 421 | 1.6 |
| 20260924-5 | D1 | V6 | 54.5 | 27.0 | 1.7 | 25.7 | 6 / 8 | 42.6 | 734 / 490 / 421 | 1.0 |
| 20260923-1 | D1 | V0 | 47.0 | 8.8 | 0.3 | 38.0 | 2 / 4 | 98.4 | 788 / 284 / 266 | 1.2 |
| 20260923-1 | D1 | V2 | 38.7 | 8.2 | 0.6 | 29.8 | 2 / 4 | 56.4 | 645 / 284 / 266 | 1.0 |
| 20260923-1 | D1 | V3 | 38.6 | 8.1 | 0.8 | 29.7 | 2 / 4 | 56.0 | 645 / 284 / 266 | 0.8 |
| 20260923-1 | D1 | V4 | 28.4 | 8.1 | 1.2 | 19.1 | 4 / 4 | 56.0 | 645 / 284 / 266 | 1.0 |
| 20260923-1 | D1 | V5 | 28.4 | 8.1 | 1.2 | 19.1 | 4 / 4 | 56.0 | 645 / 284 / 266 | 1.0 |
| 20260923-1 | D1 | V6 | 28.4 | 8.2 | 1.3 | 19.0 | 4 / 4 | 55.7 | 645 / 284 / 266 | 0.8 |
| 20260923-5 | D1 | V0 | 15.4 | 0.0 | 0.8 | 14.6 | 2 / 4 | 52.9 | 1024 / 248 / 237 | 1.8 |
| 20260923-5 | D1 | V2 | 14.7 | 0.0 | 0.6 | 14.1 | 2 / 4 | 52.4 | 798 / 248 / 237 | 1.4 |
| 20260923-5 | D1 | V3 | 14.8 | 0.0 | 0.9 | 14.0 | 2 / 4 | 52.4 | 798 / 248 / 237 | 1.3 |
| 20260923-5 | D1 | V4 | 5.3 | 0.0 | 1.3 | 4.0 | 4 / 4 | 51.8 | 798 / 248 / 237 | 1.4 |
| 20260923-5 | D1 | V5 | 5.3 | 0.0 | 1.2 | 4.1 | 5 / 4 | 51.9 | 798 / 248 / 237 | 1.4 |
| 20260923-5 | D1 | V6 | 5.6 | 0.0 | 1.6 | 4.0 | 4 / 4 | 51.9 | 798 / 248 / 237 | 1.2 |
| 20260924-2 | D1 | V0 | 52.3 | 4.4 | 2.7 | 45.2 | 3 / 7 | 83.3 | 787 / 480 / 453 | 1.3 |
| 20260924-2 | D1 | V2 | 53.9 | 4.3 | 3.4 | 46.3 | 2 / 7 | 83.9 | 715 / 480 / 453 | 1.2 |
| 20260924-2 | D1 | V3 | 52.4 | 4.0 | 3.0 | 45.4 | 2 / 7 | 87.1 | 715 / 480 / 453 | 0.9 |
| 20260924-2 | D1 | V4 | 22.9 | 4.3 | 3.4 | 15.2 | 7 / 7 | 44.6 | 715 / 480 / 453 | 1.2 |
| 20260924-2 | D1 | V5 | 22.9 | 4.3 | 3.4 | 15.2 | 8 / 7 | 44.6 | 715 / 480 / 453 | 1.2 |
| 20260924-2 | D1 | V6 | 22.5 | 3.8 | 4.5 | 14.1 | 7 / 7 | 45.8 | 715 / 480 / 453 | 0.9 |
| 20260908-1 | R1 | V0 | 36.1 | 19.1 | 0.4 | 16.6 | 2 / 4 | 56.8 | 832 / 492 / 442 | 1.6 |
| 20260908-1 | R1 | V2 | 36.9 | 19.1 | 0.5 | 17.3 | 2 / 4 | 55.2 | 804 / 492 / 442 | 1.5 |
| 20260908-1 | R1 | V3 | 34.9 | 17.1 | 1.2 | 16.6 | 2 / 4 | 57.4 | 804 / 492 / 442 | 1.0 |
| 20260908-1 | R1 | V4 | 37.7 | 19.1 | 0.3 | 18.2 | 4 / 4 | 47.8 | 804 / 492 / 442 | 1.5 |
| 20260908-1 | R1 | V5 | 38.0 | 19.1 | 0.3 | 18.5 | 5 / 4 | 47.4 | 804 / 492 / 442 | 1.5 |
| 20260908-1 | R1 | V6 | 35.9 | 16.1 | 1.8 | 18.0 | 6 / 4 | 48.6 | 804 / 492 / 442 | 1.0 |
| 20260908-2 | R1 | V0 | 37.4 | 22.9 | 0.2 | 14.3 | 2 / 4 | 63.4 | 1009 / 600 / 532 | 2.7 |
| 20260908-2 | R1 | V2 | 37.5 | 22.6 | 0.3 | 14.7 | 2 / 4 | 61.3 | 973 / 600 / 532 | 2.5 |
| 20260908-2 | R1 | V3 | 36.2 | 21.8 | 0.5 | 13.9 | 2 / 4 | 62.8 | 973 / 600 / 532 | 1.6 |
| 20260908-2 | R1 | V4 | 43.1 | 22.5 | 0.3 | 20.3 | 4 / 4 | 37.6 | 973 / 600 / 532 | 2.5 |
| 20260908-2 | R1 | V5 | 37.0 | 22.4 | 0.4 | 14.2 | 3 / 4 | 47.1 | 973 / 600 / 532 | 2.5 |
| 20260908-2 | R1 | V6 | 37.1 | 21.0 | 0.6 | 15.5 | 3 / 4 | 45.1 | 973 / 600 / 532 | 1.6 |
| 20260923-2 | R1 | V0 | 51.3 | 11.5 | 2.5 | 37.3 | 2 / 4 | 70.8 | 771 / 780 / 692 | 1.5 |
| 20260923-2 | R1 | V1 | 51.3 | 11.5 | 2.5 | 37.3 | 2 / 4 | 70.8 | 771 / 780 / 692 | 1.5 |
| 20260923-2 | R1 | V2 | 51.0 | 11.3 | 3.4 | 36.4 | 2 / 4 | 72.2 | 687 / 780 / 692 | 1.4 |
| 20260923-2 | R1 | V3 | 46.4 | 9.8 | 5.5 | 31.1 | 2 / 4 | 78.1 | 687 / 780 / 692 | 0.8 |
| 20260923-2 | R1 | V4 | 49.3 | 10.1 | 3.0 | 36.1 | 4 / 4 | 64.3 | 687 / 780 / 692 | 1.4 |
| 20260923-2 | R1 | V5 | 37.4 | 10.0 | 3.6 | 23.8 | 5 / 4 | 36.8 | 687 / 780 / 692 | 1.4 |
| 20260923-2 | R1 | V6 | 32.5 | 8.3 | 7.3 | 16.8 | 4 / 4 | 40.9 | 687 / 780 / 692 | 0.8 |
| 20260924-5 | R1 | V0 | 61.5 | 32.4 | 0.0 | 29.2 | 2 / 8 | 97.7 | 787 / 460 / 411 | 1.7 |
| 20260924-5 | R1 | V2 | 49.4 | 31.8 | 0.0 | 17.6 | 2 / 8 | 62.4 | 732 / 460 / 411 | 1.5 |
| 20260924-5 | R1 | V3 | 47.8 | 28.6 | 0.3 | 18.9 | 2 / 8 | 60.2 | 732 / 460 / 411 | 1.0 |
| 20260924-5 | R1 | V4 | 58.8 | 31.9 | 0.1 | 26.8 | 8 / 8 | 36.2 | 732 / 460 / 411 | 1.6 |
| 20260924-5 | R1 | V5 | 58.0 | 31.9 | 0.1 | 26.0 | 6 / 8 | 35.9 | 732 / 460 / 411 | 1.5 |
| 20260924-5 | R1 | V6 | 51.2 | 27.0 | 1.2 | 23.1 | 5 / 8 | 44.3 | 732 / 460 / 411 | 1.0 |
| 20260923-1 | R1 | V0 | 38.2 | 8.7 | 0.7 | 28.8 | 2 / 4 | 83.4 | 795 / 194 / 188 | 1.1 |
| 20260923-1 | R1 | V2 | 37.9 | 8.6 | 0.6 | 28.7 | 2 / 4 | 85.3 | 664 / 194 / 188 | 0.9 |
| 20260923-1 | R1 | V3 | 38.0 | 8.7 | 0.7 | 28.7 | 2 / 4 | 85.2 | 664 / 194 / 188 | 0.9 |
| 20260923-1 | R1 | V4 | 13.9 | 8.5 | 0.9 | 4.5 | 4 / 4 | 53.8 | 664 / 194 / 188 | 0.9 |
| 20260923-1 | R1 | V5 | 15.3 | 8.5 | 1.0 | 5.8 | 8 / 4 | 53.6 | 664 / 194 / 188 | 1.0 |
| 20260923-1 | R1 | V6 | 15.2 | 8.5 | 0.9 | 5.8 | 8 / 4 | 53.5 | 664 / 194 / 188 | 0.9 |
| 20260923-5 | R1 | V0 | 35.6 | 0.0 | 0.2 | 35.4 | 2 / 4 | 89.1 | 1028 / 212 / 207 | 1.7 |
| 20260923-5 | R1 | V2 | 35.7 | 0.0 | 0.2 | 35.4 | 2 / 4 | 89.0 | 816 / 212 / 207 | 1.4 |
| 20260923-5 | R1 | V3 | 36.1 | 0.0 | 0.6 | 35.5 | 2 / 4 | 88.6 | 816 / 212 / 207 | 1.3 |
| 20260923-5 | R1 | V4 | 2.9 | 0.0 | 2.0 | 0.8 | 4 / 4 | 53.2 | 816 / 212 / 207 | 1.4 |
| 20260923-5 | R1 | V5 | 3.1 | 0.0 | 2.0 | 1.0 | 5 / 4 | 53.3 | 816 / 212 / 207 | 1.4 |
| 20260923-5 | R1 | V6 | 3.2 | 0.0 | 2.2 | 1.1 | 5 / 4 | 53.2 | 816 / 212 / 207 | 1.3 |
| 20260924-2 | R1 | V0 | 51.3 | 4.4 | 2.1 | 44.7 | 2 / 7 | 88.6 | 772 / 250 / 238 | 1.2 |
| 20260924-2 | R1 | V2 | 51.5 | 4.5 | 2.1 | 44.9 | 2 / 7 | 88.3 | 688 / 250 / 238 | 1.1 |
| 20260924-2 | R1 | V3 | 50.3 | 4.4 | 0.9 | 45.0 | 2 / 7 | 89.4 | 688 / 250 / 238 | 1.0 |
| 20260924-2 | R1 | V4 | 17.2 | 4.2 | 2.8 | 10.2 | 7 / 7 | 44.9 | 688 / 250 / 238 | 1.1 |
| 20260924-2 | R1 | V5 | 17.6 | 4.3 | 2.8 | 10.5 | 10 / 7 | 44.6 | 688 / 250 / 238 | 1.1 |
| 20260924-2 | R1 | V6 | 16.9 | 4.2 | 2.2 | 10.5 | 10 / 7 | 44.8 | 688 / 250 / 238 | 1.0 |

## Overlap detection and B1 per recording

Precision: share of the detected overlap time that is reference overlap (two or more speakers). Recall: share of the reference overlap time that was detected.

| Session | Track | Regions | Detected (s) | Reference overlap (s) | Precision | Recall | Separated regions | Wiener (min) | SepFormer (min) | B1 total (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | 247 | 165 | 277 | 0.66 | 0.39 | 247 | 0.1 | 5.1 | 5.3 |
| 20260908-2 | D1 | 327 | 205 | 453 | 0.82 | 0.37 | 327 | 0.1 | 6.0 | 6.2 |
| 20260923-2 | D1 | 525 | 328 | 153 | 0.24 | 0.51 | 525 | 0.1 | 10.2 | 10.3 |
| 20260924-5 | D1 | 245 | 181 | 479 | 0.75 | 0.28 | 245 | 0.1 | 5.2 | 5.3 |
| 20260923-1 | D1 | 142 | 67 | 96 | 0.33 | 0.23 | 142 | 0.1 | 2.3 | 2.5 |
| 20260923-5 | D1 | 124 | 51 | 0 | 0.00 | 0.00 | 124 | 0.1 | 2.0 | 2.2 |
| 20260924-2 | D1 | 240 | 112 | 58 | 0.15 | 0.28 | 240 | 0.1 | 4.0 | 4.1 |
| 20260908-1 | R1 | 246 | 154 | 277 | 0.67 | 0.37 | 246 | 0.1 | 4.8 | 5.0 |
| 20260908-2 | R1 | 300 | 189 | 453 | 0.82 | 0.34 | 300 | 0.1 | 5.5 | 5.7 |
| 20260923-2 | R1 | 390 | 209 | 152 | 0.30 | 0.41 | 390 | 0.1 | 6.8 | 6.9 |
| 20260924-5 | R1 | 230 | 174 | 475 | 0.77 | 0.28 | 230 | 0.1 | 4.8 | 5.0 |
| 20260923-1 | R1 | 97 | 40 | 95 | 0.15 | 0.06 | 97 | 0.1 | 1.6 | 1.7 |
| 20260923-5 | R1 | 106 | 38 | 0 | 0.00 | 0.00 | 106 | 0.1 | 1.7 | 1.8 |
| 20260924-2 | R1 | 125 | 47 | 58 | 0.13 | 0.11 | 125 | 0.1 | 2.0 | 2.1 |

## Observations

### All 7 dev sessions, D1 and R1, V5 and V6 (stop threshold relative to the recording)

- V5 and V6 are V2 and V3 with the stop threshold set per recording: the mean plus −0.1 times the spread of the
  CLR over all seed pairs of the recording, with 1–10 speakers allowed. The value −0.1 was chosen on the tune
  sessions in `results/stopping_rule_study.md`.
- Pooled DER on the hold-out sessions: V5 18.3 % (D1) and 11.7 % (R1); V6 18.3 % and 11.5 %. That compares
  with 35.1 % and 41.6 % for V2, 34.6 % and 41.4 % for V3, and 18.3 % and 11.1 % with the reference speaker
  count (V4).
- Pooled DER on the tune sessions: V5 42.1 % (D1) and 43.0 % (R1); V6 40.9 % and 39.8 %. That compares with
  40.5 % and 43.2 % for V2, and 38.8 % and 41.0 % for V3.
- Speakers found (V6): tune 5, 4, 3, 6 (D1) and 6, 3, 4, 5 (R1) against 4, 4, 4, 8; hold-out 4, 4, 7 (D1) and
  8, 5, 10 (R1) against 4, 4, 7. V5 finds 4, 5, 8 on hold-out D1.
- Per recording, V3 → V6 ranges from −33.4 points (20260924-2 R1, 50.3 → 16.9 %) to +5.5 points (20260924-5 D1,
  49.0 → 54.5 %). On 20260923-2 R1 it is −13.9 points (46.4 → 32.5 %), below the team's row 3 (32.9 %).
- Speakers found and the threshold (mean, spread, threshold of the seed-pair CLR) match the offline study in
  every recording.

### All 7 dev sessions, D1 and R1, V4 (reference speaker count, a diagnostic)

- With the reference speaker count, pooled DER on the hold-out sessions is 18.3 % (D1) and 11.1 % (R1),
  against 35.1 % and 41.6 % for V2 with the same pieces and scores. On the tune sessions it is 43.1 % and
  47.4 %, against 40.5 % and 43.2 % for V2.
- Per recording, V4 ranges from 2.9 % (20260923-5 R1) to 59.5 % (20260924-5 D1). The largest drops from V2 are
  on 20260923-5 R1 (35.7 → 2.9 %), 20260924-2 (D1 53.9 → 22.9 %, R1 51.5 → 17.2 %) and 20260923-1 R1
  (37.9 → 13.9 %).
- Clustering measures on the solo speech (purity, coverage, score EER) are in
  `results/clustering_diagnostics.md`.

### All 7 dev sessions, D1 and R1, variants V0, V2 and V3

- In 41 of the 42 runs the clustering ends at 2 speakers, the lower limit of the speaker count; V0 on
  20260924-2 D1 ends at 3. The reference has 4 speakers in five sessions, 7 in 20260924-2 and 8 in 20260924-5.
- Tune, pooled: V3 has the lowest DER on both tracks (D1 38.8 %, R1 41.0 %), then V2 (40.5 %, 43.2 %) and
  V0 (44.9 %, 46.4 %). Most of the difference comes from 20260924-5 (D1 65.5 → 49.0 %, R1 61.5 → 47.8 %), where
  V0 puts 83 % (D1) and 98 % (R1) of the labelled speaker time on one label. On the other three tune
  recordings V3 is 1.2 to 4.9 points below V0.
- Hold-out, pooled: D1 37.5 % (V0), 35.1 % (V2) and 34.6 % (V3); most of the difference comes from 20260923-1
  D1 (47.0 → 38.6 %), where V0 puts 98 % of the labelled speaker time on one label. R1: 41.4–41.6 %.
- V3 compared with V2 (tune, pooled): miss 22.6 → 20.6 % (D1) and 22.1 → 20.3 % (R1); false alarm
  0.2 → 1.0 % and 0.8 → 1.6 %.
- Miss is 20–23 % on tune and about 4 % on hold-out (pooled). Reference overlap per recording is 152–479 s in
  the tune sessions and 0–96 s in the hold-out sessions; 20260923-5 has no reference overlap.
- Confusion, pooled: D1 17.2–22.1 % (tune) and 29.2–32.0 % (hold-out); R1 19.2–23.3 % and 36.4–36.5 %. On R1 one
  label carries 83–89 % of the labelled speaker time in each hold-out recording.
- Overlap detection: precision 0.66–0.82 and recall 0.28–0.39 on 20260908-1, 20260908-2 and 20260924-5, where
  less than the reference overlap is detected; 0.24–0.30 and 0.41–0.51 on 20260923-2. Hold-out: precision
  0.00–0.33 and recall 0.00–0.28; on 20260923-1 R1 precision 0.15 and recall 0.06 (D1: 0.33 and 0.23).
- Compared with the team's rows (pooled): V3 is below row 3 on tune (D1 38.8 vs 44.1 %, R1 41.0 vs 48.2 %) and
  above it on hold-out (D1 34.6 vs 20.6 %, R1 41.4 vs 37.0 %).
- Run time: 148 min in total, including scoring, for the 14 recordings (B1 and four B2 variants, V0, V2, V3
  and V4, each). B1 takes 1.7–10.3 min per recording, almost all of it SepFormer; B2 0.5–2.7 min per variant.

### 20260923-2, D1 and R1, variants V0–V4

- Confusion is the largest error: 21–24 % on D1 and 31–37 % on R1. With the reference speaker count given to
  the clustering (V4) it is 23.8 % (D1) and 36.1 % (R1).
- Miss stays close to that of the one-speaker labelling (row 0: 12.0 % D1, 11.9 % R1): 11.1–12.0 % on D1 and
  9.8–11.5 % on R1. On D1 the two streams of a separated region get different labels in 1–3 % of the 525 regions
  (V0–V2, V4) and in 16 % with stream mode "score" (V3). Most regions with two different labels are not
  reference overlap (V3: 42 s with two labels, 12 s of it reference overlap).
- On R1 the two streams get different labels more often (19–47 % of the 390 regions), again mostly outside
  reference overlap (V2: 55 s, 9 s of it reference overlap; V3: 104 s, 29 s); false alarm rises to 2.5–5.5 %.
- The overlap detector marks 328 s (D1) and 209 s (R1) as overlap; the reference has 153 s and 152 s
  (precision 0.24 and 0.30, recall 0.51 and 0.41). These regions are taken out of the solo speech: of about
  1195 s of speech, solo pieces cover 695 s (D1) and 853 s (R1), separated regions 328 s and 209 s, and the
  remaining stretches (gap candidates, labelled by best score) 172 s and 131 s.
- Average linkage (V1) gives the same labelling as readapt (V0) on both tracks: both end in the same
  two-speaker split, at the lower limit of 2 speakers.
- BIC λ 2 (V2) lowers DER on D1 (36.4 → 34.5 %) and barely changes it on R1 (51.3 → 51.0 %). Stream mode
  "score" (V3) lowers R1 to 46.4 %.
- One label carries 71–78 % of the labelled speaker time on R1 (V0–V3) and 55–56 % on D1.
- On this recording the team's row 3 (MFCC windows, AHC, GMM resegmentation, Wiener) has 26.2 % (D1) and
  32.9 % (R1); row 4b has 40.3 % and 41.6 %. On R1, V0, V1, V2 and V4 are above the one-speaker labelling
  (row 0, 47.9 %).
- Run time: B1 10.3 min (D1) and 6.9 min (R1), of which SepFormer 10.2 and 6.8 min; B2 0.5–1.7 min per variant.
