# Overlap detector trained on the training set

Generated 2026-11-30T16:02 by `scripts/train_overlap_trainset.py`.

## What is measured

- **Detectors.** `trainset`: the detector of `diarization/overlap.py` (same features, classifier and settings) trained on the training set, one model for all development recordings. `tune`: the current models trained on the tune sessions (`loso_<session>` for a tune session, `all_tune` for the hold-out sessions).
- **Frame scores** on the speech frames (oracle VAD) of each recording, after the detector's median filter, threshold and minimum length: precision (share of detected frames that are reference overlap), recall (share of reference overlap detected) and F1. Reference overlap = two or more reference speakers. Pooled rows sum the frames of all recordings of the group.
- **AP** (average precision) scores the raw posterior over all thresholds at once (1 = perfect ranking; a detector that guesses scores the overlap share). Pooled AP is the speech-weighted mean over recordings.

## Training data

- 95 of 112 training recordings (49 D1, 46 R1), 33.3 h of speech; every 4th speech frame: 2,996,601 frames, 23.0 % of them overlap.
- Iterations: 1000, chosen on 6 held-out training sessions (20260909-2, 20260910-5, 20260911-2, 20260914-6, 20260915-2, 20260918-11) by average precision, searched up to 1000 (AP by iterations: 100: 0.537, 200: 0.552, 300: 0.557, 500: 0.562, 750: 0.564, 1000: 0.565). The held-out sessions share speakers with the rest of the training set. Other classifier settings as in `diarization/overlap.py`; features 1.4 min, final fit 4.3 min.
- Label check, rule 1 (the annotation matches the audio): the cross-correlation of the annotated speech with the audio's 10 ms energy envelope must peak within -0.25..+0.05 s. On the development recordings it peaks within -0.20..-0.03 s; on the training recordings that pass, within -0.22..+0.02 s.
- Rule 2: the session's median annotated interval must be at most 4.5 s (development sessions 1.4..3.2 s).

Excluded recordings:

| Session | Track | Median interval (s) | Overlap share | Reason |
|---|---|---|---|---|
| 20260910-1 | R1 | 1.7 | 0.36 | annotation does not match the audio |
| 20260910-6 | D1 | 4.8 | 0.65 | annotation in long chunks (median interval 4.8 s) |
| 20260910-6 | R1 | 4.8 | 0.65 | annotation does not match the audio; annotation in long chunks (median interval 4.8 s) |
| 20260911-2 | R1 | 2.1 | 0.34 | annotation does not match the audio |
| 20260915-4 | D1 | 5.3 | 0.20 | annotation in long chunks (median interval 5.3 s) |
| 20260915-4 | R1 | 5.3 | 0.20 | annotation in long chunks (median interval 5.3 s) |
| 20260916-4 | D1 | 2.5 | 0.31 | annotation does not match the audio |
| 20260916-4 | R1 | 2.5 | 0.31 | annotation does not match the audio |
| 20260918-2 | D1 | 6.6 | 0.49 | annotation in long chunks (median interval 6.6 s) |
| 20260918-2 | R1 | 6.6 | 0.49 | annotation does not match the audio; annotation in long chunks (median interval 6.6 s) |
| 20260918-5 | D1 | 2.8 | 0.56 | annotation does not match the audio |
| 20260918-5 | R1 | 2.8 | 0.56 | annotation does not match the audio |
| 20260918-7 | D1 | 1.4 | 0.32 | annotation does not match the audio |
| 20260918-7 | R1 | 1.4 | 0.32 | annotation does not match the audio |
| 20260929-2 | D1 | 2.0 | 0.02 | annotation does not match the audio |
| 20261013-2 | R1 | 1.6 | 0.34 | annotation does not match the audio |
| 20261013-4 | R1 | 2.0 | 0.27 | annotation does not match the audio |

## Pooled scores at threshold 0.5

| Split | Track | Detector | Overlap share | Detected share | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|---|---|---|
| tune | D1 | tune | 0.25 | 0.16 | 0.56 | 0.36 | 0.44 | 0.54 |
| tune | D1 | trainset | 0.25 | 0.08 | 0.75 | 0.23 | 0.35 | 0.52 |
| tune | R1 | tune | 0.25 | 0.14 | 0.62 | 0.33 | 0.44 | 0.55 |
| tune | R1 | trainset | 0.25 | 0.07 | 0.77 | 0.22 | 0.35 | 0.52 |
| holdout | D1 | tune | 0.04 | 0.06 | 0.17 | 0.25 | 0.20 | 0.10 |
| holdout | D1 | trainset | 0.04 | 0.01 | 0.33 | 0.08 | 0.13 | 0.10 |
| holdout | R1 | tune | 0.04 | 0.03 | 0.10 | 0.08 | 0.09 | 0.06 |
| holdout | R1 | trainset | 0.04 | 0.01 | 0.14 | 0.02 | 0.04 | 0.06 |

## Threshold sweep, pooled tune sessions

Precision / recall / F1 per threshold.

| Threshold | D1 tune | D1 trainset | R1 tune | R1 trainset |
|---|---|---|---|---|
| 0.10 | 0.29 / 0.91 / 0.45 | 0.30 / 0.96 / 0.45 | 0.30 / 0.90 / 0.45 | 0.30 / 0.94 / 0.46 |
| 0.15 | 0.33 / 0.83 / 0.47 | 0.36 / 0.86 / 0.51 | 0.34 / 0.81 / 0.48 | 0.37 / 0.84 / 0.51 |
| 0.20 | 0.37 / 0.74 / 0.49 | 0.44 / 0.74 / 0.55 | 0.38 / 0.72 / 0.50 | 0.44 / 0.71 / 0.54 |
| 0.25 | 0.40 / 0.66 / 0.50 | 0.50 / 0.62 / 0.55 | 0.43 / 0.64 / 0.51 | 0.51 / 0.60 / 0.55 |
| 0.30 | 0.44 / 0.59 / 0.50 | 0.57 / 0.51 / 0.54 | 0.47 / 0.56 / 0.51 | 0.57 / 0.50 / 0.53 |
| 0.35 | 0.47 / 0.52 / 0.49 | 0.62 / 0.42 / 0.50 | 0.51 / 0.49 / 0.50 | 0.63 / 0.41 / 0.50 |
| 0.40 | 0.50 / 0.46 / 0.48 | 0.67 / 0.34 / 0.45 | 0.54 / 0.43 / 0.48 | 0.68 / 0.34 / 0.45 |
| 0.45 | 0.53 / 0.41 / 0.46 | 0.71 / 0.29 / 0.41 | 0.58 / 0.38 / 0.46 | 0.73 / 0.28 / 0.40 |
| 0.50 | 0.56 / 0.36 / 0.44 | 0.75 / 0.23 / 0.35 | 0.62 / 0.33 / 0.44 | 0.77 / 0.22 / 0.35 |
| 0.55 | 0.59 / 0.31 / 0.41 | 0.80 / 0.18 / 0.30 | 0.66 / 0.30 / 0.41 | 0.80 / 0.18 / 0.30 |
| 0.60 | 0.62 / 0.27 / 0.38 | 0.83 / 0.14 / 0.24 | 0.70 / 0.26 / 0.38 | 0.84 / 0.14 / 0.24 |
| 0.65 | 0.66 / 0.23 / 0.34 | 0.87 / 0.11 / 0.19 | 0.75 / 0.22 / 0.34 | 0.87 / 0.11 / 0.20 |
| 0.70 | 0.69 / 0.19 / 0.30 | 0.88 / 0.08 / 0.14 | 0.78 / 0.18 / 0.30 | 0.89 / 0.08 / 0.15 |

## Threshold sweep, pooled holdout sessions

Precision / recall / F1 per threshold.

| Threshold | D1 tune | D1 trainset | R1 tune | R1 trainset |
|---|---|---|---|---|
| 0.10 | 0.05 / 0.87 / 0.09 | 0.05 / 0.85 / 0.09 | 0.05 / 0.72 / 0.09 | 0.05 / 0.78 / 0.09 |
| 0.15 | 0.06 / 0.75 / 0.10 | 0.06 / 0.67 / 0.11 | 0.05 / 0.53 / 0.10 | 0.06 / 0.57 / 0.11 |
| 0.20 | 0.06 / 0.65 / 0.12 | 0.08 / 0.53 / 0.13 | 0.06 / 0.41 / 0.10 | 0.07 / 0.37 / 0.11 |
| 0.25 | 0.08 / 0.56 / 0.14 | 0.10 / 0.41 / 0.16 | 0.07 / 0.32 / 0.11 | 0.08 / 0.26 / 0.13 |
| 0.30 | 0.09 / 0.48 / 0.15 | 0.13 / 0.32 / 0.19 | 0.08 / 0.25 / 0.12 | 0.11 / 0.19 / 0.13 |
| 0.35 | 0.10 / 0.41 / 0.17 | 0.16 / 0.23 / 0.19 | 0.08 / 0.20 / 0.12 | 0.12 / 0.12 / 0.12 |
| 0.40 | 0.12 / 0.35 / 0.18 | 0.22 / 0.17 / 0.19 | 0.09 / 0.15 / 0.11 | 0.13 / 0.08 / 0.10 |
| 0.45 | 0.14 / 0.30 / 0.19 | 0.26 / 0.11 / 0.16 | 0.10 / 0.11 / 0.10 | 0.15 / 0.05 / 0.07 |
| 0.50 | 0.17 / 0.25 / 0.20 | 0.33 / 0.08 / 0.13 | 0.10 / 0.08 / 0.09 | 0.14 / 0.02 / 0.04 |
| 0.55 | 0.19 / 0.21 / 0.20 | 0.40 / 0.05 / 0.09 | 0.12 / 0.07 / 0.08 | 0.21 / 0.02 / 0.03 |
| 0.60 | 0.22 / 0.16 / 0.19 | 0.42 / 0.03 / 0.06 | 0.12 / 0.05 / 0.07 | 0.27 / 0.01 / 0.02 |
| 0.65 | 0.26 / 0.12 / 0.16 | 0.49 / 0.02 / 0.03 | 0.12 / 0.03 / 0.05 | 0.46 / 0.01 / 0.01 |
| 0.70 | 0.30 / 0.09 / 0.13 | 0.59 / 0.01 / 0.02 | 0.12 / 0.02 / 0.03 | 0.63 / 0.00 / 0.01 |

## Per recording at threshold 0.5

| Session | Split | Track | Overlap share | Detector | Detected share | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | tune | D1 | 0.23 | tune | 0.13 | 0.66 | 0.39 | 0.49 | 0.58 |
| 20260908-1 | tune | D1 | 0.23 | trainset | 0.09 | 0.62 | 0.24 | 0.35 | 0.49 |
| 20260908-1 | tune | R1 | 0.23 | tune | 0.13 | 0.67 | 0.37 | 0.48 | 0.57 |
| 20260908-1 | tune | R1 | 0.23 | trainset | 0.08 | 0.68 | 0.23 | 0.35 | 0.51 |
| 20260908-2 | tune | D1 | 0.27 | tune | 0.12 | 0.82 | 0.37 | 0.51 | 0.66 |
| 20260908-2 | tune | D1 | 0.27 | trainset | 0.09 | 0.79 | 0.25 | 0.38 | 0.61 |
| 20260908-2 | tune | R1 | 0.27 | tune | 0.11 | 0.82 | 0.34 | 0.48 | 0.66 |
| 20260908-2 | tune | R1 | 0.27 | trainset | 0.08 | 0.79 | 0.24 | 0.37 | 0.60 |
| 20260923-2 | tune | D1 | 0.13 | tune | 0.27 | 0.24 | 0.51 | 0.32 | 0.24 |
| 20260923-2 | tune | D1 | 0.13 | trainset | 0.01 | 0.42 | 0.03 | 0.05 | 0.23 |
| 20260923-2 | tune | R1 | 0.13 | tune | 0.18 | 0.30 | 0.41 | 0.34 | 0.29 |
| 20260923-2 | tune | R1 | 0.13 | trainset | 0.01 | 0.45 | 0.04 | 0.08 | 0.24 |
| 20260924-5 | tune | D1 | 0.37 | tune | 0.14 | 0.76 | 0.28 | 0.41 | 0.63 |
| 20260924-5 | tune | D1 | 0.37 | trainset | 0.12 | 0.83 | 0.27 | 0.41 | 0.69 |
| 20260924-5 | tune | R1 | 0.37 | tune | 0.14 | 0.77 | 0.28 | 0.41 | 0.63 |
| 20260924-5 | tune | R1 | 0.37 | trainset | 0.12 | 0.83 | 0.26 | 0.40 | 0.69 |
| 20260923-1 | holdout | D1 | 0.09 | tune | 0.06 | 0.33 | 0.23 | 0.27 | 0.21 |
| 20260923-1 | holdout | D1 | 0.09 | trainset | 0.01 | 0.82 | 0.10 | 0.18 | 0.26 |
| 20260923-1 | holdout | R1 | 0.09 | tune | 0.04 | 0.15 | 0.06 | 0.09 | 0.11 |
| 20260923-1 | holdout | R1 | 0.09 | trainset | 0.01 | 0.17 | 0.02 | 0.04 | 0.14 |
| 20260923-5 | holdout | D1 | 0.00 | tune | 0.04 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20260923-5 | holdout | D1 | 0.00 | trainset | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20260923-5 | holdout | R1 | 0.00 | tune | 0.03 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20260923-5 | holdout | R1 | 0.00 | trainset | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 20260924-2 | holdout | D1 | 0.05 | tune | 0.09 | 0.14 | 0.28 | 0.19 | 0.11 |
| 20260924-2 | holdout | D1 | 0.05 | trainset | 0.01 | 0.15 | 0.05 | 0.07 | 0.07 |
| 20260924-2 | holdout | R1 | 0.05 | tune | 0.04 | 0.15 | 0.12 | 0.13 | 0.09 |
| 20260924-2 | holdout | R1 | 0.05 | trainset | 0.01 | 0.21 | 0.02 | 0.04 | 0.06 |

## Observations

- **The ranking of the frames is about the same.** The new model's average precision is 0.52 on the pooled tune recordings of both tracks, against 0.54 and 0.55 for the current models. On the hold-out recordings it is 0.10 for D1 and 0.06 for R1 for both detectors. Eleven times more training speech (33.3 h against 3.0 h) does not rank the development frames better overall.
- **Per recording, the result follows whether the current model has seen the same speakers.** The training set shares no speakers with the development set.
  - The leave-one-out models for 20260908-1 and 20260908-2 each contain the other session, which has the same four speakers. There the current models are ahead: AP 0.58 and 0.66 against 0.49 and 0.61 (D1).
  - The leave-one-out models for 20260923-2 and 20260924-5 contain none of their speakers. There the new model is level or ahead: 0.23 against 0.24, and 0.69 against 0.63 (D1).
  - `all_tune` contains 20260923-2, which shares four speakers with every hold-out session. On the hold-out recordings the comparison is mixed: 20260923-1 D1 0.26 against 0.21; 20260924-2 D1 0.07 against 0.11.
- **The new model's posteriors are lower.** At threshold 0.5 it marks 7–8 % of the tune speech as overlap, against 14–16 % for the current models. Its precision there is 0.75–0.77, its recall 0.22–0.23 and its F1 0.35, against 0.44 for the current models.
- **With its own threshold it is ahead on tune.** Its highest F1 is 0.55 on both tracks at threshold 0.25, with precision 0.50–0.51 and recall 0.60–0.62. The current models peak at 0.50 (D1, threshold 0.30) and 0.51 (R1, 0.25).
- **Hold-out:** overlap is 4 % of the speech, so precision stays at 0.19 or below for both detectors wherever recall is 0.2 or more. The highest F1 is 0.19 / 0.13 (D1 / R1) for the new model and 0.20 / 0.12 for the current models.
- **D1 and R1 behave alike on tune** for both detectors: at threshold 0.5 the pooled scores differ by at most 0.06. On hold-out, R1 is weaker for both detectors; at 0.5 the current models' recall is 0.08 on R1 against 0.25 on D1.
- **More iterations add little.** On the six held-out training sessions, average precision rises from 0.557 at 300 iterations to 0.565 at 1000, still slowly rising at the limit. On the tune recordings, the 1000-iteration model has AP 0.519 on both tracks, against 0.518 (D1) and 0.516 (R1) with 300 iterations, and its recall is 0.01–0.02 higher at the same threshold.
- **Label check:** 17 of the 112 training recordings are excluded.
  - 11 only because the annotation does not match the audio. For 20260929-2 D1, the peak falls 0.01 s outside the accepted range.
  - The 6 recordings of the three sessions annotated in long chunks; two of them also fail rule 1.

### Pipeline runs with the new model (clustering setting V6)

`main.py --overlap-model trainset` up to the candidate list, scored as in `b2_test_report.md`. The thresholds 0.25, 0.35 and 0.5 were run on the tune sessions, and the one with the lowest mean pooled tune DER of D1 and R1 also on the hold-out sessions. The rule was fixed before the runs. DER rows: `overlap_detector_der.csv`; solo-speech measures: `overlap_detector_diagnostics.csv`. "Current" is V6 with the current models at 0.5 (`b2_der_results.csv`, `clustering_diagnostics.csv`).

Pooled DER, % (miss / false alarm / confusion):

| Sessions | Track | Current, 0.5 | New, 0.5 | New, 0.35 | New, 0.25 |
|---|---|---|---|---|---|
| tune | D1 | 40.9 (19.3 / 1.8 / 19.8) | **38.2** (20.1 / 0.8 / 17.3) | 41.7 (18.4 / 2.7 / 20.6) | 47.3 (16.9 / 4.7 / 25.7) |
| tune | R1 | 39.8 (19.1 / 2.3 / 18.4) | **38.4** (20.2 / 0.8 / 17.5) | 39.9 (17.8 / 3.1 / 19.0) | 44.5 (15.7 / 6.4 / 22.4) |
| hold-out | D1 | 18.3 (3.8 / 2.5 / 12.0) | **14.8** (4.2 / 0.4 / 10.3) | – | – |
| hold-out | R1 | 11.5 (4.0 / 1.8 / 5.7) | **9.6** (4.2 / 0.3 / 5.1) | – | – |

Solo speech on the tune sessions (D1 / R1):

| | Current, 0.5 | New, 0.5 | New, 0.35 | New, 0.25 |
|---|---|---|---|---|
| Detected overlap, s (sum of 4 sessions) | 879 / 726 | 417 / 399 | 931 / 879 | 1666 / 1587 |
| Overlap left inside the solo pieces, % | 16.5 / 16.6 | 17.7 / 17.8 | 14.2 / 14.8 | 10.9 / 11.4 |
| Piece purity | 0.81 / 0.81 | 0.79 / 0.79 | 0.83 / 0.83 | 0.87 / 0.87 |
| Solo confusion, % | 18.9 / 17.8 | 16.1 / 16.8 | 19.1 / 16.7 | 25.5 / 20.1 |
| Solo DER, % | 35.4 / 34.4 | 33.9 / 34.6 | 33.3 / 31.4 | 36.4 / 31.5 |

- **The new model at 0.5 has the lowest tune DER**, 38.2 % (D1) and 38.4 % (R1), against 40.9 % and 39.8 % with the current models. It detects about half as much overlap, so miss is 0.8–1.1 points higher, while false alarm falls by 1.0–1.5 points and confusion by 0.9–2.5 points.
- **Per tune recording** (current → new at 0.5): the largest change is 20260923-2, where the current model marked 27 % (D1) and 18 % (R1) of the speech as overlap at precision 0.24 and 0.30: D1 35.5 → 28.1 %, R1 32.5 → 24.3 %. 20260924-5 also falls (D1 54.5 → 48.3 %, R1 51.2 → 48.2 %). 20260908-1 stays about the same (D1 33.6 → 33.9 %, R1 35.9 → 34.9 %), and 20260908-2 rises (D1 37.6 → 38.8 %, R1 37.1 → 41.2 %).
- **Lower thresholds clean the solo pieces but raise DER.** From 0.5 to 0.25, the overlap left inside the solo pieces falls from 17.7 to 10.9 % (D1) and piece purity rises from 0.79 to 0.87. At the same time false alarm rises from 0.8 to 4.7 % (D1) and 6.4 % (R1), and confusion from 17.3 to 25.7 % (D1). Of the frames added between 0.5 and 0.25, about 40 % are reference overlap (frame precision on tune), so most of them are speech of one person. There the second separated stream adds a speaker who is not there, or a wrong one.
- **Hold-out, new model at 0.5:** DER 14.8 % (D1) and 9.6 % (R1), against 18.3 % and 11.5 %. Every hold-out recording is lower: D1 28.4 → 25.5, 5.6 → 3.6 and 22.5 → 16.7 %; R1 15.2 → 14.2, 3.2 → 1.5 and 16.9 → 13.9 %. False alarm falls from 2.5 to 0.4 % (D1) and from 1.8 to 0.3 % (R1).
- **Speakers found on hold-out:** 4, 4, 8 (D1) and 6, 6, 10 (R1), against 4, 4, 7 in the reference; with the current models 4, 4, 7 and 8, 5, 10.
- **SepFormer receives less audio:** 39 s and 24 s of detected overlap on the hold-out sessions (D1 / R1), against 230 s and 125 s with the current models. The three tune runs ran in parallel, so their run times are not comparable with earlier runs.
