# Development check for the evaluation run

Written 2026-12-10 03:12 by `scripts/eval_dev_check.py`. 14 development recordings (4 tune + 3 hold-out sessions, D1 and R1), main.py through B3, B2 defaults (V6) in every condition.

## 1. Partial scores from the VAD rows against the real scorer

Saved V6 timelines; the VAD rows are the TextGrid intervals with the names removed. Largest difference over the recordings, in points of DER:

| Miss | False alarm | Reference speaker time | Confusion bound above real confusion | Recordings passing |
|---|---|---|---|---|
| 0.000 | 0.000 | 0.000 | 0 | 14 of 14 |

Confusion lower bound vs real confusion, mean over recordings: 2.2 % vs 12.2 %.

## 2. DER per condition (pooled, %)

Full DER with the reference; 'DER at least' = the partial score the evaluation run reports (miss + false alarm from the VAD rows + confusion lower bound).

| Condition | Sessions | Track | DER | Miss | False alarm | Confusion | DER at least | Recordings |
|---|---|---|---|---|---|---|---|---|
| frozen, saved timelines (30 Nov) | tune | D1 | **37.5** | 20.3 | 0.9 | 16.3 | 24.3 | 4 |
| frozen, saved timelines (30 Nov) | tune | R1 | **37.9** | 20.3 | 0.7 | 16.8 | 24.3 | 4 |
| frozen, saved timelines (30 Nov) | hold-out | D1 | **13.3** | 4.1 | 0.4 | 8.9 | 5.7 | 3 |
| frozen, saved timelines (30 Nov) | hold-out | R1 | **9.0** | 4.2 | 0.3 | 4.4 | 5.3 | 3 |
| frozen, rerun now | tune | D1 | **37.5** | 20.3 | 0.9 | 16.3 | 24.3 | 4 |
| frozen, rerun now | tune | R1 | **37.9** | 20.3 | 0.7 | 16.8 | 24.3 | 4 |
| frozen, rerun now | hold-out | D1 | **13.3** | 4.1 | 0.4 | 8.9 | 5.7 | 3 |
| frozen, rerun now | hold-out | R1 | **9.0** | 4.2 | 0.3 | 4.4 | 5.3 | 3 |
| frozen + reference speaker count | tune | D1 | **36.9** | 20.2 | 0.9 | 15.8 | 23.9 | 4 |
| frozen + reference speaker count | tune | R1 | **36.9** | 20.3 | 0.7 | 15.8 | 24.1 | 4 |
| frozen + reference speaker count | hold-out | D1 | **13.3** | 4.1 | 0.4 | 8.9 | 5.7 | 3 |
| frozen + reference speaker count | hold-out | R1 | **8.6** | 4.2 | 0.3 | 4.1 | 5.2 | 3 |
| overlap from the VAD rows | tune | D1 | **32.3** | 13.8 | 0.0 | 18.5 | 15.3 | 4 |
| overlap from the VAD rows | tune | R1 | **30.0** | 12.0 | 0.0 | 18.0 | 13.8 | 4 |
| overlap from the VAD rows | hold-out | D1 | **12.3** | 2.5 | 0.0 | 9.7 | 3.7 | 3 |
| overlap from the VAD rows | hold-out | R1 | **9.1** | 3.0 | 0.0 | 6.2 | 3.8 | 3 |
| overlap from the VAD rows + reference speaker count | tune | D1 | **35.3** | 13.9 | 0.0 | 21.5 | 16.2 | 4 |
| overlap from the VAD rows + reference speaker count | tune | R1 | **35.7** | 10.1 | 0.0 | 25.6 | 13.4 | 4 |
| overlap from the VAD rows + reference speaker count | hold-out | D1 | **12.1** | 2.5 | 0.0 | 9.6 | 3.7 | 3 |
| overlap from the VAD rows + reference speaker count | hold-out | R1 | **8.8** | 3.1 | 0.0 | 5.7 | 3.8 | 3 |

## 3. Rule fixed before the run (2026-12-09) and its outcome

Rule: tune DER at least 1 point below frozen on both tracks, hold-out not more than 1 point above frozen on either track; lowest mean tune DER wins.

| Condition | Tune gain D1 / R1, points | Hold-out change D1 / R1, points | Meets the rule |
|---|---|---|---|
| frozen + reference speaker count | +0.6 / +1.0 | +0.0 / -0.4 | no |
| overlap from the VAD rows | +5.3 / +7.9 | -1.0 / +0.1 | yes |
| overlap from the VAD rows + reference speaker count | +2.2 / +2.2 | -1.2 / -0.2 | yes |

Outcome: **overlap from the VAD rows** (overlap source vad, speaker count estimate).

## 4. Per recording

| Condition | Session | Track | Reference speakers | Labels | DER % | Miss | False alarm | Confusion |
|---|---|---|---|---|---|---|---|---|
| saved | 20260908-1 | D1 | 4 | 4 | 34.6 | 16.6 | 2.0 | 16.0 |
| saved | 20260908-1 | R1 | 4 | 4 | 34.7 | 17.2 | 1.4 | 16.1 |
| saved | 20260908-2 | D1 | 4 | 5 | 39.3 | 21.7 | 0.6 | 17.0 |
| saved | 20260908-2 | R1 | 4 | 5 | 41.2 | 21.9 | 0.6 | 18.8 |
| saved | 20260923-2 | D1 | 4 | 4 | 24.7 | 11.9 | 0.0 | 12.7 |
| saved | 20260923-2 | R1 | 4 | 5 | 24.5 | 11.6 | 0.5 | 12.4 |
| saved | 20260924-5 | D1 | 8 | 6 | 47.1 | 27.7 | 0.9 | 18.4 |
| saved | 20260924-5 | R1 | 8 | 4 | 46.4 | 27.3 | 0.6 | 18.4 |
| saved | 20260923-1 | D1 | 4 | 4 | 22.8 | 8.3 | 0.1 | 14.4 |
| saved | 20260923-1 | R1 | 4 | 6 | 13.7 | 8.8 | 0.2 | 4.7 |
| saved | 20260923-5 | D1 | 4 | 4 | 3.0 | 0.0 | 0.2 | 2.8 |
| saved | 20260923-5 | R1 | 4 | 6 | 1.0 | 0.0 | 0.3 | 0.7 |
| saved | 20260924-2 | D1 | 7 | 8 | 15.4 | 4.5 | 0.7 | 10.2 |
| saved | 20260924-2 | R1 | 7 | 9 | 13.2 | 4.6 | 0.3 | 8.3 |
| frozen | 20260908-1 | D1 | 4 | 4 | 34.6 | 16.6 | 2.0 | 16.0 |
| frozen | 20260908-1 | R1 | 4 | 4 | 34.7 | 17.2 | 1.4 | 16.1 |
| frozen | 20260908-2 | D1 | 4 | 5 | 39.3 | 21.7 | 0.6 | 17.0 |
| frozen | 20260908-2 | R1 | 4 | 5 | 41.2 | 21.9 | 0.6 | 18.8 |
| frozen | 20260923-2 | D1 | 4 | 4 | 24.7 | 11.9 | 0.0 | 12.7 |
| frozen | 20260923-2 | R1 | 4 | 5 | 24.5 | 11.6 | 0.5 | 12.4 |
| frozen | 20260924-5 | D1 | 8 | 6 | 47.1 | 27.7 | 0.9 | 18.4 |
| frozen | 20260924-5 | R1 | 8 | 4 | 46.4 | 27.3 | 0.6 | 18.4 |
| frozen | 20260923-1 | D1 | 4 | 4 | 22.8 | 8.3 | 0.1 | 14.4 |
| frozen | 20260923-1 | R1 | 4 | 6 | 13.7 | 8.8 | 0.2 | 4.7 |
| frozen | 20260923-5 | D1 | 4 | 4 | 3.0 | 0.0 | 0.2 | 2.8 |
| frozen | 20260923-5 | R1 | 4 | 6 | 1.0 | 0.0 | 0.3 | 0.7 |
| frozen | 20260924-2 | D1 | 7 | 8 | 15.4 | 4.5 | 0.7 | 10.2 |
| frozen | 20260924-2 | R1 | 7 | 9 | 13.2 | 4.6 | 0.3 | 8.3 |
| count | 20260908-1 | D1 | 4 | 4 | 34.6 | 16.6 | 2.0 | 16.0 |
| count | 20260908-1 | R1 | 4 | 4 | 34.7 | 17.2 | 1.4 | 16.1 |
| count | 20260908-2 | D1 | 4 | 4 | 36.9 | 21.7 | 0.6 | 14.6 |
| count | 20260908-2 | R1 | 4 | 4 | 37.8 | 21.9 | 0.6 | 15.3 |
| count | 20260923-2 | D1 | 4 | 4 | 24.4 | 11.9 | 0.0 | 12.5 |
| count | 20260923-2 | R1 | 4 | 4 | 24.2 | 11.5 | 0.5 | 12.1 |
| count | 20260924-5 | D1 | 8 | 8 | 47.6 | 27.3 | 0.9 | 19.4 |
| count | 20260924-5 | R1 | 8 | 8 | 46.7 | 27.2 | 0.6 | 18.8 |
| count | 20260923-1 | D1 | 4 | 4 | 22.8 | 8.3 | 0.1 | 14.4 |
| count | 20260923-1 | R1 | 4 | 4 | 12.9 | 8.8 | 0.2 | 3.9 |
| count | 20260923-5 | D1 | 4 | 4 | 3.0 | 0.0 | 0.2 | 2.8 |
| count | 20260923-5 | R1 | 4 | 4 | 0.7 | 0.0 | 0.3 | 0.3 |
| count | 20260924-2 | D1 | 7 | 7 | 15.4 | 4.5 | 0.8 | 10.2 |
| count | 20260924-2 | R1 | 7 | 7 | 13.2 | 4.6 | 0.3 | 8.3 |
| vad | 20260908-1 | D1 | 4 | 2 | 26.5 | 11.3 | 0.0 | 15.2 |
| vad | 20260908-1 | R1 | 4 | 2 | 25.0 | 9.1 | 0.0 | 16.0 |
| vad | 20260908-2 | D1 | 4 | 5 | 32.0 | 13.7 | 0.0 | 18.4 |
| vad | 20260908-2 | R1 | 4 | 5 | 32.1 | 13.0 | 0.0 | 19.2 |
| vad | 20260923-2 | D1 | 4 | 5 | 26.9 | 11.4 | 0.0 | 15.5 |
| vad | 20260923-2 | R1 | 4 | 5 | 17.4 | 4.4 | 0.0 | 13.0 |
| vad | 20260924-5 | D1 | 8 | 3 | 41.0 | 17.7 | 0.0 | 23.3 |
| vad | 20260924-5 | R1 | 8 | 2 | 40.5 | 18.6 | 0.0 | 21.9 |
| vad | 20260923-1 | D1 | 4 | 5 | 20.7 | 4.0 | 0.0 | 16.6 |
| vad | 20260923-1 | R1 | 4 | 6 | 11.5 | 5.4 | 0.0 | 6.1 |
| vad | 20260923-5 | D1 | 4 | 5 | 2.9 | 0.0 | 0.0 | 2.9 |
| vad | 20260923-5 | R1 | 4 | 5 | 0.5 | 0.0 | 0.0 | 0.5 |
| vad | 20260924-2 | D1 | 7 | 6 | 14.4 | 3.9 | 0.0 | 10.6 |
| vad | 20260924-2 | R1 | 7 | 9 | 16.3 | 3.9 | 0.0 | 12.4 |
| vad_count | 20260908-1 | D1 | 4 | 4 | 26.8 | 10.3 | 0.0 | 16.5 |
| vad_count | 20260908-1 | R1 | 4 | 4 | 35.9 | 7.7 | 0.0 | 28.2 |
| vad_count | 20260908-2 | D1 | 4 | 4 | 32.1 | 15.4 | 0.0 | 16.7 |
| vad_count | 20260908-2 | R1 | 4 | 4 | 29.7 | 13.0 | 0.0 | 16.7 |
| vad_count | 20260923-2 | D1 | 4 | 4 | 26.9 | 11.5 | 0.0 | 15.4 |
| vad_count | 20260923-2 | R1 | 4 | 4 | 18.4 | 4.0 | 0.0 | 14.5 |
| vad_count | 20260924-5 | D1 | 8 | 8 | 51.9 | 16.7 | 0.0 | 35.2 |
| vad_count | 20260924-5 | R1 | 8 | 8 | 54.8 | 13.0 | 0.0 | 41.8 |
| vad_count | 20260923-1 | D1 | 4 | 4 | 20.3 | 4.1 | 0.0 | 16.3 |
| vad_count | 20260923-1 | R1 | 4 | 4 | 10.7 | 5.4 | 0.0 | 5.3 |
| vad_count | 20260923-5 | D1 | 4 | 4 | 2.7 | 0.0 | 0.0 | 2.7 |
| vad_count | 20260923-5 | R1 | 4 | 4 | 0.2 | 0.0 | 0.0 | 0.2 |
| vad_count | 20260924-2 | D1 | 7 | 6 | 14.4 | 3.9 | 0.0 | 10.6 |
| vad_count | 20260924-2 | R1 | 7 | 6 | 16.4 | 4.2 | 0.0 | 12.2 |
