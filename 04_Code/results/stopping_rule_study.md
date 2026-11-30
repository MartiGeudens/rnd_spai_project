# Stopping rule study (offline, from saved merge histories)

Generated 2026-11-30T01:45 by `scripts/stopping_rule_study.py` from the saved outputs in `outputs/pipeline` (variants V0, V2, V3; V4 has the same merges as V2).

## Method

- The clustering merges the **seed pieces** (solo pieces of at least 2 s, and in stream mode "cluster" also separated streams of at least 2 s) one pair at a time. A stopping rule decides how many speakers K remain. The saved merge histories are replayed with the clustering's own `cut()` and `labels_at()`; no score is computed again.
- **Rules.** *raw*: stop before the first merge scoring below t (now t = 0). *z*: the same with t = mu + c·sigma per recording (mean and spread of the score over all seed pairs of the recording). *gap*: stop just before the largest drop between two successive merge scores (K from 2 to 10). *+size*: after a threshold cut, only clusters with at least m seconds of seed speech count as speakers; the seeds of smaller clusters go to the most similar large cluster. *K = 2* and *reference K* are shown for comparison. Rules return 1 to 10 speakers.
- **Seed DER**: DER of the seed labels on the solo seed pieces only (reference cut to the same stretches). The final labelling adds the shorter pieces afterwards, so this is a stand-in.
- **Choice of parameters**: on the tune sessions only, D1 and R1 together: smallest mean |K − K_ref|, then lowest seed DER. The hold-out sessions are reported with the same parameters.

## Merge scores near the reference speaker count

![merge scores](figures/stopping_rule_merge_scores.png)

## Results: chosen parameter per rule, tune and hold-out

Parameters chosen on the tune sessions (D1 and R1 together). Speakers: K per recording, D1 then R1, sessions in the order 20260908-1, 20260908-2, 20260923-2, 20260924-5 (tune) and 20260923-1, 20260923-5, 20260924-2 (hold-out). Reference counts: tune 4,4,4,8 (each track), hold-out 4,4,7.

| Variant | Rule | Parameter | Tune: speakers | Tune: mean abs. error | Tune: seed DER % | Tune: confusion % | Hold-out: speakers | Hold-out: mean abs. error | Hold-out: seed DER % | Hold-out: confusion % |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 | K = 2 | – | 2,2,2,2,2,2,2,2 | 3.00 | 38.4 | 21.0 | 2,2,2,2,2,2 | 3.00 | 36.4 | 32.8 |
| V0 | raw | t = 0.325 | 2,3,4,2,4,3,8,8 | 1.75 | 36.4 | 19.0 | 3,2,3,4,2,2 | 2.33 | 30.4 | 26.8 |
| V0 | z | c = 1.1 | 5,5,10,2,4,2,3,10 | 2.38 | 37.2 | 19.8 | 3,3,6,4,3,6 | 0.83 | 27.1 | 23.5 |
| V0 | gap | – | 2,2,2,2,2,2,2,3 | 2.88 | 38.5 | 21.2 | 3,2,3,2,2,2 | 2.67 | 34.2 | 30.6 |
| V0 | raw+size | t=0.55, m=5 | 2,3,1,5,3,3,4,4 | 1.88 | 36.2 | 18.8 | 3,3,2,4,2,3 | 2.17 | 27.3 | 23.7 |
| V0 | z+size | c=2.4, m=5 | 4,3,2,3,4,3,4,3 | 1.75 | 38.0 | 20.7 | 3,2,2,4,3,3 | 2.17 | 23.4 | 19.8 |
| V0 | reference K | – | 4,4,4,8,4,4,4,8 | 0.00 | 34.6 | 17.3 | 4,4,7,4,4,7 | 0.00 | 24.0 | 20.4 |
| V2 | K = 2 | – | 2,2,2,2,2,2,2,2 | 3.00 | 35.7 | 20.0 | 2,2,2,2,2,2 | 3.00 | 31.2 | 28.3 |
| V2 | raw | t = 0.075 | 3,4,3,4,6,4,4,6 | 1.25 | 36.6 | 20.8 | 3,2,3,4,2,2 | 2.33 | 27.3 | 24.4 |
| V2 | z | c = -0.1 | 5,4,4,4,5,3,5,6 | 1.25 | 34.1 | 18.4 | 4,5,8,8,5,10 | 1.67 | 9.4 | 6.5 |
| V2 | gap | – | 2,2,2,3,2,2,5,2 | 2.75 | 34.2 | 18.4 | 9,2,3,2,4,2 | 3.00 | 26.0 | 23.1 |
| V2 | raw+size | t=0.1, m=5 | 3,4,2,6,4,5,5,8 | 0.88 | 36.9 | 21.1 | 3,3,3,4,4,2 | 1.83 | 18.3 | 15.4 |
| V2 | z+size | c=0, m=5 | 3,4,4,6,4,4,5,8 | 0.50 | 36.5 | 20.7 | 3,4,6,4,4,7 | 0.33 | 8.4 | 5.5 |
| V2 | reference K | – | 4,4,4,8,4,4,4,8 | 0.00 | 37.6 | 21.8 | 4,4,7,4,4,7 | 0.00 | 8.6 | 5.7 |
| V3 | K = 2 | – | 2,2,2,2,2,2,2,2 | 3.00 | 35.8 | 20.0 | 2,2,2,2,2,2 | 3.00 | 31.2 | 28.3 |
| V3 | raw | t = 0.1 | 5,5,3,6,6,6,4,7 | 1.25 | 37.5 | 21.7 | 4,4,2,4,4,3 | 1.50 | 18.2 | 15.3 |
| V3 | z | c = -0.1 | 5,4,3,6,6,3,4,5 | 1.25 | 34.8 | 19.0 | 4,4,7,8,5,10 | 1.33 | 9.3 | 6.5 |
| V3 | gap | – | 2,4,3,2,2,2,2,2 | 2.62 | 35.2 | 19.4 | 9,2,2,2,4,2 | 3.17 | 26.1 | 23.2 |
| V3 | raw+size | t=0.1, m=5 | 3,3,2,5,4,5,4,7 | 1.12 | 36.6 | 20.8 | 3,3,2,4,4,2 | 2.00 | 18.4 | 15.5 |
| V3 | z+size | c=0, m=5 | 4,3,4,5,4,4,4,6 | 0.75 | 36.2 | 20.4 | 3,4,5,4,4,7 | 0.50 | 8.9 | 6.0 |
| V3 | reference K | – | 4,4,4,8,4,4,4,8 | 0.00 | 37.2 | 21.4 | 4,4,7,4,4,7 | 0.00 | 8.6 | 5.7 |

## Per recording: speakers (seed DER %) per rule

### V0

| Session | Track | Reference K | K = 2 | raw | z | gap | raw+size | z+size | reference K |
|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | 4 | 2 (26.2) | 2 (26.2) | 5 (24.5) | 2 (26.2) | 2 (26.1) | 4 (54.0) | 4 (25.4) |
| 20260908-1 | R1 | 4 | 2 (21.7) | 4 (20.2) | 4 (20.2) | 2 (21.7) | 3 (19.2) | 4 (23.6) | 4 (20.2) |
| 20260908-2 | D1 | 4 | 2 (24.4) | 3 (25.1) | 5 (26.2) | 2 (24.4) | 3 (24.4) | 3 (25.3) | 4 (25.8) |
| 20260908-2 | R1 | 4 | 2 (26.8) | 3 (27.4) | 2 (26.8) | 2 (26.8) | 3 (29.7) | 3 (29.7) | 4 (28.0) |
| 20260923-2 | D1 | 4 | 2 (36.2) | 4 (45.5) | 10 (56.5) | 2 (36.2) | 1 (51.8) | 2 (49.3) | 4 (45.5) |
| 20260923-2 | R1 | 4 | 2 (40.8) | 8 (29.6) | 3 (40.8) | 2 (40.8) | 4 (23.1) | 4 (23.1) | 4 (43.6) |
| 20260924-5 | D1 | 8 | 2 (65.7) | 2 (65.7) | 2 (65.7) | 2 (65.7) | 5 (55.1) | 3 (50.2) | 8 (49.8) |
| 20260924-5 | R1 | 8 | 2 (58.1) | 8 (46.6) | 10 (46.6) | 3 (58.8) | 4 (54.3) | 3 (50.9) | 8 (46.6) |
| 20260923-1 | D1 | 4 | 2 (54.1) | 3 (35.6) | 3 (35.6) | 3 (35.6) | 3 (27.8) | 3 (29.1) | 4 (37.1) |
| 20260923-1 | R1 | 4 | 2 (39.8) | 4 (16.6) | 4 (16.6) | 2 (39.8) | 4 (16.0) | 4 (16.0) | 4 (16.6) |
| 20260923-5 | D1 | 4 | 2 (18.3) | 2 (18.3) | 3 (2.4) | 2 (18.3) | 3 (4.5) | 2 (26.8) | 4 (2.4) |
| 20260923-5 | R1 | 4 | 2 (22.7) | 2 (22.7) | 3 (21.5) | 2 (22.7) | 2 (22.7) | 3 (1.2) | 4 (0.0) |
| 20260924-2 | D1 | 7 | 2 (32.8) | 3 (32.8) | 6 (29.7) | 3 (32.8) | 2 (32.8) | 2 (32.8) | 7 (29.7) |
| 20260924-2 | R1 | 7 | 2 (43.8) | 2 (43.8) | 6 (41.1) | 2 (43.8) | 3 (41.9) | 3 (30.3) | 7 (41.1) |

### V2

| Session | Track | Reference K | K = 2 | raw | z | gap | raw+size | z+size | reference K |
|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | 4 | 2 (25.3) | 3 (26.2) | 5 (26.7) | 2 (25.3) | 3 (26.2) | 3 (26.2) | 4 (28.0) |
| 20260908-1 | R1 | 4 | 2 (25.2) | 6 (27.6) | 5 (26.1) | 2 (25.2) | 4 (25.1) | 4 (25.1) | 4 (25.1) |
| 20260908-2 | D1 | 4 | 2 (31.2) | 4 (27.3) | 4 (27.3) | 2 (31.2) | 4 (26.8) | 4 (26.8) | 4 (27.3) |
| 20260908-2 | R1 | 4 | 2 (30.0) | 4 (36.0) | 3 (27.0) | 2 (30.0) | 5 (42.3) | 4 (36.0) | 4 (36.0) |
| 20260923-2 | D1 | 4 | 2 (34.7) | 3 (36.1) | 4 (38.1) | 2 (34.7) | 2 (34.7) | 4 (42.2) | 4 (38.1) |
| 20260923-2 | R1 | 4 | 2 (44.6) | 4 (38.7) | 5 (26.1) | 5 (26.1) | 5 (26.1) | 5 (26.1) | 4 (38.7) |
| 20260924-5 | D1 | 8 | 2 (45.6) | 4 (43.8) | 4 (43.8) | 3 (45.6) | 6 (45.6) | 6 (45.6) | 8 (47.0) |
| 20260924-5 | R1 | 8 | 2 (44.3) | 6 (50.1) | 6 (50.1) | 2 (44.3) | 8 (52.3) | 8 (52.3) | 8 (52.3) |
| 20260923-1 | D1 | 4 | 2 (31.4) | 3 (30.5) | 4 (24.2) | 9 (33.9) | 3 (25.1) | 3 (25.1) | 4 (24.2) |
| 20260923-1 | R1 | 4 | 2 (35.5) | 4 (11.5) | 8 (14.5) | 2 (35.5) | 4 (11.5) | 4 (11.5) | 4 (11.5) |
| 20260923-5 | D1 | 4 | 2 (15.9) | 2 (15.9) | 5 (3.4) | 2 (15.9) | 3 (2.6) | 4 (0.9) | 4 (3.0) |
| 20260923-5 | R1 | 4 | 2 (28.1) | 2 (28.1) | 5 (0.7) | 4 (0.0) | 4 (0.0) | 4 (0.0) | 4 (0.0) |
| 20260924-2 | D1 | 7 | 2 (40.9) | 3 (40.2) | 8 (6.1) | 3 (40.2) | 3 (40.2) | 6 (4.5) | 7 (6.1) |
| 20260924-2 | R1 | 7 | 2 (41.3) | 2 (41.3) | 10 (11.8) | 2 (41.3) | 2 (41.3) | 7 (12.5) | 7 (10.9) |

### V3

| Session | Track | Reference K | K = 2 | raw | z | gap | raw+size | z+size | reference K |
|---|---|---|---|---|---|---|---|---|---|
| 20260908-1 | D1 | 4 | 2 (25.3) | 5 (28.0) | 5 (28.0) | 2 (25.3) | 3 (26.2) | 4 (29.8) | 4 (28.0) |
| 20260908-1 | R1 | 4 | 2 (25.2) | 6 (27.6) | 6 (27.6) | 2 (25.2) | 4 (25.1) | 4 (25.1) | 4 (25.1) |
| 20260908-2 | D1 | 4 | 2 (31.2) | 5 (27.3) | 4 (27.3) | 4 (27.3) | 3 (25.4) | 3 (25.4) | 4 (27.3) |
| 20260908-2 | R1 | 4 | 2 (29.9) | 6 (41.4) | 3 (27.9) | 2 (29.9) | 5 (41.4) | 4 (35.1) | 4 (35.1) |
| 20260923-2 | D1 | 4 | 2 (34.7) | 3 (36.1) | 3 (36.1) | 3 (36.1) | 2 (34.7) | 4 (40.1) | 4 (44.2) |
| 20260923-2 | R1 | 4 | 2 (44.6) | 4 (26.1) | 4 (26.1) | 2 (44.6) | 4 (26.1) | 4 (26.1) | 4 (26.1) |
| 20260924-5 | D1 | 8 | 2 (45.6) | 6 (46.3) | 6 (46.3) | 2 (45.6) | 5 (45.6) | 5 (45.6) | 8 (47.9) |
| 20260924-5 | R1 | 8 | 2 (44.8) | 7 (52.8) | 5 (50.6) | 2 (44.8) | 7 (52.8) | 6 (52.0) | 8 (52.8) |
| 20260923-1 | D1 | 4 | 2 (31.4) | 4 (24.2) | 4 (24.2) | 9 (33.9) | 3 (25.1) | 3 (25.1) | 4 (24.2) |
| 20260923-1 | R1 | 4 | 2 (35.5) | 4 (11.5) | 8 (14.5) | 2 (35.5) | 4 (11.5) | 4 (11.5) | 4 (11.5) |
| 20260923-5 | D1 | 4 | 2 (15.9) | 4 (2.9) | 4 (2.9) | 2 (15.9) | 3 (2.6) | 4 (4.0) | 4 (2.9) |
| 20260923-5 | R1 | 4 | 2 (28.1) | 4 (0.0) | 5 (0.7) | 4 (0.0) | 4 (0.0) | 4 (0.0) | 4 (0.0) |
| 20260924-2 | D1 | 7 | 2 (40.9) | 2 (40.9) | 7 (6.1) | 2 (40.9) | 2 (40.9) | 5 (3.8) | 7 (6.1) |
| 20260924-2 | R1 | 7 | 2 (41.3) | 3 (40.3) | 10 (11.8) | 2 (41.3) | 2 (41.3) | 7 (12.5) | 7 (10.9) |

## Observations

### Variants V0, V2 and V3, all 7 dev sessions

- With average linkage (V2, V3) the merge score falls steadily as K decreases. The figure shows no marked bend
  at the reference speaker count, and the largest-drop rule (gap) picks 2 speakers in 9 of the 14 recordings
  (V2); on 20260923-1 D1 it picks 9.
- A fixed threshold on the raw score does not carry over. Chosen on the tune recordings (t = 0.075 for V2),
  it gives 2–4 speakers on the hold-out recordings (mean absolute error 2.33).
- A threshold set per recording (z: mean + c · spread of the seed-pair scores of that recording), chosen on
  the tune recordings, gives c = −0.1 for both V2 and V3. c = 0 has the same tune error (1.25); c = −0.1 has
  the lower tune seed DER (V2 34.1 % against 37.2 %; V3 34.8 % against 36.9 %). With c = −0.1:
  - on the hold-out recordings the clustering finds 4, 5, 8 (D1) and 8, 5, 10 (R1) speakers with V2, and
    4, 4, 7 (D1) and 8, 5, 10 (R1) with V3, against 4, 4, 7: mean absolute error 1.67 (V2) and 1.33 (V3).
    The extra speakers are on R1;
  - seed DER there is 9.4 % (V2) and 9.3 % (V3), against 31.2 % at K = 2 and 8.6 % at the reference K.
- On the tune recordings the same rule gives 5, 4, 4, 4 (D1) and 5, 3, 5, 6 (R1) speakers with V2 against
  4, 4, 4, 8. The mean absolute error is 1.25 for V2 and V3. Seed DER is 34.1 % (V2) and 34.8 % (V3),
  against 35.7–35.8 % at K = 2 and 37.2–37.6 % at the reference K.
- Sensitivity (V2): between c = −0.2 and 0.0, hold-out seed DER is 9.3–10.3 % and the tune mean error
  1.25–1.88. At c = −0.3 the tune recordings get 2–3 speakers; at c = 0.1 most recordings get 6–10.
- The size rule (z+size, c = 0, m = 5 s) has the smallest tune error (0.50 for V2, 0.75 for V3) and a hold-out
  error of 0.33 (V2) and 0.50 (V3). Its seed DER (V2) is 36.5 % on the tune recordings and 8.4 % on the
  hold-out recordings.
- Readapt (V0): the raw rules chosen on the tune recordings (raw t = 0.325, error 1.75; raw+size, error 1.88)
  give 2–4 speakers on the hold-out recordings (errors 2.33 and 2.17). With z, c = 1.1, the tune error is
  2.38, the hold-out error 0.83 and hold-out seed DER 27.1 %. Even at the reference K, V0's hold-out seed DER
  is 24.0 %, against 8.6 % with average linkage.
- Seed DER covers the seed pieces only (pieces of at least 2 s); the final labelling also includes the
  shorter pieces.
