# Why solo speech gets the wrong label

Generated 2026-12-02T13:23 by `scripts/solo_error_check.py` (variant V6 through B3, D1 and R1). An analysis that uses the reference, not a system result.

```
Diagnostic: why does solo speech get the wrong speaker label?

Analyses the solo speech (exactly one reference speaker talks) of a saved run (default: V6, trainset detector 0.5,
through B3). The reference is used, so this is an analysis, not a system result. No setting is chosen here; the
hold-out sessions are shown only to describe how the tune sessions differ from them.

1. Solo confusion by cause. Every wrongly labelled second gets the first cause that applies:
     in a detected region   the second lies in a detected overlap region (false region or its edge)
     speaker without label  the scorer paired no system label with this speaker
     mixed stretch          the speaker is not the main speaker of the piece or gap stretch; one label per
                            stretch cannot be right for everyone
     tracking               the candidate list was right, the tracking changed it
     seed                   main speaker of a seed piece (at least 2 s): the clustering put it in a wrong cluster
     short piece            main speaker of a shorter piece: assigned to a wrong cluster
     gap stretch            main speaker of a stretch outside the pieces: wrong best score

2. Ladder of labellings of the solo pieces (before the tracking). Same pieces, UBM and scoring in every step:
     V6                     the saved labels (the script first reproduces them from the saved seed labels)
     perfect seeds          each seed piece is labelled with its main reference speaker; the speaker models and the
                            assignment of the shorter pieces then run as in the clustering module
     perfect models         one model per reference speaker from all the pieces where that speaker talks most; every piece is
                            labelled by the best-scoring model, its own frames left out of the model
     perfect piece labels   each piece gets its main reference speaker; what remains is mixed pieces
   V6 -> perfect seeds: cost of the clustering. perfect models: what the GMM scoring can do with correct models.
   perfect piece labels: cost of the segmentation.

Fixed before the first run: a cause or step counts as worth working on when it is at least 3 points of DER on D1 and
on R1 (tune).

Added after the first run (it does not enter the criterion): the errors of the "lost" speakers, who have more than
80 % of their solo speech wrongly labelled in the final output. No speaker lies between 33 and 80 %, so the limit is
not critical. The cause "speaker without label" is narrower, because the scorer also pairs leftover labels.
```

## Results

### 1. Solo confusion by cause (points of DER, final B3 output)

| Cause | tune D1 | tune R1 | hold-out D1 | hold-out R1 |
|---|---|---|---|---|
| in a detected region | 0.7 | 0.6 | 0.1 | 0.1 |
| speaker without label | 0.8 | 1.2 | 0.6 | 0.0 |
| mixed stretch | 1.5 | 1.5 | 0.4 | 0.3 |
| tracking | 0.7 | 0.5 | 0.1 | 0.0 |
| seed | 1.9 | 1.8 | 2.2 | 1.2 |
| short piece | 6.1 | 6.4 | 3.4 | 2.6 |
| gap stretch | 0.3 | 0.3 | 0.1 | 0.0 |
| **solo confusion** | **12.0** | **12.3** | **7.0** | **4.2** |
| wrong, % of the solo speech | 20.8 | 21.2 | 7.6 | 4.6 |
| tracking: fixed / broke, points | 1.4 / 0.7 | 0.9 / 0.6 | 1.5 / 0.1 | 0.5 / 0.0 |

### 2. Ladder: wrongly labelled solo speech in the solo pieces

Points of DER; in brackets % of the solo speech in the scored pieces. Before the tracking, so V6 differs from table 1.

| Labels | tune D1 | tune R1 | hold-out D1 | hold-out R1 |
|---|---|---|---|---|
| V6 | 11.5 (20.9) | 11.6 (21.0) | 8.1 (8.9) | 4.6 (5.1) |
| perfect seeds | 6.6 (12.0) | 6.8 (12.3) | 3.3 (3.7) | 2.0 (2.2) |
| perfect models | 6.7 (12.2) | 6.8 (12.3) | 2.5 (2.8) | 1.5 (1.7) |
| perfect piece labels | 2.2 (3.9) | 2.2 (3.9) | 0.5 (0.5) | 0.4 (0.4) |

### 3. By piece length (D1 and R1 together)

*Share*: of the solo speech in the scored pieces. *Overlap*: mean part of a piece that is not solo speech. Steps: wrong, % of the solo speech in these pieces. *Share of errors*: of all V6 errors of the group.

| Length | Sessions | Share, % | Overlap, % | V6 | perfect seeds | perfect models | perfect piece labels | Share of errors, % |
|---|---|---|---|---|---|---|---|---|
| 0.5–1 s | tune | 14.4 | 18.5 | 23.6 | 18.1 | 15.8 | 1.6 | 16.2 |
| 0.5–1 s | hold-out | 10.1 | 2.7 | 11.7 | 8.3 | 5.2 | 0.1 | 16.9 |
| 1–2 s | tune | 54.4 | 20.3 | 20.7 | 14.0 | 11.9 | 3.3 | 53.8 |
| 1–2 s | hold-out | 45.3 | 4.3 | 6.9 | 4.0 | 2.4 | 0.4 | 44.8 |
| 2–4 s | tune | 28.8 | 19.0 | 19.7 | 5.4 | 10.8 | 5.4 | 27.0 |
| 2–4 s | hold-out | 35.5 | 4.1 | 5.8 | 0.5 | 1.2 | 0.5 | 29.2 |
| 4 s and longer | tune | 2.4 | 26.1 | 25.7 | 13.7 | 16.6 | 13.7 | 2.9 |
| 4 s and longer | hold-out | 9.1 | 2.5 | 7.0 | 1.1 | 2.4 | 1.1 | 9.1 |

### 4. By overlap left inside the piece (D1 and R1 together)

| Overlap in the piece | Sessions | Share of solo speech, % | V6 | perfect seeds | perfect models | perfect piece labels |
|---|---|---|---|---|---|---|
| no overlap | tune | 66.7 | 15.5 | 7.7 | 7.2 | 0.2 |
| no overlap | hold-out | 95.4 | 5.9 | 2.2 | 1.5 | 0.0 |
| up to 25 % | tune | 17.2 | 28.1 | 17.5 | 17.2 | 10.0 |
| up to 25 % | hold-out | 2.6 | 30.0 | 15.6 | 14.4 | 8.9 |
| more than 25 % | tune | 16.1 | 36.0 | 24.9 | 27.8 | 12.8 |
| more than 25 % | hold-out | 2.0 | 32.7 | 20.3 | 20.7 | 11.2 |

### 5. By speaker (final B3 output)

Share: of the solo speech of the session. *Mostly labelled as*: the speaker whose label the errors get most often, with its part of this speaker's errors.

| Sessions | Session | Speaker | Solo, s | Share, % | D1 wrong, % | R1 wrong, % | D1 mostly labelled as | R1 mostly labelled as |
|---|---|---|---|---|---|---|---|---|
| tune | 20260908-1 | P006 | 76 | 8.0 | 10.0 | 13.8 | P008 (50 %) | P008 (47 %) |
| tune | 20260908-1 | P007 | 581 | 61.1 | 20.2 | 20.0 | P008 (42 %) | P008 (39 %) |
| tune | 20260908-1 | P008 | 256 | 26.9 | 7.1 | 10.4 | P007 (66 %) | P007 (49 %) |
| tune | 20260908-1 | P009 | 38 | 4.0 | 98.3 | 92.8 | P008 (78 %) | P008 (96 %) |
| tune | 20260908-2 | P006 | 107 | 8.8 | 11.2 | 16.6 | P007 (37 %) | P007 (45 %) |
| tune | 20260908-2 | P007 | 751 | 61.8 | 23.9 | 27.4 | P006 (43 %) | P006 (43 %) |
| tune | 20260908-2 | P008 | 309 | 25.4 | 8.9 | 7.2 | P006 (36 %) | P006 (44 %) |
| tune | 20260908-2 | P009 | 49 | 4.0 | 90.9 | 90.8 | P008 (64 %) | P008 (70 %) |
| tune | 20260923-2 | P029 | 574 | 55.1 | 2.3 | 6.5 | P030 (73 %) | P030 (38 %) |
| tune | 20260923-2 | P030 | 320 | 30.7 | 31.7 | 19.1 | P031 (57 %) | P031 (36 %) |
| tune | 20260923-2 | P031 | 106 | 10.1 | 10.1 | 3.9 | P029 (89 %) | unpaired label (43 %) |
| tune | 20260923-2 | P033 | 42 | 4.0 | 100.0 | 100.0 | P030 (55 %) | P030 (84 %) |
| tune | 20260924-5 | P037 | 396 | 48.8 | 5.4 | 4.5 | P041 (70 %) | P041 (91 %) |
| tune | 20260924-5 | P038 | 92 | 11.3 | 97.4 | 98.5 | P037 (87 %) | P037 (92 %) |
| tune | 20260924-5 | P039 | 2 | 0.2 | 100.0 | 100.0 | P037 (82 %) | P037 (82 %) |
| tune | 20260924-5 | P040 | 10 | 1.2 | 100.0 | 100.0 | P037 (59 %) | P037 (53 %) |
| tune | 20260924-5 | P041 | 214 | 26.4 | 3.5 | 5.9 | P037 (79 %) | P037 (53 %) |
| tune | 20260924-5 | P042 | 65 | 8.0 | 97.2 | 99.7 | P041 (94 %) | P041 (93 %) |
| tune | 20260924-5 | P043 | 19 | 2.3 | 100.0 | 100.0 | P041 (96 %) | P041 (86 %) |
| tune | 20260924-5 | P044 | 13 | 1.6 | 96.4 | 100.0 | P041 (79 %) | P041 (94 %) |
| hold-out | 20260923-1 | P029 | 557 | 55.7 | 2.3 | 4.5 | P030 (60 %) | P030 (75 %) |
| hold-out | 20260923-1 | P030 | 148 | 14.8 | 6.6 | 8.6 | P029 (83 %) | unpaired label (44 %) |
| hold-out | 20260923-1 | P031 | 118 | 11.8 | 98.8 | 6.6 | P030 (95 %) | P029 (39 %) |
| hold-out | 20260923-1 | P032 | 177 | 17.7 | 6.9 | 2.6 | P030 (56 %) | P030 (100 %) |
| hold-out | 20260923-5 | P033 | 24 | 1.8 | 100.0 | 7.3 | P034 (61 %) | P036 (100 %) |
| hold-out | 20260923-5 | P034 | 146 | 10.7 | 0.0 | 0.0 | – | – |
| hold-out | 20260923-5 | P035 | 460 | 33.7 | 0.8 | 1.5 | unpaired label (76 %) | unpaired label (67 %) |
| hold-out | 20260923-5 | P036 | 737 | 53.9 | 1.4 | 0.0 | P035 (60 %) | P033 (71 %) |
| hold-out | 20260924-2 | P029 | 82 | 7.1 | 81.1 | 99.7 | P035 (58 %) | P035 (90 %) |
| hold-out | 20260924-2 | P030 | 124 | 10.8 | 0.7 | 0.2 | P035 (100 %) | P035 (100 %) |
| hold-out | 20260924-2 | P031 | 93 | 8.2 | 2.4 | 1.2 | P035 (100 %) | P036 (100 %) |
| hold-out | 20260924-2 | P032 | 5 | 0.5 | 100.0 | 24.9 | P035 (100 %) | P035 (61 %) |
| hold-out | 20260924-2 | P034 | 0 | 0.0 | 100.0 | 100.0 | P035 (100 %) | P032 (100 %) |
| hold-out | 20260924-2 | P035 | 296 | 25.9 | 0.6 | 5.1 | P031 (28 %) | unpaired label (49 %) |
| hold-out | 20260924-2 | P036 | 544 | 47.5 | 0.3 | 0.2 | P035 (36 %) | P035 (100 %) |

### 6. Same two speakers in different sessions: EER of the CLR

Pieces of at least 1 s of these two speakers only (number of pieces in brackets; at least 8 each). Same voices, different recording.

| Pair | Sessions | Session | D1 | R1 |
|---|---|---|---|---|
| P006–P007 | tune | 20260908-1 | 0.403 (51, 311) | 0.409 (52, 316) |
| P006–P007 | tune | 20260908-2 | 0.416 (72, 437) | 0.433 (67, 437) |
| P006–P008 | tune | 20260908-1 | 0.243 (51, 167) | 0.266 (52, 161) |
| P006–P008 | tune | 20260908-2 | 0.223 (72, 211) | 0.253 (67, 225) |
| P006–P009 | tune | 20260908-1 | 0.264 (51, 29) | 0.268 (52, 24) |
| P006–P009 | tune | 20260908-2 | 0.316 (72, 33) | 0.283 (67, 35) |
| P007–P008 | tune | 20260908-1 | 0.327 (311, 167) | 0.351 (316, 161) |
| P007–P008 | tune | 20260908-2 | 0.331 (437, 211) | 0.341 (437, 225) |
| P007–P009 | tune | 20260908-1 | 0.403 (311, 29) | 0.415 (316, 24) |
| P007–P009 | tune | 20260908-2 | 0.405 (437, 33) | 0.405 (437, 35) |
| P008–P009 | tune | 20260908-1 | 0.349 (167, 29) | 0.383 (161, 24) |
| P008–P009 | tune | 20260908-2 | 0.310 (211, 33) | 0.339 (225, 35) |
| P029–P030 | tune | 20260923-2 | 0.360 (302, 171) | 0.327 (305, 194) |
| P029–P030 | hold-out | 20260923-1 | 0.348 (284, 74) | 0.250 (273, 83) |
| P029–P030 | hold-out | 20260924-2 | 0.221 (38, 57) | 0.108 (43, 56) |
| P029–P031 | tune | 20260923-2 | 0.309 (302, 59) | 0.226 (305, 72) |
| P029–P031 | hold-out | 20260923-1 | 0.283 (284, 59) | 0.164 (273, 72) |
| P029–P031 | hold-out | 20260924-2 | 0.156 (38, 47) | 0.099 (43, 49) |
| P029–P032 | hold-out | 20260923-1 | 0.348 (284, 97) | 0.233 (273, 91) |
| P029–P032 | hold-out | 20260924-2 | 0.294 (38, 24) | 0.245 (43, 22) |
| P030–P031 | tune | 20260923-2 | 0.452 (171, 59) | 0.309 (194, 72) |
| P030–P031 | hold-out | 20260923-1 | 0.374 (74, 59) | 0.254 (83, 72) |
| P030–P031 | hold-out | 20260924-2 | 0.136 (57, 47) | 0.094 (56, 49) |
| P030–P032 | hold-out | 20260923-1 | 0.315 (74, 97) | 0.268 (83, 91) |
| P030–P032 | hold-out | 20260924-2 | 0.192 (57, 24) | 0.074 (56, 22) |
| P031–P032 | hold-out | 20260923-1 | 0.326 (59, 97) | 0.270 (72, 91) |
| P031–P032 | hold-out | 20260924-2 | 0.168 (47, 24) | 0.141 (49, 22) |
| P035–P036 | hold-out | 20260923-5 | 0.219 (222, 349) | 0.228 (233, 323) |
| P035–P036 | hold-out | 20260924-2 | 0.255 (146, 253) | 0.270 (142, 232) |

### 7. Per recording

Wrong: % of the solo speech, final output. Steps: wrong, % of the solo speech in the scored pieces. EER: mean over the speaker pairs.

| Sessions | Session | Track | Ref. speakers | Labels | Wrong, % | Median piece, s | Overlap in the pieces, % | V6 | perfect seeds | perfect models | perfect piece labels | EER per speaker pair |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tune | 20260908-1 | D1 | 4 | 4 | 19.0 | 1.12 | 17.4 | 17.4 | 11.3 | 12.1 | 4.6 | 0.331 |
| tune | 20260908-1 | R1 | 4 | 4 | 19.9 | 1.12 | 17.7 | 19.2 | 13.0 | 12.5 | 4.4 | 0.349 |
| tune | 20260908-2 | D1 | 4 | 5 | 21.7 | 1.36 | 21.4 | 19.6 | 13.0 | 12.7 | 5.6 | 0.333 |
| tune | 20260908-2 | R1 | 4 | 5 | 23.9 | 1.34 | 22.0 | 22.9 | 12.4 | 12.9 | 5.6 | 0.342 |
| tune | 20260923-2 | D1 | 4 | 5 | 16.1 | 1.50 | 10.5 | 19.5 | 8.0 | 9.2 | 2.1 | 0.398 |
| tune | 20260923-2 | R1 | 4 | 5 | 13.9 | 1.23 | 10.4 | 13.4 | 6.5 | 6.9 | 1.7 | 0.308 |
| tune | 20260924-5 | D1 | 8 | 6 | 27.7 | 1.23 | 28.4 | 28.5 | 16.3 | 15.4 | 3.1 | 0.360 |
| tune | 20260924-5 | R1 | 8 | 4 | 28.4 | 1.27 | 28.5 | 30.3 | 19.1 | 18.2 | 3.8 | 0.359 |
| hold-out | 20260923-1 | D1 | 4 | 4 | 15.1 | 1.39 | 7.2 | 18.1 | 6.2 | 4.5 | 1.4 | 0.332 |
| hold-out | 20260923-1 | R1 | 4 | 6 | 5.0 | 1.37 | 8.3 | 5.4 | 3.6 | 3.5 | 1.2 | 0.240 |
| hold-out | 20260923-5 | D1 | 4 | 4 | 2.8 | 1.44 | 0.0 | 3.3 | 2.0 | 2.2 | 0.0 | 0.254 |
| hold-out | 20260923-5 | R1 | 4 | 6 | 0.7 | 1.38 | 0.0 | 1.2 | 0.5 | 0.3 | 0.0 | 0.172 |
| hold-out | 20260924-2 | D1 | 7 | 8 | 6.9 | 1.50 | 4.8 | 7.6 | 3.4 | 1.9 | 0.4 | 0.242 |
| hold-out | 20260924-2 | R1 | 7 | 10 | 8.8 | 1.50 | 4.6 | 9.4 | 2.9 | 1.9 | 0.2 | 0.201 |

### 8. Added after the first run: lost speakers

*Points*: their part of the solo confusion in points of DER (final output), in brackets % of it. *Seeds*: number of these speakers with no / 1–3 / more than 3 seed pieces. Steps: main-speaker time with a wrong label, % (pieces, before the tracking).

| Speakers | Sessions | Number | Share of solo speech, % | Points | Seeds 0 / 1–3 / >3 | V6 | perfect seeds | perfect models |
|---|---|---|---|---|---|---|---|---|
| lost | tune D1 | 9 of 20 | 8.2 | 4.6 (38 %) | 1 / 4 / 4 | 98.1 | 54.6 | 48.0 |
| lost | tune R1 | 9 of 20 | 8.2 | 4.6 (38 %) | 2 / 2 / 5 | 97.9 | 54.8 | 42.0 |
| lost | hold-out D1 | 5 of 15 | 6.5 | 5.6 (79 %) | 0 / 1 / 4 | 93.3 | 19.2 | 15.1 |
| lost | hold-out R1 | 2 of 15 | 2.3 | 2.1 (51 %) | 0 / 1 / 1 | 100.0 | 30.5 | 11.0 |
| the others | tune D1 | 11 of 20 | 91.8 | 7.4 (62 %) | 0 / 0 / 11 | 12.1 | 5.1 | 6.3 |
| the others | tune R1 | 11 of 20 | 91.8 | 7.6 (62 %) | 0 / 0 / 11 | 12.2 | 5.6 | 7.1 |
| the others | hold-out D1 | 10 of 15 | 93.5 | 1.4 (21 %) | 0 / 0 / 10 | 2.9 | 2.1 | 1.5 |
| the others | hold-out R1 | 13 of 15 | 97.7 | 2.0 (49 %) | 0 / 1 / 12 | 2.6 | 1.2 | 1.2 |

Lost speakers with more than 5 s of solo speech:

| Sessions | Session | Track | Speaker | Solo, s | Seed pieces | Wrong, % (final) |
|---|---|---|---|---|---|---|
| tune | 20260908-1 | D1 | P009 | 38 | 3 | 98.3 |
| tune | 20260908-1 | R1 | P009 | 38 | 3 | 92.8 |
| tune | 20260908-2 | D1 | P009 | 49 | 1 | 90.9 |
| tune | 20260908-2 | R1 | P009 | 49 | 4 | 90.8 |
| tune | 20260923-2 | D1 | P033 | 42 | 10 | 100.0 |
| tune | 20260923-2 | R1 | P033 | 42 | 7 | 100.0 |
| tune | 20260924-5 | D1 | P038 | 91 | 16 | 97.4 |
| tune | 20260924-5 | D1 | P040 | 10 | 1 | 100.0 |
| tune | 20260924-5 | D1 | P042 | 66 | 7 | 97.2 |
| tune | 20260924-5 | D1 | P043 | 19 | 2 | 100.0 |
| tune | 20260924-5 | D1 | P044 | 13 | 4 | 96.4 |
| tune | 20260924-5 | R1 | P038 | 93 | 13 | 98.5 |
| tune | 20260924-5 | R1 | P040 | 10 | 0 | 100.0 |
| tune | 20260924-5 | R1 | P042 | 64 | 10 | 99.7 |
| tune | 20260924-5 | R1 | P043 | 19 | 0 | 100.0 |
| tune | 20260924-5 | R1 | P044 | 13 | 4 | 100.0 |
| hold-out | 20260923-1 | D1 | P031 | 118 | 21 | 98.8 |
| hold-out | 20260923-5 | D1 | P033 | 24 | 4 | 100.0 |
| hold-out | 20260924-2 | D1 | P029 | 82 | 11 | 81.1 |
| hold-out | 20260924-2 | D1 | P032 | 5 | 6 | 100.0 |
| hold-out | 20260924-2 | R1 | P029 | 82 | 7 | 99.7 |

## Observations

- **Criterion (at least 3 points on D1 and R1, tune).** Met: short pieces as the cause (6.1 and 6.4 points), perfect seed clusters (V6 → perfect seeds 4.9 and 4.8), and the scoring with correct models (perfect models → perfect piece labels 4.5 and 4.6). Not met: seeds (1.9 and 1.8), mixed stretches (1.5), speakers without a label (0.8 and 1.2), tracking (0.7 and 0.5), detected regions (0.7 and 0.6), gap stretches (0.3).
- **The clustering and the scoring each cost about half of what relabelling could recover.** Of the 11.5 points in the solo pieces, 4.9 go with perfect seed clusters, 4.5 remain even with one correct model per speaker, and 2.2 are pieces that mix speakers.
- **More model data does not help once the seeds are right:** perfect models (all pieces of a speaker) score the same as perfect seeds (6.7 against 6.6 points on D1, 6.8 on R1 for both).
- **Short pieces are not only an assignment problem.** With perfect seeds, their error on tune falls from 20.7 to 14.0 % (1–2 s) and from 23.6 to 18.1 % (0.5–1 s); the rest remains.
- **The tune sessions are harder at the same piece length and without overlap.** 1–2 s pieces: 20.7 % wrong on tune, 6.9 % on hold-out; with perfect models 11.9 and 2.4 %. Pieces without overlap: 15.5 and 5.9 %; with perfect models 7.2 and 1.5 %.
- **Pieces with overlap are worse in both groups** (28–36 % wrong) and hold 33 % of the solo speech in the tune pieces, 5 % on hold-out.
- **The tracking helps on balance:** it fixes 1.4 and breaks 0.7 points on tune D1, 0.9 and 0.6 on R1.
- **The same voices are easier in other recordings.** P029, P030 and P031: pair EER on R1 0.23–0.33 in 20260923-2 (tune), 0.16–0.25 in 20260923-1 and 0.09–0.11 in 20260924-2 (hold-out). On D1 0.31–0.45, 0.28–0.37 and 0.14–0.22.
- **The pairs with P007 are hard in both 20260908 sessions and on both tracks:** EER 0.40–0.43 with P006 and 0.40–0.42 with P009, 0.33–0.35 with P008.

Added after the first run (table 8):
- **Lost speakers cost 4.6 points on D1 and on R1,** 38 % of the solo confusion, with 8 % of the solo speech. 9 of the 20 speakers (counted per session) are lost on each track; on hold-out 5 and 2 of 15.
- **Most of them have few seed pieces:** 5 (D1) and 4 (R1) of the 9 have at most three. But P033 (10 and 7), P038 (16 and 13) and P042 (7 and 10) have more and are still merged into other speakers.
- **Perfect seeds bring back less than half of them:** 55 % of their main-speaker time stays wrong on tune, against 98 % with V6.
