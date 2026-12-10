# Evaluation set: runs, partial scores and development check

Written 2026-12-10. All numbers below come from the runs of 10 December 2026 (00:04–07:10).
Nothing has been submitted yet; section 9 lists what still has to be settled first.

## Contents

1. Summary
2. The evaluation set
3. What the oracle VAD gives: overlap timing and speaker count
4. How the evaluation set was run
5. Partial scores: what can be measured without the reference
6. Development check of the extra inputs
7. Results on the evaluation set
8. D1 vs R1
9. Open points before submission
10. Files, code changes and how to reproduce

---

## 1. Summary

- The evaluation set has 18 sessions, each with a D1 and an R1 recording (36 recordings, about 25 minutes each), an
  oracle-VAD table and a speaker count per session. The reference (who spoke when) is hidden.
- **The eval set has much more overlap than the development set:** 42.6 % of the speech, against about 25 % on dev.
  A system that never gives two labels at the same moment loses about 36 points of DER to missed speech alone.
- **The oracle VAD keeps the speech turns apart:** its rows overlap where people talk at the same time. So the overlap
  regions (and the number of people talking) are given by the VAD. The development pipeline merged the VAD into one
  speech track and found overlap with the trained detector.
- Two systems were run on all 36 recordings:
  - **A_frozen:** the frozen configuration, exactly as tuned on dev (overlap from the detector).
  - **B_vad:** the same system with the overlap regions taken from the VAD.
- **B was chosen by a development check with a rule fixed before the run** (section 6): on the tune sessions it
  lowers the DER from 37.5 / 37.9 % to 32.3 / 30.0 % (D1 / R1); hold-out stays about the same (12.3 / 9.1 against
  13.3 / 9.0 %). Giving the clustering the speaker count did not meet the rule.
- **On the eval set, only part of the DER can be measured** (section 5): missed speech and false alarm exactly,
  confusion only as a lower bound. The lower bound on the DER is

  | System | D1 | R1 |
  |---|---|---|
  | A_frozen | 37.4 % | 37.9 % |
  | B_vad | **29.4 %** | **24.8 %** |

  B is lower on 35 of the 36 recordings. The real DER is higher than these bounds: on dev the bound missed about
  13–17 points of confusion on the tune sessions.

---

## 2. The evaluation set

The released files, unzipped into one evaluation-set folder (read-only):

```
<evaluation set folder>/
├── EAR1_Test_D1_audio/<session>.wav        18 recordings, fixed microphone
├── EAR1_Test_R1_audio/<session>.wav        18 recordings, moving microphone
└── EAR1_Test_oracle_vad/
    ├── D1/oracle_vad.tsv                   session_id, start_s, end_s
    ├── D1/speaker_counts.tsv               session_id, speaker_count
    ├── R1/oracle_vad.tsv
    └── R1/speaker_counts.tsv
```

| Property | Value |
|---|---|
| Sessions | 20261120-1 … -5, 20261122-1 … -5, 20261124-2 … -9 (18) |
| Audio | 48 kHz, mono, about 25 minutes per recording; **R1 of 20261120-3 is only 8.9 minutes** (D1: 25.3 minutes) |
| Total | D1 453 minutes of audio, 426 minutes of speech; R1 436 minutes of audio, 411 minutes of speech |
| Speakers per session | 5, 6 or 7 (`speaker_counts.tsv`, the same for D1 and R1) |
| Reference | hidden; scored by the organisers |

Speech covers about 94 % of each recording: the conversations are nearly continuous.

### Overlap

| | D1 | R1 |
|---|---|---|
| Overlap, % of the speech | 42.6 | 42.7 |
| Speech with 1 / 2 / 3 / 4 or more speakers, % | 57.4 / 31.5 / 9.2 / 2.0 | 57.3 / 31.4 / 9.2 / 2.1 |
| Missed speech if the system never gives two labels at once (% of speaker time) | 35.9 | 36.0 |
| Missed speech if the system gives at most two labels at once | 8.6 | 8.7 |

The pipeline gives at most two labels at a moment (SepFormer separates an overlap into two streams), so 8.6 % is the
floor of its missed speech on eval, even with perfect overlap handling.

Per session (D1; R1 is the same except for the shorter 20261120-3):

| Session | Speakers given | Overlap, % of speech | Most people talking at once | Missed speech with one label at a time, % |
|---|---|---|---|---|
| 20261120-1 | 5 | 35.8 | 5 | 31.2 |
| 20261120-2 | 5 | 32.4 | 5 | 28.6 |
| 20261120-3 | 5 | 39.2 | 5 | 31.9 |
| 20261120-4 | 5 | 44.4 | 4 | 35.3 |
| 20261120-5 | 5 | 43.9 | 5 | 36.0 |
| 20261122-1 | 7 | 34.9 | 6 | 31.1 |
| 20261122-2 | 7 | 32.3 | 6 | 30.4 |
| 20261122-3 | 7 | 33.2 | 5 | 29.4 |
| 20261122-4 | 7 | 65.9 | 6 | 52.8 |
| 20261122-5 | 7 | 44.7 | 6 | 39.3 |
| 20261124-2 | 6 | 46.6 | 6 | 36.7 |
| 20261124-3 | 5 | 18.5 | 3 | 16.6 |
| 20261124-4 | 5 | 23.8 | 4 | 20.5 |
| 20261124-5 | 5 | 61.3 | 5 | 44.4 |
| 20261124-6 | 6 | 67.7 | 5 | 49.9 |
| 20261124-7 | 5 | 31.7 | 5 | 28.3 |
| 20261124-8 | 5 | 55.7 | 5 | 40.9 |
| 20261124-9 | 5 | 52.9 | 5 | 39.5 |

---

## 3. What the oracle VAD gives: overlap timing and speaker count

The VAD table has no overlap column. Each row is **one speech turn of one person, with the name removed**, and rows
overlap in time wherever two or more people talk at once. The first rows of session 20261120-1 (D1):

```
row  start   end
 2   16.99   18.35     speaker ?  ███████████
 3   18.13   20.61     speaker ?          ░░░░░░░░░░░░░░░░
                                          18.13–18.35: both rows active → two people talking

13   52.90   56.34     speaker ?  ████████████████████████
14   52.94   54.06     speaker ?   ░░░░░░░░░
                                   52.94–54.06: two people talking
```

Counting the rows active at each moment gives:

- 0 = silence, 1 = one person talking, 2 or more = overlap, and the count is the number of people talking;
- the speech regions (the union of all rows), as the development pipeline used them.

The rows do not say who talks, nor which of two overlapping rows is which voice: the labels remain the system's task.

This reading of the table is an inference, not a documented format, but everything fits it:

- the number of rows active at once never exceeds the session's speaker count;
- the rows look like turns (median 2–3 s, many short replies starting inside another row);
- a merged VAD could never contain overlapping rows.

**Why the development pipeline did not use this.** The VAD format of the evaluation set was not known while the system
was built. The development pipeline therefore took the VAD as one merged speech track (the union of the TextGrid
speaker tiers) and found the overlap with the trained overlap detector. With a merged VAD the detector is required; with
the eval table it can be replaced. On dev, the separate speaker tiers are the answer key, so using them before the eval
format was known would have leaked the reference into the system.

---

## 4. How the evaluation set was run

### Pipeline (frozen configuration)

| Stage | Setting |
|---|---|
| Input | mono recording resampled 48 → 16 kHz; speech regions = union of the VAD rows |
| Wiener filter | gain floor 0.3, noise from the VAD gaps |
| Overlap regions | **A:** trained overlap detector (training-set model, threshold 0.5); **B:** two or more VAD rows active |
| SepFormer | `speechbrain/sepformer-whamr16k`, 0.5 s context, two streams per overlap region |
| Features | MFCC every 10 ms, CMVN per recording, c1 … c19 |
| BIC | 1.5 s windows every 0.75 s, λ = 2, on the solo speech (speech minus overlap) |
| Speaker models | GMM-UBM, 512 Gaussians (`ubm_512.pkl`), MAP means, relevance factor 16 |
| Clustering | AHC, average linkage on CLR, seeds ≥ 2 s, stop at θ = μ + c·σ of the recording's seed-pair CLR, c = −0.1, 1–10 speakers |
| Streams | scored against the final speaker models (not clustered) |
| B3 | Hungarian assignment in overlap, Viterbi tracking (switch penalty 0.25), timeline |

The two systems differ **only** in where the overlap regions come from. The speaker count is estimated by the
clustering in both.

### Running

- `scripts/run_evaluation.py` runs `main.py` through B3 for each recording, 4 recordings in parallel with 4 CPU
  threads each, and writes one RTTM per recording plus one file per track.
- RTTM lines: `SPEAKER <session> 1 <start> <duration> <NA> <NA> <label> <NA> <NA>`, file ID = the session ID as in the
  VAD table (e.g. `20261120-1`). Labels are anonymous (`SPEAKER_00`, …) per recording.
- Run time (wall clock): A 2 h 11 min, development check 58 min, B 3 h 57 min. B takes longer because SepFormer
  separates all of the overlap (42.6 % of the speech) instead of the detected part.
- No recording failed.

---

## 5. Partial scores: what can be measured without the reference

### Why part of the DER can be computed

The DER scorer (`src/analysis_utils.der()`, the NIST md-eval method with zero collar and overlap scored, used for every
development result) cuts the timeline into pieces and adds, per piece of length d with N_ref reference speakers,
N_hyp system labels and N_ok correctly paired labels:

```
missed   += d * max(0, N_ref - N_hyp)
false    += d * max(0, N_hyp - N_ref)
confused += d * (min(N_ref, N_hyp) - N_ok)
total    += d * N_ref
```

- **Missed speech and false alarm need only N_ref**, the number of people talking, which is the number of VAD rows
  active. Both are therefore **exact** on the eval set.
- **Confusion needs to know who is who** (N_ok) and cannot be computed. A **lower bound** can: inside a stretch where
  only one row is active, that row is one person's turn and at most one system label can be that person, so all labelled
  time of the other labels in that row is certainly confusion.

So for each recording: **miss + false alarm + confusion lower bound ≤ DER ≤ the organisers' score**.

`src/vad_scores.py` computes these by calling the same `der()` function, with each VAD row given as its own anonymous
speaker (the count of active speakers is then exact; the confusion of that call is discarded), plus the separate
confusion bound.

### Check on the development set

On dev the reference is known, so the partial scores can be compared with the real scorer. The VAD rows on dev are the
TextGrid intervals with the names removed (the development version of the eval table). Saved timelines of the frozen
system, all 14 development recordings:

| Check | Result |
|---|---|
| Missed speech: VAD rows vs real scorer | identical on all 14 recordings (largest difference 0.000 points) |
| False alarm: VAD rows vs real scorer | identical on all 14 (0.000 points) |
| Confusion lower bound above the real confusion | never (0 of 14) |
| Confusion lower bound vs real confusion, mean over recordings | 2.2 % vs 12.2 % |

**Miss and false alarm from the VAD rows are exact; the confusion bound is far below the real confusion.** Most
confusion is a whole stretch given the wrong label, which the bound cannot see; it sees only label changes inside one
person's turn.

### Comparing dev and eval on the same footing

"DER at least" = miss + false alarm + confusion lower bound, the only number available on both sets:

| DER at least, % | Dev tune D1 / R1 | Dev hold-out D1 / R1 | Eval D1 / R1 |
|---|---|---|---|
| Frozen (A) | 24.3 / 24.3 | 5.7 / 5.3 | **37.4 / 37.9** |
| Overlap from the VAD (B) | 15.3 / 13.8 | 3.7 / 3.8 | **29.4 / 24.8** |

The eval set is harder than both development groups, mainly because of its overlap.

The gap between the bound and the full DER on dev:

| System | Tune D1 / R1 | Hold-out D1 / R1 |
|---|---|---|
| A | 13.2 / 13.6 points | 7.6 / 3.7 points |
| B | 17.0 / 16.2 points | 8.6 / 5.3 points |

If the eval confusion behaves like on the tune sessions, the eval DER would be about 51 % for A and 41–46 % for B
(the bound plus the tune gap). This is only an indication: the leaderboard gives the real values.

---

## 6. Development check of the extra inputs

The eval package gives two inputs the development system did not use: the overlap timing (overlapping VAD rows) and the
speaker count. Both were tested on the 14 development recordings before the second eval run, with the full DER.

### Conditions

| Condition | Overlap regions | Number of speakers |
|---|---|---|
| frozen | detector (B1 results of 30 November reused) | estimated by the clustering |
| count | detector | the reference speaker count (`--k-min` = `--k-max`) |
| vad | two or more VAD rows active (B1 recomputed) | estimated |
| vad_count | two or more VAD rows active | the reference speaker count |

All four use the same B2 and B3 settings (section 4).

### Rule, fixed before the run

A condition is adopted if

- its pooled tune DER is **at least 1 point below frozen on both D1 and R1**, and
- its pooled hold-out DER is **not more than 1 point above frozen on either track**.

Among adopted conditions, the lowest mean tune DER (D1, R1) is used for the second eval run. If none is adopted, the
frozen system stays.

### Results (pooled DER, %)

| Condition | Sessions | Track | DER | Miss | False alarm | Confusion |
|---|---|---|---|---|---|---|
| frozen | tune | D1 | 37.5 | 20.3 | 0.9 | 16.3 |
| frozen | tune | R1 | 37.9 | 20.3 | 0.7 | 16.8 |
| frozen | hold-out | D1 | 13.3 | 4.1 | 0.4 | 8.9 |
| frozen | hold-out | R1 | 9.0 | 4.2 | 0.3 | 4.4 |
| count | tune | D1 | 36.9 | 20.2 | 0.9 | 15.8 |
| count | tune | R1 | 36.9 | 20.3 | 0.7 | 15.8 |
| count | hold-out | D1 | 13.3 | 4.1 | 0.4 | 8.9 |
| count | hold-out | R1 | 8.6 | 4.2 | 0.3 | 4.1 |
| **vad** | tune | D1 | **32.3** | 13.8 | 0.0 | 18.5 |
| **vad** | tune | R1 | **30.0** | 12.0 | 0.0 | 18.0 |
| **vad** | hold-out | D1 | **12.3** | 2.5 | 0.0 | 9.7 |
| **vad** | hold-out | R1 | **9.1** | 3.0 | 0.0 | 6.2 |
| vad_count | tune | D1 | 35.3 | 13.9 | 0.0 | 21.5 |
| vad_count | tune | R1 | 35.7 | 10.1 | 0.0 | 25.6 |
| vad_count | hold-out | D1 | 12.1 | 2.5 | 0.0 | 9.6 |
| vad_count | hold-out | R1 | 8.8 | 3.1 | 0.0 | 5.7 |

The frozen condition was rerun with the current code; it reproduces the saved results of 30 November exactly (same
DER on every recording; the timelines differ only in the sixth decimal of the confidence values).

| Condition | Tune gain D1 / R1, points | Hold-out change D1 / R1, points | Meets the rule |
|---|---|---|---|
| count | +0.6 / +1.0 | 0.0 / −0.4 | no (D1 gain below 1 point) |
| vad | **+5.3 / +7.9** | −1.0 / +0.1 | **yes** |
| vad_count | +2.2 / +2.2 | −1.2 / −0.2 | yes |

**Outcome: vad** (lowest mean tune DER of the two adopted conditions). The second eval run, B_vad, uses it.

### Observations

- **Overlap from the VAD removes most of the error it can reach.**
  - Tune miss falls from 20.3 to 13.8 % (D1) and 12.0 % (R1).
  - False alarm falls to 0: every region given two labels really has two or more people talking.
  - Confusion rises by 1–2 points (16.3 → 18.5 % D1, 16.8 → 18.0 % R1). More stretches get a second label, and part
    of those second labels name the wrong person: missed speech turns partly into confusion.
- **The miss that remains** comes from moments with three or more people (the pipeline gives at most two labels),
  overlap regions where B3 keeps only one label, and streams too short to be scored.
- **Hold-out changes little** (−1.0 / +0.1): its sessions have less overlap, and its miss was already low (about 4 %).
- **The reference speaker count helps little on its own** (−0.6 / −1.0 tune). **Combined with the VAD overlap, it raises
  tune confusion** (18.5 → 21.5 % D1, 18.0 → 25.6 % R1). This fits the earlier finding that extra clusters on the tune
  sessions split the two dominant speakers instead of finding the quiet ones.
- Full per-recording results: `results/eval_dev_check.md`.

---

## 7. Results on the evaluation set

### Pooled per track

| System | Track | Miss, % | False alarm, % | Confusion at least, % | **DER at least, %** | Overlap with two labels, % |
|---|---|---|---|---|---|---|
| A_frozen | D1 | 32.8 | 0.7 | 3.9 | **37.4** | 11.6 |
| A_frozen | R1 | 33.7 | 0.7 | 3.4 | **37.9** | 8.6 |
| B_vad | D1 | 26.4 | 0.0 | 3.0 | **29.4** | 35.1 |
| B_vad | R1 | 21.4 | 0.0 | 3.4 | **24.8** | 53.5 |

"Overlap with two labels" = share of the overlap time (two or more people talking) where the system gives at least two
labels.

### Observations

- **Missed speech dominates A.** At 32.8 / 33.7 %, it is close to the 36 % of a system that never gives two labels.
  A gives two labels on only about a tenth of the overlap (11.6 / 8.6 %). For comparison, on the dev tune sessions the
  detector found 23 % of the overlap.
- **B lowers the DER bound on 35 of the 36 recordings**, by 8.0 points (D1) and 13.1 points (R1) pooled. The gain is in
  missed speech (−6.4 / −12.3 points) and false alarm (−0.7 / −0.7). The confusion bound is about the same.
- **B still misses far more than its floor.** The 8.6 % floor (at most two labels) is far below B's 21–26 % miss. The
  difference is overlap where only one label is given: B keeps two labels on only 35 % (D1) and 53 % (R1) of the
  overlap, although it separates all of it.
- **The one recording where B is not lower:** D1 of 20261120-5 (35.4 against 34.2 %). There B keeps two labels on only
  12.6 % of the overlap.
- **Speaker count.** The labels found per recording range from 2 to 10, while the sessions have 5–7 speakers. The mean
  absolute difference is 1.9 / 1.8 (A, D1 / R1) and 1.6 / 1.9 (B). On R1, B finds fewer labels than speakers given in
  14 of the 18 recordings (one too few in 9).
- **The real DER is higher** than these bounds by the unknown confusion; see section 5 for an indication.

### Per recording

DER at least, %, with its parts. Labels = speaker labels in the system's output.

| Track | Session | Speakers given | Overlap, % | A labels | A miss | A FA | A conf ≥ | **A DER ≥** | B labels | B miss | B FA | B conf ≥ | **B DER ≥** | B two labels in overlap, % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 20261120-1 | 5 | 35.8 | 4 | 27.2 | 1.0 | 3.6 | 31.8 | 4 | 21.0 | 0.0 | 3.3 | 24.2 | 41.3 |
| D1 | 20261120-2 | 5 | 32.4 | 10 | 25.2 | 1.5 | 7.7 | 34.4 | 10 | 20.0 | 0.0 | 3.0 | 23.0 | 37.5 |
| D1 | 20261120-3 | 5 | 39.2 | 7 | 29.5 | 1.1 | 3.4 | 34.1 | 5 | 18.3 | 0.0 | 3.6 | 21.9 | 50.8 |
| D1 | 20261120-4 | 5 | 44.4 | 6 | 32.9 | 0.2 | 3.2 | 36.4 | 6 | 24.8 | 0.0 | 2.8 | 27.6 | 36.6 |
| D1 | 20261120-5 | 5 | 43.9 | 8 | 30.5 | 1.0 | 2.7 | 34.2 | 5 | 32.4 | 0.0 | 3.0 | 35.4 | 12.6 |
| D1 | 20261122-1 | 7 | 34.9 | 7 | 29.2 | 1.1 | 4.4 | 34.6 | 7 | 20.4 | 0.0 | 3.9 | 24.3 | 44.5 |
| D1 | 20261122-2 | 7 | 32.3 | 7 | 27.5 | 0.3 | 4.5 | 32.3 | 9 | 21.0 | 0.0 | 4.0 | 25.0 | 41.9 |
| D1 | 20261122-3 | 7 | 33.2 | 4 | 26.2 | 0.9 | 5.2 | 32.3 | 4 | 15.0 | 0.0 | 4.0 | 19.0 | 61.4 |
| D1 | 20261122-4 | 7 | 65.9 | 9 | 49.3 | 0.5 | 2.4 | 52.2 | 4 | 47.3 | 0.0 | 3.6 | 50.9 | 17.7 |
| D1 | 20261122-5 | 7 | 44.7 | 6 | 36.9 | 0.2 | 2.6 | 39.7 | 5 | 34.8 | 0.0 | 3.1 | 37.9 | 16.6 |
| D1 | 20261124-2 | 6 | 46.6 | 6 | 31.6 | 0.5 | 4.3 | 36.4 | 4 | 20.1 | 0.0 | 3.1 | 23.2 | 56.2 |
| D1 | 20261124-3 | 5 | 18.5 | 6 | 14.6 | 1.8 | 14.2 | 30.7 | 8 | 8.7 | 0.0 | 4.5 | 13.2 | 50.9 |
| D1 | 20261124-4 | 5 | 23.8 | 8 | 19.7 | 0.8 | 3.4 | 23.9 | 5 | 13.9 | 0.0 | 1.9 | 15.8 | 35.2 |
| D1 | 20261124-5 | 5 | 61.3 | 9 | 39.3 | 0.3 | 2.5 | 42.2 | 6 | 27.5 | 0.0 | 2.0 | 29.5 | 49.6 |
| D1 | 20261124-6 | 6 | 67.7 | 5 | 45.5 | 0.1 | 1.8 | 47.5 | 3 | 39.8 | 0.0 | 1.8 | 41.6 | 29.7 |
| D1 | 20261124-7 | 5 | 31.7 | 4 | 26.6 | 0.8 | 3.6 | 30.9 | 5 | 24.8 | 0.0 | 3.2 | 28.0 | 15.3 |
| D1 | 20261124-8 | 5 | 55.7 | 8 | 38.5 | 1.0 | 3.7 | 43.2 | 3 | 28.7 | 0.0 | 3.2 | 32.0 | 37.1 |
| D1 | 20261124-9 | 5 | 52.9 | 8 | 37.6 | 0.1 | 2.3 | 40.0 | 4 | 32.7 | 0.0 | 1.4 | 34.1 | 21.3 |
| R1 | 20261120-1 | 5 | 35.8 | 6 | 25.9 | 1.5 | 6.8 | 34.1 | 3 | 22.4 | 0.0 | 3.5 | 26.0 | 35.6 |
| R1 | 20261120-2 | 5 | 32.2 | 9 | 23.5 | 2.7 | 4.5 | 30.7 | 8 | 16.0 | 0.0 | 2.6 | 18.5 | 54.7 |
| R1 | 20261120-3 | 5 | 37.3 | 2 | 25.4 | 1.2 | 2.7 | 29.3 | 4 | 12.7 | 0.0 | 5.2 | 17.9 | 64.0 |
| R1 | 20261120-4 | 5 | 44.5 | 5 | 31.2 | 1.1 | 2.2 | 34.5 | 9 | 23.7 | 0.0 | 3.2 | 26.9 | 40.8 |
| R1 | 20261120-5 | 5 | 43.9 | 4 | 34.6 | 0.1 | 1.4 | 36.1 | 4 | 29.5 | 0.0 | 1.9 | 31.5 | 22.9 |
| R1 | 20261122-1 | 7 | 34.9 | 8 | 30.1 | 0.3 | 3.9 | 34.2 | 6 | 18.0 | 0.0 | 4.1 | 22.1 | 54.4 |
| R1 | 20261122-2 | 7 | 32.4 | 7 | 29.8 | 0.2 | 2.4 | 32.3 | 6 | 17.9 | 0.0 | 4.7 | 22.6 | 56.0 |
| R1 | 20261122-3 | 7 | 33.2 | 5 | 28.7 | 0.4 | 4.6 | 33.7 | 4 | 12.1 | 0.0 | 4.2 | 16.3 | 73.6 |
| R1 | 20261122-4 | 7 | 65.9 | 7 | 51.7 | 0.2 | 2.0 | 53.9 | 4 | 26.0 | 0.0 | 1.6 | 27.6 | 86.2 |
| R1 | 20261122-5 | 7 | 44.7 | 4 | 37.6 | 0.1 | 3.2 | 40.9 | 6 | 20.7 | 0.0 | 3.4 | 24.1 | 68.5 |
| R1 | 20261124-2 | 6 | 46.6 | 5 | 34.4 | 0.7 | 2.9 | 38.0 | 4 | 15.8 | 0.0 | 3.7 | 19.5 | 70.5 |
| R1 | 20261124-3 | 5 | 18.5 | 8 | 16.2 | 4.4 | 10.4 | 31.0 | 10 | 5.9 | 0.0 | 12.4 | 18.3 | 69.2 |
| R1 | 20261124-4 | 5 | 23.8 | 8 | 20.3 | 0.5 | 6.9 | 27.7 | 7 | 12.4 | 0.0 | 6.5 | 18.9 | 43.1 |
| R1 | 20261124-5 | 5 | 61.3 | 6 | 41.2 | 0.1 | 2.5 | 43.8 | 3 | 31.3 | 0.0 | 1.5 | 32.8 | 38.5 |
| R1 | 20261124-6 | 6 | 67.7 | 6 | 47.2 | 0.1 | 1.2 | 48.5 | 5 | 31.9 | 0.0 | 1.5 | 33.4 | 53.0 |
| R1 | 20261124-7 | 5 | 31.8 | 5 | 24.5 | 1.0 | 3.6 | 29.1 | 4 | 13.4 | 0.0 | 2.7 | 16.1 | 65.5 |
| R1 | 20261124-8 | 5 | 55.7 | 9 | 39.6 | 0.7 | 2.7 | 42.9 | 4 | 28.1 | 0.0 | 2.5 | 30.7 | 38.9 |
| R1 | 20261124-9 | 5 | 52.9 | 10 | 36.0 | 0.1 | 2.2 | 38.2 | 4 | 25.7 | 0.0 | 1.7 | 27.4 | 43.2 |

---

## 8. D1 vs R1

Observations from the partial scores; the confusion part is unknown until the leaderboard scores arrive.

- **A (overlap from the detector): the two tracks are nearly equal**, 37.4 % (D1) and 37.9 % (R1) DER at least, with
  nearly the same miss (32.8 / 33.7 %).
- **B (overlap from the VAD): R1 is lower**, 24.8 % against 29.4 %. The difference is all in missed speech
  (21.4 / 26.4 %). The confusion bound is about equal (3.4 / 3.0 %).
- **Both tracks get the same overlap regions in B** (the VAD tables agree), so the difference comes after the regions
  are known, in the separated streams or in B3. R1 keeps two labels on 53.5 % of the overlap, D1 on 35.1 %; in 16 of
  the 18 sessions R1 keeps a larger share than D1.
- **Dev shows the same direction** for the VAD condition: tune 30.0 % (R1) against 32.3 % (D1), with R1's miss
  12.0 % against 13.8 %.
- **The pooled R1 numbers cover slightly less audio**, because R1 of 20261120-3 is 8.9 minutes and D1 is 25.3 minutes.
  For a paired comparison, that session should be compared on the same span or left out.

---

## 9. Open points before submission

1. **Submission format.** The expected file ID inside the RTTM (`20261120-1`, as written now, or `20261120-1_D1`), one
   file per track or per recording, and how many submissions count per track. The file IDs can be rewritten without
   rerunning anything.
2. **Rules.** Whether the overlap timing implied by the VAD table may be used. If not, A is the valid submission.
3. **Team coordination.** One submission per track from the team, made with the settings of section 4 and the
   commands of section 10.
4. **Scoring settings.** Zero collar and overlap scored, as on dev; confirm the leaderboard uses the same.

---

## 10. Files, code changes and how to reproduce

### Results

| File | Content |
|---|---|
| `outputs/evaluation/A_frozen/A_frozen_D1.rttm`, `A_frozen_R1.rttm` | system A, all sessions of a track in one file |
| `outputs/evaluation/B_vad/B_vad_D1.rttm`, `B_vad_R1.rttm` | system B |
| `outputs/evaluation/<system>/rttm/<track>/<session>.rttm` | one file per recording |
| `outputs/evaluation/<system>/summary.md`, `summary.csv` | partial scores per recording and pooled |
| `outputs/evaluation/<system>/logs/` | `main.py` output per recording |
| `outputs/evaluation/pipeline_detector/`, `pipeline_vad/` | `main.py` outputs (B1, B2, B3) per recording |
| `results/eval_dev_check.md`, `.csv` | development check, pooled and per recording |
| `results/eval_dev_check_partial.csv` | partial scores vs the real scorer on dev |
| `results/eval_dev_decision.json` | outcome of the rule |

### Code

| File | Change |
|---|---|
| `main.py` | `--eval-root`: reads the eval layout (flat audio folder + VAD table); `--overlap-source detector\|vad`: overlap regions from the detector (default) or from two or more VAD rows; new functions `load_vad_rows()` and `vad_overlap_regions()`; `overlap_source` added to the B1 reuse settings. Defaults unchanged: without the new options the output is the same as before. |
| `src/vad_scores.py` (new) | partial scores against VAD rows: exact miss and false alarm via `der()`, confusion lower bound, dev check against the reference |
| `scripts/run_evaluation.py` (new) | eval runner: parallel, resumable, RTTM files, summary with partial scores |
| `scripts/eval_dev_check.py` (new) | dev check: partial scores vs real scorer, the four conditions, the decision rule |

### Commands (from the folder with `main.py`)

```
python scripts/eval_dev_check.py --part partial
python scripts/run_evaluation.py --system A_frozen --jobs 4 --threads 4
python scripts/eval_dev_check.py --part conditions --jobs 4 --threads 4
python scripts/eval_dev_check.py --part decide
python scripts/run_evaluation.py --system B_vad --from-decision results/eval_dev_decision.json --jobs 4 --threads 4
```

Development runs read the dataset root as `main.py` does (`--data-root`, else the environment variable
`EAR1_DATASET_ROOT`, else `src/config.py`). Eval runs read the evaluation-set folder given with `--eval-root` or the
environment variable `EAR1_EVAL_ROOT`. The UBM is `ubm_512.pkl` next to `main.py` unless `--ubm` is given. Finished
recordings are skipped when a command is started again, so an interrupted run resumes.

The `outputs/` folder is not in the repository; the RTTM files are shared separately.
