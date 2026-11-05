# M04 decision note: The Guess Who('s talking)

Approach decision, Fri 6 Nov 2026 (task T4.2). Input: prototype B (T4.0b, speaker embeddings + clustering
on oracle-VAD segments) and the scoring pipeline (T2.3). Code: `04_Code/`, results:
`04_Code/results/der_results.csv`, plan: [ESD-ON_pipeline_plan.md](ESD-ON_pipeline_plan.md).

## 1. Decision asked

1. Which system do we take as the reference for the rest of the project?
2. Where do we spend the method-development time (T4.3–T4.6, 9 Nov – 1 Dec)?

## 2. What exists now

- **Scoring (T2.3).** Own DER implementation (NIST method, zero collar, overlap scored), per session and
  pooled per track (D1 = fixed, R1 = moving). Sanity checks: the reference scores 0 %, and shifted and
  random references agree with `pyannote.metrics`. Every run is logged with its git commit and config.
- **Dev split.** Tune: 20260908-1, 20260908-2, 20260923-2, 20260924-5. Hold-out (never tuned on):
  20260923-1, 20260923-5, 20260924-2. Tune has much more overlap than hold-out (overlap-caused miss
  22.8 % vs 4.3 %).
- **Pipeline (prototype B and beyond).** Oracle VAD → mild Wiener filter → speaker embeddings on 1.5 s
  windows → clustering with an estimated speaker count → overlap detection + second speaker → RTTM. Every
  stage can be switched on and off, so each row below adds one component.

## 3. Results (pooled DER %, dev set)

| Row | System | Tune D1 | Tune R1 | Hold-out D1 | Hold-out R1 |
| --- | --- | --- | --- | --- | --- |
| 0 | Oracle VAD, everything one speaker | 51.5 | 51.5 | 50.0 | 49.9 |
| 1 | MFCC statistics + AHC | 54.2 | 57.3 | 42.2 | 43.3 |
| 2 | + GMM/Viterbi resegmentation | 53.1 | 51.4 | 25.1 | 39.6 |
| 3 | + mild Wiener filter | 44.3 | 47.3 | 17.4 | 41.8 |
| 4b | + own overlap detector, SepFormer separation | 45.2 | 47.1 | 22.3 | 43.8 |
| 5 | Row 3 with ECAPA embeddings, no resegmentation | 37.1 | 36.7 | 17.0 | 20.7 |
| 6 | + spectral clustering, speaker count from the eigengap | 35.4 | 35.5 | **6.5** | **9.0** |
| 7 | + pyannote overlap detection, second-best GMM as 2nd speaker | **31.3** | **31.0** | 6.7 | 9.3 |

Row 7 split into error types:

| Row 7 | Miss | False alarm | Confusion |
| --- | --- | --- | --- |
| Tune D1 / R1 | 13.4 / 12.3 | 2.2 / 2.7 | 15.7 / 15.9 |
| Hold-out D1 / R1 | 3.3 / 4.0 | 0.6 / 0.5 | 2.7 / 4.8 |

## 4. Findings

**What helps**

- **Pretrained speaker embeddings** (ECAPA-TDNN) instead of MFCC statistics: −7 to −11 points on tune and
  −21 points on hold-out R1 (hold-out D1 unchanged). They close most of the gap between the fixed and the
  moving array.
- **Spectral clustering** (NME-SC) estimates the speaker count without a threshold: hold-out drops to
  6.5 / 9.0 %.
- **pyannote segmentation-3.0 for overlap**: frame F1 0.65–0.72 on tune (our own detector 0.32–0.51). It
  roughly halves the tune miss.
- The **mild Wiener filter** helps the MFCC system (row 3; a strong filter hurts). It was not yet
  re-measured without it on the ECAPA system.

**What does not help**

- **SepFormer separation** of overlap regions: no gain over the second-best GMM, at ~10–25 min CPU per
  recording.
- **GMM resegmentation on ECAPA**: slightly worse.
- **Longer windows** (2 s, 3 s) and the **WeSpeaker ResNet34** embedding model: no better than ECAPA with
  1.5 s windows (tune D1 32.1–32.5 % vs 31.3 %), same speaker counts.

**The remaining error on tune is the speaker count.** Three of the four tune sessions get 2 speakers
(true: 4, 4 and 8). In those sessions two speakers hold 85–86 % of the speech and the others 1–9 % each,
so the minor speakers do not form their own cluster. Forcing the true count makes it worse (k-means
splits a dominant speaker). Overlap is the second error source: up to 6 simultaneous speakers, and 45 %
of the scored speaker time is in overlap.

**Fixed vs moving (research question, first answer).** With row 7 the moving array is as good as the
fixed array on tune (31.0 vs 31.3 %) and slightly worse on hold-out (9.3 vs 6.7 %). The large R1 penalty
of the MFCC systems (row 3: 41.8 vs 17.4 %) disappears with pretrained embeddings.

## 5. Proposal

1. **Reference system: row 7.** Frozen config:
   `wiener=true embed=ecapa cluster=spectral overlap=second ov_detector=pyannote ov_threshold=0.4`.
   Every later change is measured against it, on tune and hold-out, D1 and R1.
2. **Main development (T4.4): speaker count and overlap together.** Cluster *local speakers* instead of
   fixed windows: pyannote segmentation gives up to 3 local speakers per 10 s chunk; each gets one
   embedding from its solo frames; these are clustered and mapped back per frame, which also gives overlap
   (2–3 speakers per frame). This is how the pyannote 3.x pipeline works and targets both the minor speakers
   and the miss. A plan is written; estimated 3–5 days.
3. **Front-end (T4.3): measure first.** Run row 7 without the Wiener filter; keep a front-end only if it
   lowers DER in the ablation.
4. **Drop SepFormer** from the main line (no gain, very slow). Keep it as an ablation row.
5. **Optional external reference:** pyannote's complete `speaker-diarization-3.1` pipeline with the oracle
   VAD, reported as "external baseline", not as our system.

## 6. Deviations from the plan, open items

| Plan | Status | Proposed action |
| --- | --- | --- |
| Official baseline reproduced (row 0, T2.4, M03) | Not done; our row 0 is "one speaker" | Owner C: run it, or note why it cannot be run |
| Official scoring scripts | Own DER, cross-checked with `pyannote.metrics` | Score row 7 once with the official script if it exists |
| k = 8 speakers | Data has 2–8 speakers per session; k is estimated | Keep estimation |
| Spatial cues (GCC-PHAT / TDOA, plan row 5) | Not done: we use the single-channel D1 / R1 files | Confirm whether multichannel array audio is available; otherwise drop |
| DER split single vs overlap regions (S6) | Not done | Add to the harness before T4.7 |
| Declare external resources by 13 Nov (M05) | To do | Declare the models below |

**Pretrained models used so far** (all public; to declare and cite):

- `speechbrain/spkrec-ecapa-voxceleb` (Desplanques et al., Interspeech 2020);
- `pyannote/segmentation-3.0` (Plaquet & Bredin, Interspeech 2023; Bredin, Interspeech 2023);
- `speechbrain/sepformer-whamr16k` (Subakan et al., ICASSP 2021);
- `pyannote/wespeaker-voxceleb-resnet34-LM` (Wang et al., ICASSP 2023), tested only.

## 7. Questions for the team meeting

1. Agree on row 7 as reference and on local-speaker clustering as the main T4.4 work?
2. Who runs the official baseline and scorer (still open from M03)?
3. Is multichannel array audio available, or do spatial cues drop out?
4. Is an external pyannote 3.1 baseline row wanted in the report?
