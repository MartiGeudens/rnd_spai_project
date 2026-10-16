# ESD-ON pipeline plan: The Guess Who('s talking)

Draft, 16 October 2026. The final choice of components is made at milestone **M04 (Fri 6 Nov)**, after the prototypes and the baseline error analysis. The task IDs (T…) and milestones (M…) refer to `02_Planning/Planning The Guess Who('s talking).xlsx`. The background for each choice is in [the literature deep dive](EAR-1_ESD-ON_literature-deep-dive.md).

## 1. Goal

Label who speaks when in the EAR-1 meetings (8 speakers, overlap included) for both the fixed and the moving array. Measure how much the moving array helps or hurts, using DER with zero collar and overlap scored.

## 2. Constraints from the EAR-1 rules

| Allowed | Not allowed |
| --- | --- |
| Multichannel audio of both arrays | Close-talk (headset) audio |
| Oracle VAD regions (speech yes/no, no identities) | Trajectories, device poses, inertial data, video |
| Dev-set labels, for training and tuning | Eval-set labels, organizer-only annotations |
| Public datasets and pretrained models, if cited and declared before 13/11 (our safety date) | Any new external resource after the eval set is released (8/12) |

Two consequences for the design:

- **No personal timbre from close mics.** Speaker profiles must come from the meeting audio itself.
- **No enrollment.** The eval speakers are not in the dev set, so every profile is built from scratch for each meeting.

## 3. Pipeline overview

```mermaid
flowchart LR
    A[Multichannel audio<br/>+ oracle VAD] --> B[S1 Noise reduction<br/>SDW-MWF / MVDR]
    A --> C[S2 Speaker counting<br/>0 / 1 / 2 / 3 per frame]
    A --> E[GCC-PHAT TDOAs<br/>fixed array]
    B --> D[S3 Speaker profiles<br/>embeddings + clustering, k = 8]
    C --> D
    E --> D
    C --> F[S4 Assignment<br/>nearest profile, top-2 in overlap]
    D --> F
    F --> G[S5 Smoothing<br/>+ VAD enforcement]
    G --> H[RTTM output<br/>DER fixed vs moving]
```

| Stage | What it does | Owner (role) | Planning tasks |
| --- | --- | --- | --- |
| S0 | Data, scoring, baseline | C (implementation), A (evaluation) | T2.1–T2.4 |
| S1 | Noise reduction based on the oracle VAD | B (researcher) | T4.0a, T4.3 |
| S2 | Speaker counting per frame | C | T4.4 |
| S3 | Speaker profiles from the meeting itself | A, with B for the spatial cues | T4.0b, T4.6 |
| S4 | Assignment of frames to speakers | C | T4.4 |
| S5 | Post-processing | A | T4.6 |
| S6 | Evaluation and ablations, fixed vs moving | A, with D for error analysis | T4.1, T4.7 |

## 4. Stage details

### S0. Data, scoring and baseline (by M03, Tue 3 Nov)

- Download the dev set. Document the array geometry, channel count, sample rate, label format and number of speakers per session.
- Run the official scoring scripts and get DER per session, split into missed speech, false alarm and confusion.
- Reproduce the shipped baseline on both arrays. This is the number every stage below must beat.

### S1. Noise reduction using the oracle VAD

**Idea**: estimate the noise from the frames the oracle VAD marks as silence, then filter with a cost function that penalises speech distortion. That cost function is the speech-distortion-weighted multichannel Wiener filter (SDW-MWF). MVDR is its zero-distortion limit.

Per frequency bin f:

```math
\mathbf{R}_{vv} = \frac{1}{|\mathcal{N}|}\sum_{t \in \mathcal{N}} \mathbf{y}(t,f)\,\mathbf{y}^H(t,f), \qquad
\mathbf{R}_{xx} = \mathbf{R}_{yy} - \mathbf{R}_{vv}
```

```math
\mathbf{w}_{\text{SDW-MWF}} = \left(\mathbf{R}_{xx} + \mu\,\mathbf{R}_{vv}\right)^{-1}\mathbf{R}_{xx}\,\mathbf{e}_1,
\qquad
\mathbf{w}_{\text{MVDR}} = \frac{\mathbf{R}_{vv}^{-1}\mathbf{R}_{xx}}{\mathrm{tr}\left(\mathbf{R}_{vv}^{-1}\mathbf{R}_{xx}\right)}\,\mathbf{e}_1
```

- 𝒩 = the silent frames from the oracle VAD; R_yy comes from the speech frames; e₁ selects the reference mic.
- μ trades noise reduction against speech distortion: small μ gives little distortion, μ = 1 is the standard MWF.
- **Fixed array**: estimate R_vv per session.
- **Moving array**: the self-noise is not stationary, so update R_vv recursively: R_vv ← λ·R_vv + (1 − λ)·y·yᴴ on silent frames.
- Cheap first test: a high-pass filter around 250 Hz (trajectoRIR ego-noise sits mostly below 250 Hz).
- **Variable trade-off** (Ngo et al. 2008, KU Leuven): replace μ by 1/p, with p the speech-presence probability, so W = (R_xx + (1/p)·R_vv)⁻¹·R_xx·e₁. With the hard oracle VAD p is only 0 or 1, and zeroing silence does not change DER. So estimate a soft p per time-frequency bin *inside* the speech regions.
- **Multiple talkers**: R_xx contains all 8 speakers, so it is not rank 1. Use the general formula above, which keeps every talker at the reference mic, and not the single-target "beamformer + postfilter" split.

**Rule**: keep the raw channels as well. Recent work found that a beamformer in front of a WavLM diarizer raised the DER in overlap (23.9 to 25.0 %). So:

1. First use the enhanced signal only for extracting embeddings (S3).
2. Then test it on single-speaker regions only.
3. Keep it only where DER drops.

**Test**: DER with and without S1, per array.

### S2. Speaker counting per frame

- 0 speakers where the oracle VAD says silence; this is given.
- 1, 2 or 3 speakers in speech frames, from either:
  - the powerset output of DiariZen (at most 2 speakers at once), or
  - a separate overlap detector (pyannote segmentation).
- Measure on the dev set how often 3 or more people talk at once. Only add a third class if that time is not negligible.
- **Why this stage matters**: in the literature an oracle speaker count cut DiariZen's DER from 12.2 to 4.9 %. Counting is the biggest single lever.

**Test**: frame-level counting accuracy against the dev labels, and DER when S2 is replaced by oracle counts (see the ablation ladder).

### S3. Speaker profiles ("personal timbre") from the meeting itself

1. Select the single-speaker regions: oracle VAD says speech and S2 says 1 speaker.
2. Extract a speaker embedding every about 1.5 s, with 50 % overlap. Candidate models: ReDimNet, WeSpeaker ResNet, ECAPA-TDNN. If the meetings are in Mandarin, prefer models trained on CN-Celeb or VoxBlink2.
3. Cluster into **k = 8** speakers if the dev metadata confirms 8 per session; otherwise estimate k. Candidate methods: VBx, AHC or spectral clustering.
4. Each cluster mean is that speaker's profile.
5. **Fixed array only**: add GCC-PHAT TDOAs per mic pair as a second cue, following Peso Parada et al. 2017 (a GMM on TDOAs with a noise component). Seated speakers keep their TDOAs on the fixed array.
6. **Moving array**: use TDOAs only inside short windows, to keep consecutive segments together. Never use them for clustering over the whole meeting, because they drift as the array moves.

**Test**: speaker confusion with oracle counts; cluster purity against the dev labels.

### S4. Assignment of frames to speakers

- **Single-speaker frames**: the profile with the highest cosine similarity.
- **Overlap frames**: the best two profiles, using either:
  - local labels from DiariZen matched to the profiles, or
  - a TS-VAD-style second pass that takes the 8 profiles and predicts each speaker's activity per frame.
- **Optional, overlap only**: separate the overlap with a pretrained model and match each stream to a profile. Heavy; only try it if overlap errors dominate after M04.

Cross-correlating a segment's waveform with a voice template does **not** identify a speaker, because different words do not correlate. Use cosine similarity between embeddings for identity, and cross-correlation (GCC-PHAT) between mics for direction.

**Test**: DER split into single and overlap regions.

### S5. Post-processing

- Smooth the labels with an HMM or a median filter. Peso Parada et al. used a 2.5 s mean speaker turn.
- Enforce the oracle VAD: no speaker in silence, and at least one speaker in every speech frame.
- Write the RTTM output in the official format.

### S6. Evaluation: the research question

- Report DER per array, split into missed speech, false alarm and confusion, and into single versus overlap regions.
- Compare fixed and moving with the same system. This answers "does movement help?" for our system.

## 5. Ablation ladder (fill in during T4.7)

Each row adds one stage, so every stage's contribution is visible. The oracle rows show the remaining headroom.

| # | System | Fixed DER (%) | Moving DER (%) |
| --- | --- | --- | --- |
| 0 | Official baseline | | |
| 1 | Embeddings + clustering (k = 8) on raw audio, single-speaker frames only (S3 + S5) | | |
| 2 | + speaker counting and overlap assignment (S2 + S4) | | |
| 3 | + noise reduction, used for embeddings only (S1) | | |
| 4 | + noise reduction on single-speaker regions too | | |
| 5 | + GCC-PHAT cues (fixed array) or short-window TDOA linking (moving array) | | |
| 6 | Row 5 with oracle speaker counts (headroom of S2) | | |
| 7 | Row 5 with oracle speaker labels for the profiles (headroom of S3) | | |

## 6. Timeline

| When | What | Milestone |
| --- | --- | --- |
| By Tue 3 Nov | S0 done: data documented, scoring works, baseline reproduced | M03 |
| 30 Oct – 5 Nov | Prototypes: S3 on the fixed array (A); SRP / GCC-PHAT on both arrays (B); baseline error analysis (D) | — |
| Fri 6 Nov | Choose components per stage; freeze the ablation ladder | M04 |
| By Fri 13 Nov | Declare all external datasets and pretrained models | M05 |
| 9 – 27 Nov | Build S1 (B), S2 + S4 (C), S3 tuning + S5 (A), augmentation with trajectoRIR (D) | — |
| 23 Nov – 4 Dec | Ablation ladder, fixed vs moving analysis | — |
| Fri 4 Dec | Final system frozen on the dev set | M06 |
| 8 – 15 Dec | Eval run and leaderboard submission | M09 |

## 7. Risks and fallbacks

| Risk | Early sign | Fallback |
| --- | --- | --- |
| Noise reduction hurts DER | Row 3 or 4 is worse than row 2 | Use S1 for embeddings only, or drop it |
| Few silent frames for noise estimation | Little non-speech time in the VAD | Use minimum-statistics noise tracking, or the speech-pause gaps of all sessions |
| Session speaker counts are not all 8 | Dev metadata | Estimate k with eigengap or VBx instead of fixing it |
| TDOA cues fail on the moving array | Row 5 is worse on moving | Use spatial cues on the fixed array only |
| 3+ speakers frequent | Dev statistics from S2 | Add a third class or a TS-VAD pass |
| Compute or time runs out | Behind on M06 | Submit the best row of the ladder so far |

## 8. Open questions

- [ ] Do all sessions have exactly 8 speakers?
- [ ] Does the oracle VAD mark overlap regions, or only speech versus silence?
- [ ] What is the array geometry and channel count, and may we use the mic layout?
- [ ] May the moving-array system also use the fixed array's audio? Ask the organizers.
- [ ] What language are the meetings in? This affects the choice of embedding model.
