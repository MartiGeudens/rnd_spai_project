# EAR-1 ESD-ON: literature deep dive

> Exported from the Claude Doc [EAR-1 ESD-ON: literature deep dive](https://claude.ai/code/artifact/c203361a-6c75-449f-96e3-41ac9af73944) on 16 Oct 2026. The online doc is the live version; this file is a snapshot.

Oct 16, 2026 · @Marti Geudens

## Key findings

Our best route is DiariZen with oracle VAD and 8 fixed clusters, plus multi-channel cues. Getting the speaker count right matters more than adding spatial features.

- **DiariZen is the backbone to beat.** It is open (MIT code), strong on real meetings, and built by EAR-1 organizers, together with its multi-channel version. That the official baseline is from this family is our inference, not confirmed.
- **Speaker counting beats spatial features.** In DiariZen, spatial cues cut macro DER from 12.2 to 11.6 %; an oracle speaker count cut it to 4.9 %. Oracle VAD gives the zero-count frames for free.
- **Fix the cluster count at 8** if every session has 8 speakers. Tracking systems over-create speakers at 7 or more (62.7 % correct count at 7 speakers).
- **On the moving array, trust spatial cues for seconds and voices for the whole meeting.** Yang et al. show this directly, and Kalkhorani et al.'s local stitching plus speaker memory follows the same split. Cord-Landwehr et al. confirm it: when speakers changed position mid-meeting, spatial-only clustering collapsed, while spatial segments plus voice clustering barely moved. On the fixed array, SRP-PHAT direction histograms are a training-free clustering cue.
- **Multi-channel helps most where single-channel struggles.** VBx macro DER 18.6 to 16.7 % on table-top meetings, but 33.8 to 27.5 % on far-field CHiME-6. The moving array may be such a hard case.
- **Beamform only where one person talks, if at all.** A beamformer in front of a WavLM diarizer raised overlap DER from 23.9 to 25.0 %; conditioning on spatial features did best (15.3 % macro DER). If we beamform, use the noise-reduction-only MVDR.
- **trajectoRIR, from our own lab, lets us simulate a moving array** and gives an ego-noise proxy (mostly below 250 Hz). It is too small to train on.
- **Expect heavy overlap and a sim-to-real gap.** MISP 2025, run by the same organizers, had about 50 % overlap. Simulated LibriCSS results (3.38 %) did not carry over to AMI (18.43 %).
- **Our lecturer has done this before.** His 2017 online i-vector diarizer gave under 4 % segment error for 6 clean speakers, with 1.5 s segments and enrolled voices. EAR-1 has no enrollment, so a first clustering pass must stand in for it.

## Problem framing

With oracle VAD, ESD-ON becomes mostly a speaker-assignment problem. Every scored second is known to be speech, so the error left is who is talking and how many people are talking at once.

```latex
\mathrm{DER} = \frac{T_{\text{miss}} + T_{\text{FA}} + T_{\text{conf}}}{T_{\text{ref speech}}}
```

| DER part | Where it still comes from with oracle VAD | Main lever |
| --- | --- | --- |
| Speaker confusion | Wrong label, or labels switching between segments of a long meeting | Better speaker embeddings, clustering (VBx), local spatial cues, a TS-VAD style second pass |
| Missed speech | Overlap where we output fewer speakers than are talking | Overlap-aware local model (powerset EEND), separation |
| False alarm | Extra speakers output where only one talks | Overlap detection threshold, powerset output |
| Boundary errors | Speaker changes inside one VAD region, scored with zero collar | Frame resolution, re-segmentation |

The VAD regions give speech start and end times, including overlap, but not how many speakers are active per frame. So overlap counting still costs DER.

Things that make EAR-1 different from AMI-style benchmarks:

- **Eight speakers per meeting** (course project PDF, Fig. 1). Many off-the-shelf local models output at most 2 to 4 concurrent speakers per window, so the global clustering stage must handle 8.
- **Overlap is probably high.** EAR-1's organizers ran MISP 2025, whose meeting data had 46.5 to 57.3 % overlap ratio ([MISP 2025](https://arxiv.org/html/2505.13971v1)). That is an assumption until we measure the dev set.
- **Spatial cues drift on the moving array.** A seated speaker's TDOA and DOA change as the array walks, so spatial clustering over the whole meeting breaks. Spatial cues stay usable over windows of a few seconds.
- **Voice cues do not drift.** Speaker embeddings depend on the voice, not the array pose. Distance and reverberation still change, and the moving array may get closer to each speaker.
- **Self-noise and changing transfer functions.** Footsteps and handling noise hit the moving array; beamformer weights must be re-estimated often.
- **Inputs are audio and task metadata only.** Trajectories, poses and inertial data are banned, so motion must be handled blind. Public datasets and pretrained models are allowed if cited and declared.

## Park et al. 2022: speaker diarization review

The review's main lesson for us: modular pipelines give control over each stage, end-to-end models handle overlap, and the hybrid of the two (local end-to-end model plus global clustering) is where the field went. DiariZen, the strongest open system in the folder, is that hybrid.

**What it covers** ([arXiv 2101.09624](https://arxiv.org/abs/2101.09624), Computer Speech & Language 72, 2022):

1. **Modular pipeline**: front-end, speech activity detection (SAD), segmentation, speaker embeddings, clustering, post-processing. Each block is trained on its own objective.
2. **Front-end**: enhancement, WPE dereverberation and separation. Mask-based MVDR beamforming cut LibriCSS DER from 18.3 to 13.9 %.
3. **Embeddings**: i-vector, then x-vector (TDNN plus statistics pooling, handles variable segment length), then d-vector.
4. **Clustering**: AHC (stops at a threshold or at a target speaker count), spectral clustering (affinity matrix, Laplacian, eigengap for the speaker count), k-means, and VB-HMM / VBx, where an HMM constrains speaker transitions.
5. **Post-processing**: re-segmentation, and DOVER / DOVER-Lap to fuse outputs of several systems or channels, overlap included.
6. **Joint models**: TS-VAD (re-estimates each target speaker's activity from an initial diarization plus speaker profiles), region proposal networks, EEND, EEND-EDA (attractors for a variable speaker count), EEND with vector clustering (EEND-VC).
7. **Metrics**: DER; JER, which weights every speaker equally and never exceeds 100 %; word-level DER for ASR-linked systems.

**What it means for EAR-1**

- Oracle VAD replaces the SAD block. What is left for us: segmentation at speaker changes, embeddings, clustering into 8 speakers, and overlap handling.
- Two classic levers transfer directly: VBx clustering, and a TS-VAD-style second pass that refines speaker activity once rough speaker profiles exist.
- DOVER-Lap is the zero-training way to combine channels, arrays or systems. It is also the baseline that multi-channel DiariZen is compared against (see Beyond the folder).
- Beamforming has been a diarization front-end since BeamformIt (Anguera et al. 2007, ref. 28 in the review). The course's suggestion to use beamforming has a long precedent.
- Limits: written in 2021. It predates WavLM-based diarization, powerset training and the foundation-model systems that now lead the benchmarks.

## Deegen et al. 2026: spatial features in DiariZen

Adding spatial cues to a WavLM diarizer helped only a little: macro DER 12.2 to 11.6 %. Knowing the per-frame speaker count would have cut it to 4.9 %. For us that second number matters more than the first. One co-author, Jiangyu Han, is an EAR-1 organizer.

**System** ([arXiv 2601.02231](https://arxiv.org/abs/2601.02231), ICASSP 2026):

- **DiariZen** = EEND-VC. A local model runs on short overlapping windows; speaker embeddings from non-overlapped parts are then clustered over the recording (AHC or VBx), with a cannot-link between speakers of the same window.
- Local model: WavLM (learnable weighted sum of all layers), linear plus LayerNorm, Conformer, **powerset** classification head. Powerset = one class per combination (silence, each speaker, each pair), trained with cross-entropy. Maximum 2 concurrent speakers per frame.
- **Spatial branch**: sin/cos of inter-channel phase differences (IPD) for every mic pair, plus the reference magnitude. A self-attention encoder with TAC (transform-average-concatenate) across channels, averaged at the end, so it works for any number of mics and any geometry.
- Fusion: FiLM layers before the Conformer and before every Conformer block.
- Setup: 4 mics chosen for maximum spacing; trained on AMI + AISHELL-4 + AliMeeting + NOTSOFAR-1 (328 h, 2 to 8 speakers); CHiME-6 left out on purpose (rooms would leak into the result).

**Results** (oracle clustering, macro DER over 4 datasets, zero collar):

| System | Macro DER (%) | In overlap (%) | Single speaker (%) |
| --- | --- | --- | --- |
| DiariZen, single channel | 12.2 | 20.1 | 8.7 |
| Spatial-only diarization | 14.3 | 23.6 | 10.6 |
| DiariZen + spatial encoder (trained from scratch) | 12.5 | 20.7 | 8.8 |
| DiariZen + pretrained spatial diarizer (frozen) | 11.7 | 19.9 | 8.2 |
| + joint fine-tuning | 11.6 | 19.5 | 8.1 |
| DiariZen + oracle speaker count (topline) | 4.9 | 11.1 | 1.6 |

With VBx clustering instead of oracle stitching, the same ordering holds: 14.8 to 14.1 %. A double-size Conformer without spatial input got 12.9 %, so the gain is not just extra parameters. Multi-channel WavLM from [Han et al.](https://arxiv.org/html/2510.14551v1) got 12.0 % on the same benchmark.

**Takeaways for EAR-1**

- **Speaker counting is the big lever.** Oracle VAD already tells us where the count is zero. If the EAR-1 VAD also marks overlap regions, it carries part of that count information. Feeding it in as conditioning, as the topline does through FiLM, is a cheap idea worth testing.
- **Spatial cues must be pretrained on a diarization objective** to help. A randomly initialised spatial encoder added nothing.
- **Gains were not in overlap**, contrary to expectation. The authors credit the WavLM layer weighting.
- **The 2-speaker powerset cap** loses the 3+ speaker regions (3.5 % of their eval time). With 8 speakers that share may be larger in EAR-1.
- **Moving array caveat**: IPDs from a moving array drift, but here they only modulate a local window of a few seconds, so the design may survive motion. Untested.

## Kalkhorani et al. 2026: segment-online speaker tracking

Separating speakers per window and linking windows with a speaker-embedding memory reaches 3.38 % DER on simulated LibriCSS (7 mics), but 18.43 % on real AMI meetings. The linking logic is reusable for us; the separation model is heavy and trained on simulation.

**Pipeline** ([arXiv 2610.05693](https://arxiv.org/abs/2610.05693), Ohio State and Meta, preprint):

1. **Separation per window**: TF-CrossNet complex spectral mapping, at most K = 4 speakers per window, trained with a scale-invariant source-aggregated SDR loss plus a magnitude loss.
2. **VAD on each separated stream**: pyannote worked best, Silero close, WebRTC much worse.
3. **Stitching consecutive windows**: compare the separated waveforms in the overlap between windows (distance = negative SI-SDR, reject above −5 dB) and pick the cheapest pairing.
4. **Working memory for gaps**: a stream that cannot be stitched gets a ReDimNet speaker embedding. Cosine similarity against stored speaker profiles; above the threshold θ it joins that speaker (moving-average update), below it a new speaker is created.

**Numbers that matter**

- Best window 4 s with 25 % overlap. 2 s windows gave 6.75 % DER, 8 s windows 5.35 %.
- Multi-channel mainly cuts speaker confusion: 1.63 % (1 mic) to 0.48 % (7 mics).
- Speaker counting over-estimates as meetings grow: with 7 true speakers, 62.7 % of sections were counted right and 28.4 % as 8. The cause is fragmented tracks.
- ReDimNet beat ReDimNet2, WeSpeaker, NeMo and SpeechBrain as the speaker model.
- Training data: simulated LibriSpeech mixtures (gpuRIR, up to 4 speakers, 100,000 rooms), fine-tuned on AMI for the AMI test.

**Takeaways for EAR-1**

- **The working-memory idea is online clustering.** With oracle VAD we can skip their VAD and keep stitching plus memory.
- **Over-creation of speakers is the failure mode at 8 speakers.** If every EAR-1 session has exactly 8 speakers, fixing the cluster count at 8 removes it. Check this in the dev metadata.
- **Stitching is local**, so it should survive a moving array: within one window overlap the acoustics barely change.
- **Separation is the costly part.** Training TF-CrossNet is out of reach for our budget; we would use separation only as a pretrained black box, if at all.
- **Sim-to-real gap**: 3.38 % on simulated LibriCSS versus 18.43 % on AMI. Expect real EAR-1 meetings to look like AMI, not LibriCSS.

## Yang et al. 2026: identity-assisted DOA association

Spatial cues give short-term continuity, voice identity gives long-term consistency, and a tracker that uses both keeps speakers apart better than either alone (HOTA 83.1 vs 78.5 without embeddings). That split is the right mental model for our moving-array track.

**Method** ([arXiv 2609.33373](https://arxiv.org/abs/2609.33373), Westlake and Tianjin University, preprint):

- **Inputs per frame (10 fps)**: up to 2 unordered DOA estimates from a pretrained localizer (IPDnet), plus a speaker embedding from the causal encoder of LS-EEND, an online diarization model.
- **Representation**: each DOA becomes an activity-coupled IPD vector, the theoretical phase pattern of that direction scaled by its activity. Back-conversion picks the candidate DOA with the highest similarity.
- **Tracker**: DOA features and the embedding are projected and averaged; a track index and a time index are added. Blocks alternate causal time self-attention (each track over time) and source self-attention (tracks against each other).
- **Training**: MSE on the IPD representation with utterance-level PIT, so track order is free but consistent over the clip.
- **Data**: simulated rooms (3×3×2.5 to 10×8×6 m, RT60 0.2 to 1.3 s, SNR −5 to 25 dB), 4-mic array with the LOCATA robot-head geometry, at most 2 speakers, static or moving on sinusoidal paths. Tested on real LOCATA recordings.

**Results** (higher HOTA is better; MAE in degrees):

| Data | Best other method | Proposed |
| --- | --- | --- |
| Synthetic | C-Conformer: HOTA 78.3 %, MAE 3.3° | HOTA 83.1 %, MAE 2.1° |
| LOCATA (real) | RNN: HOTA 69.9 %, MAE 3.1° | HOTA 76.4 %, MAE 2.3° |

Ablations: without the time self-attention HOTA fell to 70.5 %; without speaker embeddings to 78.5 %. Embeddings helped most when speakers took turns, paused, or sat close together.

**Takeaways for EAR-1**

- **Relative motion is relative motion.** Here the talkers move; in EAR-1 the array moves. Either way DOA tracks drift, so the paper's problem is ours.
- **We cannot train this tracker on EAR-1**: it needs true DOAs, and poses and trajectories are banned. Training would need simulated moving-array data.
- **What we can borrow without the network**: trust DOA continuity only inside short windows, and let speaker embeddings carry identity across gaps.
- **Scale gap**: 2 speakers and azimuth only, against our 8 speakers.
- **LS-EEND** shows up again as a source of frame-level speaker embeddings; it also appears as the best online baseline in Kalkhorani et al. (20.76 % DER on AMI).

## Grinstein et al. 2024: steered response power (SRP) tutorial

SRP-PHAT is the fastest way for us to get spatial information out of the raw multichannel audio without training anything. It is also open source (X-SRP) and was co-written by our own lecturer, Toon van Waterschoot.

**Core idea** ([EURASIP JASMP 2024:59](https://doi.org/10.1186/s13636-024-00377-z)): steer the array towards every candidate direction or position and measure how much the phase-whitened cross-correlations agree there. The frequency-domain form:

```latex
\mathrm{SRP}(\mathbf{u}) = \sum_{l=1}^{M} \sum_{m=l+1}^{M} \sum_{f \in \mathcal{F}} \mathrm{Re}\left[ \frac{X_l(f) X_m^*(f)}{\lvert X_l(f) X_m^*(f) \rvert} \, e^{\, j \omega_f \tau_{lm}(\mathbf{u})} \right]
```

Here τlm(u) is the TDOA between mics l and m for candidate u. The fraction is GCC-PHAT: magnitude removed, phase kept, which makes it robust to moderate reverberation.

**What the review covers** (over 200 papers):

- **Grid**: polar or spherical grids relative to the array centre for DOA, so no room dimensions are needed. Coarse grids with iterative refinement cut cost; low-frequency maps are smoother.
- **Spatial aliasing**: limit the frequencies to the spatial Nyquist rate of the mic spacing.
- **Robustness**: gate SRP with a VAD so noise is not localized, Wiener filtering, and neural replacements for GCC-PHAT.
- **Multiple sources**: modified map computation, or source cancellation (find the strongest source, notch it out, search again). The authors of one method note that with three sources the correlation becomes too noisy and tracking is needed instead.
- **Moving sources**: SRP per frame plus a state-space model, typically a particle filter with Langevin dynamics or a Kalman filter; or neural trackers (Neural-SRP).
- **X-SRP**: a modular Python implementation (grid, signal features, map, grid search) at [github.com/egrinstein/xsrp](https://github.com/egrinstein/xsrp).

**Takeaways for EAR-1**

- **Fixed array**: a seated speaker keeps a stable direction, so a DOA histogram per meeting gives up to 8 peaks. That is a training-free cue for clustering and for steering a beamformer per speaker.
- **Moving array**: directions change with the array's position and heading, so DOAs are only comparable within a short window. A particle filter could follow them, but without poses we must estimate the motion blind.
- **Overlap**: SRP finds the dominant talker reliably; a second talker needs source cancellation, and a third is unreliable. Speaker embeddings must fill that gap.
- **Oracle VAD helps directly**: compute SRP only on speech frames.
- Before using it we need the array geometry (relative mic positions) from the dev-set documentation; device poses are banned, but mic layout on the device should be allowed metadata. To confirm.

## Habets et al. 2010: MVDR beamformer in room acoustics

An MVDR beamformer that only reduces noise gives the most noise reduction and needs no acoustic transfer functions. Asking it to also dereverberate costs noise reduction, more so at low direct-to-reverberant ratio. For a diarization front-end we should ask for noise reduction only.

**Key result** ([IEEE TASLP 18(1), 2010](https://doi.org/10.1109/TASL.2009.2024731)): when the target is the reverberant speech at a reference mic, the MVDR filter can be written with power spectral density (PSD) matrices only:

```latex
\mathbf{h}(\omega) = \frac{\boldsymbol{\Phi}_{vv}^{-1}(\omega)\, \boldsymbol{\Phi}_{xx}(\omega)}{\mathrm{tr}\left[\boldsymbol{\Phi}_{vv}^{-1}(\omega)\, \boldsymbol{\Phi}_{xx}(\omega)\right]}\, \mathbf{u}
```

Φvv is the noise PSD matrix, Φxx the speech PSD matrix and u selects the reference mic. No direction, steering vector or array model is needed: only an estimate of when the target speaks and when it does not.

**Findings**

- Noise reduction is largest when the beamformer is used for noise reduction only, and is then guaranteed to be at least zero dB.
- Full dereverberation sacrifices noise reduction in proportion to the direct-to-reverberant ratio between source and reference mic. In their example, about 4 dB at 4 m distance (4 mics, T60 0.3 s).
- More microphones reduce that sacrifice.
- Coherent noise (a point source) is suppressed much better than non-coherent or diffuse noise.

**Takeaways for EAR-1**

- **Use the noise-reduction-only form.** We need cleaner speech for embeddings and the local model, not a dry signal.
- **The PSD matrices come from activity estimates.** Oracle VAD gives speech versus non-speech; a first-pass diarization gives per-speaker activity. This is the idea behind mask-based MVDR and guided source separation (GSS) in CHiME systems: diarize, beamform per speaker, then diarize again.
- **Moving array**: transfer functions change as the array walks, so Φxx and Φvv must be estimated over short windows, with recursive averaging. Short windows mean noisier estimates; this is the trade-off to measure.
- **Ego-noise**: footsteps and handling noise close to the array are closer to coherent than diffuse, which MVDR handles comparatively well. To verify on the dev set.

## Damiano et al. 2026: trajectoRIR database

trajectoRIR is a real moving-microphone dataset from our own lab (KU Leuven ESAT, Lorenzoni co-author). It is too small to train a diarizer, but it is the right tool to simulate a moving array and to study self-noise.

**What is in it** ([JASMP 2026:19](https://doi.org/10.1186/s13636-026-00449-2); data at [zenodo 15564430](https://doi.org/10.5281/zenodo.15564430)):

| Item | Detail |
| --- | --- |
| Room | Alamire Interactive Lab, Heverlee: 6.4 × 6.9 × 4.7 m, about 208 m³, T20 = 0.5 s |
| Trajectory | L-shaped rail, about 4.4 m: two straight parts of 1.41 m and a 90° curve of 1 m radius |
| Arrays | MC1: dummy head, 2 reference mics, 16-ch circular array (20 cm radius), 4-ch crown array (10.5 cm). MC2: the same without the dummy head. MC3: 12-ch linear array (5 cm spacing) and 3 first-order Ambisonics mics |
| Sources | 2 fixed loudspeakers on opposite sides of the rail |
| Static RIRs | 8,648 in total: 46 positions about 10 cm apart (MC1, MC2), 92 positions about 5 cm apart (MC3) |
| Moving recordings | 108 runs at 0.2, 0.4 and 0.8 m/s; piano, drums, female speech, white noise and two perfect sweeps |
| Ego-noise | Cart and rail noise alone at all three speeds (MC3). Energy mostly below 250 Hz; 0.4 m/s had the lowest noise floor |
| Format | 48 kHz, 24 bit, 3.4 h, 7.47 GB, Python scripts for audio and geometry |

In the paper's own test, time-variant RIRs estimated from both static RIRs and a moving recording matched reality best. A Kalman-filter estimate reached a correlation of 0.74 on speech, against 0.52 for linear interpolation of static RIRs.

**Takeaways for EAR-1**

- **Moving-array simulation**: convolve dry meeting speech with RIRs interpolated along the trajectory. That gives training or test data in which only the array moves, which is the EAR-1 condition.
- **Diversity is the limit**: one room, two source positions, one voice in the moving speech runs. Use it for analysis and augmentation, not as the main training set. gpuRIR or pyroomacoustics can add simulated rooms.
- **Ego-noise differs**: a robotic cart on a rail is not a person walking with an array. Use it as a first proxy, and measure the real self-noise on EAR-1 dev-set pauses.
- **A high-pass filter around 250 Hz** is a cheap first test, since speech energy above it is barely touched. Verify that it does not hurt the embeddings.
- **Walking speeds**: 0.2 to 0.8 m/s is the walking range, so these runs show how fast spatial cues drift at realistic speeds.
- Must be declared as an external resource. Licence of the data not checked (the Zenodo page was not reachable).

## van Waterschoot & Peeters 2017: online diarization feasibility study

Our lecturer built and tested an online diarizer in 2017. i-vectors, speaker enrollment and cosine scoring gave under 4 % segment error for 6 simulated speakers. Its design rules still transfer; its features (MFCC i-vectors) are outdated.

**Context**: two deliverables of a KU Leuven ESAT feasibility study for the company HRT. D1 is the literature study (April 2017, with Vincent Peeters); D3 is the final report (December 2017) with a Matlab implementation in the appendix. The use case was a video call where everyone in the room has their own laptop or phone.

**D1, literature study**

- Diarization as clustering, bottom-up (merge many small clusters) or top-down (split one).
- GMM-HMM speaker models with a universal background model (UBM); MFCC and PLP features.
- Spatial features from the lab's own work: speaker distance (Hu et al., WASPAA 2015) and TDOA (Peso Parada et al., EUSIPCO 2017).
- Session variability handled by joint factor analysis, then i-vectors with WCCN, LDA or PLDA.
- Online diarization was immature then. The study selected Zhu & Pelecanos 2016, the only online i-vector system, which assumes oracle speech activity.

**D3, the implemented system**

1. **Offline UBM**: MFCC-GMM trained on TIMIT (512 components, 20 MFCCs) plus a total-variability matrix T for 75-dimensional i-vectors, M = m + Tw.
2. **Speaker enrollment**: about 60 s per speaker, one i-vector per 1 s segment (0.5 s overlap), and a within-class covariance (WCCN) transform.
3. **Online diarization per segment**: i-vector, WCCN, PCA over all i-vectors so far, an adapted transform, then cosine similarity to each enrolled speaker; the best score wins.

```latex
\mathbf{T}^{(j)} = \alpha^{(j)} \mathbf{V}_Q \mathbf{V}_Q^{T} + \left(1 - \alpha^{(j)}\right) \mathbf{I}, \qquad \alpha^{(j)} = \frac{j}{j + R}, \quad R = 16
```

The transform trusts the PCA subspace more as segments accumulate. Zhu & Pelecanos reported 4.8 % DER without and 3.2 % with this adaptation on CALLHOME, with oracle speech activity ([IBM Research](https://research.ibm.com/publications/online-speaker-diarization-using-adapted-i-vector-transforms)).

**Results** (120 s of concatenated LibriSpeech, no overlap; error = share of wrongly labelled segments, turn segments excluded):

| Parameter varied | Finding |
| --- | --- |
| Number of speakers, 2 to 6 | About 1 % at 3 speakers up to 6 % at 6 speakers (2 speakers: 3 %, an outlier) |
| Enrollment per speaker, 10 to 60 s | 30 s is enough; 20 s doubles the error |
| Segment length, 0.5 to 2 s | Best at 1.5 s: under 4 % for 6 speakers |
| PCA dimension Q | At least 4 for 6 speakers; rule of thumb Q = number of speakers − 1 |

For several devices the report proposes diarizing per device, then fusing labels centrally by a confidence-weighted majority vote, with each device's signal power as an extra cue.

**Takeaways for EAR-1**

- **Same premise as ours**: oracle speech activity and a known set of speakers.
- **Not comparable numbers**: clean simulated speech, no overlap, and a segment count instead of time-based DER.
- **Error grows with the speaker count** (1 % to 6 % from 3 to 6 speakers). Expect 8 real, overlapping speakers to be much harder.
- **No enrollment in EAR-1**: eval speakers are unseen. The substitute is pseudo-enrollment from a first clustering pass, which is what TS-VAD speaker profiles do.
- **Design priors for our classic pipeline**: about 1.5 s segments for embeddings; a subspace of speakers − 1 dimensions (7 for us), as in LDA; modern embeddings instead of i-vectors.
- **Confidence-weighted fusion** is the idea behind DOVER-Lap. The signal-power cue becomes interesting on the moving array, which gets louder near the speaker it approaches.
- **Supervisor angle**: the lecturer's own line of work uses spatial features (distance, TDOA) for diarization. A spatial component in our system fits his interests.

## Peso Parada et al. 2017: robust TDOA modelling for diarization

With TDOAs alone and a constrained mixture model per mic pair, speaker error fell 36.1 % relative to the DiarTK toolkit on real RT05 meetings. With the true speaker count the reduction reached 51.9 %. Our lecturer co-wrote it, and it is a fixed-array spatial baseline we can build ourselves.

**Method** (EUSIPCO 2017, pp. 96–100; Nuance, KU Leuven, Imperial; PDF in the project folder):

1. **TDOA streams**: GCC-PHAT per mic pair, 500 ms frames with 87.5 % overlap (62.5 ms hop). N mics give N(N − 1)/2 streams.
2. **Model per stream**: a GMM with one component per speaker plus one wide noise component that absorbs spurious TDOAs from noise, overlap and reverberation.
3. **Constraints**: speaker means start at the peaks of a kernel density estimate and keep a minimum separation; all speakers share one standard deviation; the noise component is wider. Fitted with constrained EM (ECM and MM algorithms).
4. **Align streams**: match speaker indices across mic pairs by permutation search, with a genetic algorithm above 7 speakers.
5. **Decode**: per-frame maximum a posteriori label, from the best mic pair or averaged over all pairs, then HMM smoothing with a 2.5 s mean speaker turn and Viterbi decoding.

**Results** (NIST RT05 distant mics, up to 10 speakers; the DiarTK baseline got oracle VAD, the proposed method did not):

| Variant | Mean relative reduction in speaker error |
| --- | --- |
| Best mic pair, with HMM | 31.5 % |
| All pairs combined, with HMM | 36.1 % |
| All pairs combined, true speaker count | 51.9 % |

It failed on one meeting with 10 speakers, a remote participant on a loudspeaker and only 22 % speech. On two 8-speaker AMI meetings the reductions were 85.6 % and 31.3 %, so the speaker count alone did not decide the outcome.

**Takeaways for EAR-1**

- **Fixed array: close match.** Seated speakers, a likely known count of 8, and oracle VAD, which this method did not even have.
- **Moving array: the core assumption breaks.** A speaker's TDOA is no longer one Gaussian over the meeting. Use it only in short windows, since the array's motion cannot be observed.
- **Speaker count again gives the biggest gain** (36.1 to 51.9 %), as in the other papers.
- **Overlap is not handled**: one TDOA per frame and pair means one speaker per frame. Embeddings or a local neural model must add the second speaker.
- **Easy to rebuild**: GCC-PHAT plus a GMM with tied variances approximates it; the 2.5 s-turn HMM smoothing can serve as post-processing for any of our systems.
- The authors propose adding spectral features. That is our classic option: embeddings plus VBx plus spatial cues.

## Extra research: where spatial cues help or hurt

Newer studies agree that spatial cues help most when they segment locally or condition the model, while voice embeddings carry identity. A plain beamformer in front of a WavLM diarizer made overlap worse.

| Study | Setup | Result | Lesson for us |
| --- | --- | --- | --- |
| [Deegen, Meise, Haeb-Umbach 2026](https://arxiv.org/html/2607.12647v1) | DiariZen-type model, 4 mics; AMI, AliMeeting, AISHELL-4, NOTSOFAR-1, plus unseen DiPCo | Macro DER: baseline 16.3 %, BeamformIt in front 16.5 % (overlap 23.9 to 25.0 %), multi-channel WavLM 16.1 %, spatial-feature conditioning 15.3 % | Do not put a beamformer in front for overlap regions; condition on spatial features instead |
| [Cord-Landwehr et al. 2025](https://arxiv.org/html/2506.16228v2) (Paderborn) | TDOA segmentation, per-segment beamforming, d-vectors clustered with HDBSCAN; 4 mics; no multi-channel training | 8-speaker LibriCSS: 7.17 % DER vs pyannote 14.1 % and spatial-only 15.8 %. Speakers moved mid-meeting: cpWER 5.3 to 5.6 %, spatial-only up to 74.2 % | Spatial for local segments, voice for identity. Survives position changes; continuous motion untested |
| [Wang, Niu, Yang, Qian, Gao, Pan, Du 2024](https://ar5iv.arxiv.org/html/2409.16803) (USTC, iFlytek) | Overlap detector; separation for overlap, MVDR for single-speaker parts; clustering; then cACGMM and GSS passes, each refining neural diarization | 1st in CHiME-8 NOTSOFAR-1; eval DER 14.71 % (stage 1) to 13.53 % (stage 2) | The organizers' own winning recipe: spatial processing improves the start point of a neural second pass. Beamform only single-speaker speech |
| [Gburrek et al. 2023](https://arxiv.org/pdf/2311.15597) (Paderborn) | Ad-hoc phones, unknown mic positions, blind synchronisation; TDOA vectors, local clustering (1 s look-back), then global linkage | cpWER 2.93 to 3.30 % (guided) on replayed LibriWASN meetings | TDOA clustering works without known array geometry |
| [Nakamura & Mizumoto 2017](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2017/papers/1570345746.pdf) (Honda Research) | Uncalibrated array; affinity propagation on TDOA vectors counts sources; MUSIC on each cluster gives activity | Source count right up to 60 % overlap on synthetic data; real 4-speaker table: 3.77 ± 0.62 speakers | Spatial speaker counting is possible without calibration, but slips on real conversation |
| [Peso Parada 2016, PhD](https://theses.eurasip.org/document/spatial-features-of-reverberant-speech-estimation-and-application-to-recognition-and-diarization/) (Imperial; co-supervised by T. van Waterschoot) | Room-acoustic parameters as a single-channel cue; robust TDOA modelling for multi-channel diarization | No numbers in the abstract | Lecturer's line of work: spatial and room-acoustic cues for diarization |

**What changes for our plan**

- **Front-end experiment**: test beamforming on single-speaker regions only, and keep the raw channels for overlap. A blind beamformer over everything is likely to hurt.
- **Spatial cues as conditioning or as segmentation**, not as global clustering features. Deegen et al. and Cord-Landwehr et al. reach the same conclusion from two directions.
- **The moving array is the open case.** Cord-Landwehr et al. need each speaker static only within a segment, and list continuous motion as future work. A short segment on a slowly walking array may be close enough; this is worth measuring.
- **Wang et al. is probably the closest picture of what the organizers consider strong**: multi-stage, spatially initialised, neural refinement. Too heavy to copy, but stage 1 (overlap detection, MVDR on single-speaker parts, clustering) is within reach.

## Beyond the folder: related work

The EAR-1 organizers' own recent work points to one family of systems: WavLM-based DiariZen, its multi-channel extension, and TS-VAD-style refinement. Our guess is that the official baseline comes from that family. That is an inference from the author lists, not a confirmed fact.

| Work | What it is | Why it matters for us |
| --- | --- | --- |
| [DiariZen toolkit](https://github.com/BUTSpeechFIT/DiariZen) (BUT) | Open WavLM + Conformer EEND-VC pipeline; Base and Large models. DER without collar, Large-s80-v2: AliMeeting far 10.8 %, AISHELL-4 10.1 %, NOTSOFAR-1 16.7 %, AMI-SDM 13.9 % | Strongest open starting point. Code MIT, weights CC BY-NC 4.0 (fine for academic use). Multi-channel WavLM support updated January 2026 |
| [Multi-channel DiariZen](https://arxiv.org/html/2510.14551v1) (Han, Wang, …, Du, Burget) | First 4 WavLM layers run per channel with channel attention or TAC, then averaged; identity initialisation; any number of mics | With VBx: macro DER 18.6 % (1 channel), 17.4 % (DOVER-Lap), 16.7 % (attention-weighted embeddings). Gains biggest on CHiME-6 (33.8 to 27.5 %). Three authors are EAR-1 organizers |
| [MISP 2025 challenge](https://arxiv.org/html/2505.13971v1) (organized by Chen, Du et al.) | Real meetings, 4 to 8 people, 8-mic array, overlap 46.5 to 57.3 % | Probably the closest public data to EAR-1. Audio-visual baseline 15.52 % DER; winners audio-only: multi-channel SSND 8.09 %, DiariZen 8.33 %. Video did not help the top teams |
| [NSD-MS2S](https://arxiv.org/abs/2309.09180v2) (Yang, He, …, Wang, Du, Lee) | TS-VAD-style neural diarization with memory-aware multi-speaker embeddings | 15.9 % macro DER on CHiME-7. Shows the organizers' lab favours a speaker-profile second pass |
| [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) | pyannote.audio 4.0 pipeline, CC BY 4.0; accepts num\_speakers or min and max | Easiest off-the-shelf baseline. AMI-SDM 19.9 % (3.1: 22.7 %), AliMeeting ch. 1 20.3 % (3.1: 24.5 %), no collar |
| [CHiME-7 IACAS-Thinkit system](https://www.isca-archive.org/chime_2023/ye23_chime.html) | TS-VAD diarization, then guided source separation (GSS) per speaker, then ASR | Typical modern recipe: diarize, separate with diarization-guided beamforming, refine |
| [CHiME-8 MMCSG](https://www.isca-archive.org/chime_2024/zmolikova24_chime.html) | Two-party conversations recorded with Aria smart glasses worn by one participant | One of few public conversation datasets where the array moves with its wearer. Two speakers only, and it ships IMU data we would not be allowed to use |

Speaker-embedding extractors to compare in the clustering stage: ReDimNet (best in Kalkhorani et al.), WeSpeaker ResNet, ECAPA-TDNN. VBx from BUT is the standard clustering back-end for DiariZen.

## Cross-paper comparison

Four of the ten documents in the folder describe complete diarization systems (DiariZen, the tracking system, the 2017 Matlab diarizer, the 2017 TDOA diarizer); the rest supply components (beamforming, localization, tracking) or data.

| Paper | Role for us | Real or simulated data | Mics | Max speakers | Code | Copes with a moving array? | What we take |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Park et al. 2022 | Map of the field | Many benchmarks | Any | Any | No | Not covered | Vocabulary, VBx, TS-VAD, DOVER-Lap |
| Deegen et al. 2026 | Diarization system | Real meetings, 328 h | 4 | 2 per frame, 2 to 8 per meeting | DiariZen repo | Untested; spatial cues used only per window | DiariZen as backbone; speaker-count conditioning |
| Kalkhorani et al. 2026 | Tracking system | Simulated, then AMI | 1 or 7 | 4 per window, any per meeting | Not released | Stitching is local, so plausibly | Stitching plus speaker memory; window 4 s, 25 % overlap |
| Yang et al. 2026 | DOA tracker | Simulated, then LOCATA | 4 | 2 | Not released | Yes, for moving talkers | Spatial cues short-term, voice long-term |
| Grinstein et al. 2024 | Localization toolbox | Simulated examples | Any | Several, 3+ unreliable | X-SRP | With a tracker | Training-free DOA maps on speech frames |
| Habets et al. 2010 | Beamforming theory | Simulated rooms | 2 to 4+ | 1 target | No | Needs short-window statistics | Noise-reduction-only MVDR from PSD matrices |
| Damiano et al. 2026 | Moving-array data | Real, one room | 4 to 16 | 2 loudspeakers | Python scripts | It is the moving case | Simulation of motion, ego-noise proxy |
| van Waterschoot & Peeters 2017 | Online diarizer (i-vectors) | Simulated, clean LibriSpeech | 1 (fusion proposed) | 6 tested | Matlab in D3 appendix | Not covered | 1.5 s segments, subspace of speakers − 1, confidence-weighted fusion |
| Peso Parada et al. 2017 | Spatial-only diarizer (TDOA GMM) | Real RT05 meetings | 2 to 10 pairs | 10 | No | No: assumes one TDOA per speaker per meeting | Fixed-array spatial baseline, 2.5 s-turn HMM smoothing |

## Candidate system designs

Start from DiariZen with oracle VAD and a fixed count of 8 speakers, then add channels. Run the classic embeddings-plus-clustering pipeline beside it as our transparent, DSP-heavy reference. Heavier options wait until milestone M04 (6 November) and the baseline error analysis.

![Candidate designs: effort against expected DER gain](candidate-designs-2x2.png)

| Option | Effort for our team | Expected DER gain | Quadrant |
| --- | --- | --- | --- |
| DiariZen, 1 channel + oracle VAD (start here) | Low | High | Quick win |
| Multi-channel DiariZen, DOVER-Lap | Low to medium | High | Quick win |
| Embeddings + VBx + SRP cues | Medium | Medium | Centre |
| pyannote community-1, 8 speakers | Low | Low to medium | Cheap sanity check |
| Fine-tune with simulated motion | High | High | Big bet |
| TS-VAD second pass | High | High | Big bet |
| MVDR or GSS front-end | Medium to high | Low to medium | Costly, unclear payoff |
| Separation-based tracking | High | Low to medium | Costly, unclear payoff |

Further right means more training and engineering; higher means a larger DER drop we expect on EAR-1. The positions are our judgement from the papers, to be revised with dev-set numbers.

**Proposed route**

1. **First week after download**: pyannote and single-channel DiariZen with oracle VAD and 8 clusters (experiments 1 and 2). This gives the floor and the backbone.
2. **Before M04**: add channels (DOVER-Lap, then multi-channel WavLM), and build the classic pipeline with SRP cues. These are prototypes A and B in the planning (tasks T4.0a and T4.0b).
3. **After M04, one big bet**: fine-tuning with simulated motion if the moving track lags the fixed one; a TS-VAD-style second pass if speaker confusion dominates.
4. **Front-end (MVDR or GSS)** as a side experiment on single-speaker regions only, kept only if DER drops.
5. **Separation-based tracking**: out of scope for a 290-hour team budget.

## Open questions and first experiments

Eight facts about the data and rules decide which design wins; all can be checked in the first week after download.

**Check in the dev set**

- [ ] Does every session have exactly 8 speakers? If yes, fix the cluster count at 8.
- [ ] Does the oracle VAD mark overlap regions, or only the union of speech? Overlap marks would hand us part of the speaker count.
- [ ] Overlap ratio, and the share of time with 3 or more speakers (the 2-speaker powerset cap loses it).
- [ ] Array geometry, channel count and sample rate of the fixed and the moving array; is the mic layout allowed metadata?
- [ ] Which baseline is shipped, and its dev DER on both tracks.
- [ ] Language of the meetings. AISHELL is a partner, so Mandarin is likely; that favours embedding models trained on CN-Celeb or VoxBlink2.
- [ ] Self-noise of the moving array: its spectrum in non-speech regions, compared with the trajectoRIR cart noise.
- [ ] May the moving-track system also use the fixed array's audio, or each track only its own? Ask the organizers; it decides whether cross-array fusion is allowed.

**First experiments** (report DER on fixed and moving, split into confusion, miss and false alarm):

1. pyannote community-1, one channel, num\_speakers = 8: a floor that takes an hour.
2. DiariZen Large, one channel, with oracle VAD applied to its output and 8 clusters.
3. Same with all channels: DOVER-Lap first, then multi-channel WavLM.
4. Classic pipeline: embeddings on oracle-VAD segments, then AHC or VBx with 8 clusters. Our transparent reference.
5. Spatial cues: SRP-PHAT DOA histograms per meeting on the fixed array; the same per short window on the moving array.
6. Front-end: 250 Hz high-pass, then noise-reduction-only MVDR with noise statistics from non-speech regions. Keep it only if DER drops.
7. Error analysis by region type (single, overlap) and by array: this is the answer to the research question.

## References

**Papers in the project folder**

1. T. J. Park, N. Kanda, D. Dimitriadis, K. J. Han, S. Watanabe, S. Narayanan, "A review of speaker diarization: recent advances with deep learning," Computer Speech & Language 72, 2022. [arXiv 2101.09624](https://arxiv.org/abs/2101.09624)
2. M. Deegen, T. Gburrek, T. Cord-Landwehr, T. von Neumann, J. Han, L. Burget, R. Haeb-Umbach, "On the role of spatial features in foundation-model-based speaker diarization," ICASSP 2026. [arXiv 2601.02231](https://arxiv.org/abs/2601.02231)
3. V. A. Kalkhorani, D. Wong, J. Donley, A. Pandey, B. Xu, D. Wang, "Speaker tracking: segment-online multi-talker organization with a varying number of speakers," preprint, 2026. [arXiv 2610.05693](https://arxiv.org/abs/2610.05693)
4. B. Yang, D. Liang, X. Li, "Identity-assisted association of unordered DOA estimates for neural speech source tracking," preprint, 2026. [arXiv 2609.33373](https://arxiv.org/abs/2609.33373)
5. E. Grinstein, E. Tengan, B. Çakmak, T. Dietzen, L. Nunes, T. van Waterschoot, M. Brookes, P. A. Naylor, "Steered response power for sound source localization: a tutorial review," EURASIP JASMP 2024:59. [doi](https://doi.org/10.1186/s13636-024-00377-z)
6. E. A. P. Habets, J. Benesty, I. Cohen, S. Gannot, J. Dmochowski, "New insights into the MVDR beamformer in room acoustics," IEEE TASLP 18(1), 2010. [doi](https://doi.org/10.1109/TASL.2009.2024731)
7. S. Damiano, K. MacWilliam, V. Lorenzoni, T. Dietzen, T. van Waterschoot, "The trajectoRIR database: room acoustic recordings along a trajectory of moving microphones," JASMP 2026:19. [doi](https://doi.org/10.1186/s13636-026-00449-2)
8. T. van Waterschoot, V. Peeters, "Feasibility study: automatic speaker recognition. Deliverable 1: literature study," KU Leuven ESAT-STADIUS, April 2017 (project folder, not published).
9. T. van Waterschoot, "Feasibility study: automatic speaker recognition. Deliverable 3: final report," KU Leuven ESAT-STADIUS, December 2017, with Matlab implementation (project folder, not published).
10. P. Peso Parada, D. Sharma, T. van Waterschoot, P. A. Naylor, "Robust statistical processing of TDOA estimates for distant speaker diarization," EUSIPCO 2017, pp. 96–100 (project folder).

**Pages opened for this review**

- [EAR-1 challenge site](https://earchallenge.github.io/ear1/)
- [ICASSP 2027 SP Grand Challenges](https://2027.ieeeicassp.org/sp-grand-challenges/)
- [DiariZen repository](https://github.com/BUTSpeechFIT/DiariZen)
- [Spatially aware self-supervised models for multi-channel neural speaker diarization](https://arxiv.org/html/2510.14551v1)
- [MISP 2025 challenge paper](https://arxiv.org/html/2505.13971v1)
- [NSD-MS2S paper](https://arxiv.org/abs/2309.09180v2)
- [pyannote speaker-diarization-community-1 model card](https://huggingface.co/pyannote/speaker-diarization-community-1) and [release post](https://pyannote.ai/blog/community-1)
- [IACAS-Thinkit system for CHiME-7](https://www.isca-archive.org/chime_2023/ye23_chime.html)
- [CHiME-8 MMCSG challenge](https://www.isca-archive.org/chime_2024/zmolikova24_chime.html)
- [Investigating the integration of spatial information in foundation-model-based speaker diarization](https://arxiv.org/html/2607.12647v1) (Deegen, Meise, Haeb-Umbach 2026)
- [Spatio-spectral diarization of meetings](https://arxiv.org/html/2506.16228v2) (Cord-Landwehr et al. 2025)
- [Incorporating spatial cues in modular speaker diarization](https://ar5iv.arxiv.org/html/2409.16803) (Wang et al. 2024, CHiME-8 NOTSOFAR-1 winner)
- [Spatial diarization with ad-hoc acoustic sensor networks](https://arxiv.org/pdf/2311.15597) (Gburrek et al. 2023)
- [Blind spatial sound source clustering with an uncalibrated array](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2017/papers/1570345746.pdf) (Nakamura & Mizumoto, EUSIPCO 2017)
- [Peso Parada PhD thesis page](https://theses.eurasip.org/document/spatial-features-of-reverberant-speech-estimation-and-application-to-recognition-and-diarization/) (Imperial College, 2016)
- [Online speaker diarization using adapted i-vector transforms](https://research.ibm.com/publications/online-speaker-diarization-using-adapted-i-vector-transforms) (Zhu & Pelecanos, ICASSP 2016)
- [X-SRP code](https://github.com/egrinstein/xsrp) (linked from the SRP paper, not opened)
- Not reachable on the day of writing (Zenodo rate limit): the trajectoRIR data record
