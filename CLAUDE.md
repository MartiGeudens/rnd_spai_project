# CLAUDE.md

KU Leuven SPAI R&D project of team **"The Guess Who('s talking)"**: entry for the ICASSP 2027
**EAR-1** challenge, task **ESD-ON** (speaker diarization with oracle VAD). Final presentation:
Fri 11 Dec 2026.

Goal: a modular diarization pipeline in Python, evaluated by ourselves with **DER (zero collar,
overlap scored)**, separately for the **fixed track (D1)** and the **moving track (R1)**.

## Working rules

- Propose a plan and wait for an OK before large changes.
- Small, focused commits. **Never `git push`**: the team pushes themselves.
- Never commit audio or large outputs (`04_Code/data/` and `04_Code/outputs/` are gitignored).
  Small result tables go in `04_Code/results/` (tracked).
- New dependencies go in `04_Code/requirements.txt`.
- Keep this file up to date when commands or structure change.
- **`05_ear1-baselines-main/` is read-only: never edit, add, delete, format or run code that
  writes into it.** It is a verbatim copy of the organisers' repository (see "Official baselines").

## Data (read-only: never copy, move or write into it)

Root: `<home>/OneDrive - KU Leuven/Gus Hoebrechts's files - Full Dataset` (see "Configuration").

- `Development set/<session>/` (7 sessions, ~3 h), `Training set/<session>/` (55 sessions;
  `20260916-5` from `split_tr56_dev7.lst` is missing, known).
- Per session: `D1.WAV` (fixed mic, fixed track), `R1.wav` (mic carried by a walking person,
  moving track), `H1/H2/H3` (table mics, not used), `A/P###.WAV` (close-talk, **not allowed as input**),
  `<device>.TextGrid` (labels, one tier per speaker, Mandarin transcripts; UTF-8 or UTF-16).
- All WAVs: 48 kHz, 16-bit mono. File names repeat across sessions: always key by session ID.
- D1 and R1 of one session differ in length (up to ~15 s in dev). Their TextGrids hold the same
  labels, each cut at its own WAV length (2 dev sessions differ by ~0.2 % DER). **Always use the
  track's own TextGrid / reference RTTM.**
- OneDrive: a file that is not downloaded gives an I/O error. Then ask the user to set it to
  "Always keep on this device"; don't work around it.
- Disk is limited: never write converted copies of the full dataset. Only the dev set may be
  cached, at 16 kHz at most, in `04_Code/data/`.

## Challenge rules

- Allowed input: array audio (D1 or R1) + oracle VAD = **union of all TextGrid tiers** (speech
  incl. overlap, no speaker identity, no overlap information). Speaker identities from the
  TextGrids are for scoring only. On dev, overlap must be detected from the audio. The
  evaluation oracle VAD (a .tsv of anonymous speech turns) overlaps where people talk at once; the team
  uses those overlapping rows as overlap regions (submitted system B_vad, `--overlap-source vad`).
- Not allowed: close-talk audio (`A/`), video, trajectories, eval labels.
- Public pretrained models are allowed (must be cited).

## Dataset facts

- 2–8 speakers per session (4 most common); max 6 simultaneously.
- Share of the DER denominator by concurrent speakers: 1 → 55 %, 2 → 29 %, 3 → 11 %, 4+ → 5 %.
  DER floor with at most 2 speakers per frame ≈ 6.3 % (≈ 1.4 % with max 3).
- Overlap regions are short (median ~0.6 s).
- R1 is ~9 dB quieter than D1 (similar SNR), has tonal interference at 4/6/8 kHz and ~3× more
  low-frequency bursts (footsteps). Details: `04_Code/outputs/dataset_analysis/initial_analysis.md`.

## Dev-set split (`04_Code/src/config.py`)

- Tune: `20260908-1`, `20260908-2`, `20260923-2`, `20260924-5`
- Hold-out: `20260923-1`, `20260923-5`, `20260924-2`: report separately, **never tune on it**.

## Pipeline strategy

- **B1** oracle VAD segmentation + overlap detection → mild Wiener filter (noise from VAD
  silence) → SepFormer on overlap regions only (2 outputs).
- **B2** MFCC + Δ + ΔΔ, CMVN (all segments at the same sample rate as the separated audio) →
  GMM likelihood / cosine similarity → agglomerative hierarchical clustering (threshold tuned).
- **B3** Hungarian assignment of separated overlap signals to clusters → Viterbi/HMM smoothing
  (switch penalty) → RTTM with anonymous labels.
- **B4** tuning + D1 vs R1 comparison.
- Order of work: evaluation harness → simple end-to-end baseline (VAD → MFCC → clustering →
  RTTM) → add Wiener / SepFormer / Viterbi one at a time, with DER after each (ablation table).
  Start with short runs (one session or the first 5 minutes).

Plan document: `03_Literature/Claude/ESD-ON_pipeline_plan.md` (local only, gitignored).

Goal: the agreed implementation, not the lowest DER. Do not add methods outside this pipeline
(e.g. pretrained speaker embeddings or other clustering) without the team's OK.

## Repository layout

```
04_Code/
  main.py                     current pipeline (offline batch): overlap detection, Wiener, SepFormer,
                              full-recording MFCC -> BIC/GMM/AHC -> assignment and tracking -> timeline;
                              writes outputs/pipeline/<session>/<track>/{b1,b2,b3}/
  Fileoder.txt                order in which main.py uses the module files below
  speechfeatureextraction.py  chunked full-recording MFCC/CMVN and separated-stream feature extraction
  bic_segmentation.py         BIC segmentation of solo speech on the recording MFCC frame grid
  wiener_filter.py            VAD-controlled adaptive Wiener filter
  sepformer_separation.py     SepFormer separation of overlap regions (SpeechBrain)
  gmm_speaker_scoring.py      MAP-adapted GMM per piece (from the UBM), LLR and CLR scores
  ahc_clustering.py           AHC of the pieces into speakers (average linkage, per-recording stop threshold)
  speaker_candidates.py       candidate list for B3 (solo pieces, separated streams, gaps) with speaker scores
  overlap_assignment.py       B3: Hungarian assignment of simultaneous streams to different speakers
  speaker_tracking.py         B3: Viterbi smoothing with a switch penalty
  timeline_builder.py         B3: final timeline (speaker_timeline.txt)
  src/config.py               dataset root, output paths, tune/hold-out split
  src/analysis_utils.py       TextGrid/RTTM/UEM I/O, interval tools, DER (NIST method)
  src/evaluation.py           scoring of system RTTMs per session/track, results CSV
  evaluate.py                 CLI for src/evaluation.py
  run_pipeline.py             run the first baseline pipeline (diarization/) on sessions/tracks, score, log
  diarization/                the first baseline pipeline (main.py still uses overlap.py and features.py):
                              audio.py (16 kHz cache, Wiener cache, oracle VAD),
                              features.py (MFCC, CMVN, windows), clustering.py (AHC),
                              resegment.py (GMM + Viterbi), overlap.py (overlap detector),
                              assign.py (2nd speaker: second-best GMM or SepFormer + Hungarian),
                              pipeline.py (Config + diarize()),
                              separate_windows.py (B1: whole recording in 2 s windows through SepFormer)
  scripts/train_overlap_trainset.py  trains the overlap detector on the training set (default model of main.py)
  scripts/train_overlap.py    trains the first overlap detectors on the tune split (main.py --overlap-model tune)
  scripts/run_candidate_tests.py  runs main.py for B2 variants V0-V6 (and --through-b3), scores them into
                              results/b2_der_results.csv, overlap_detector_der.csv or b3_der_results.csv
  scripts/candidates_to_rttm.py, candidate_test_report.py  helpers of run_candidate_tests.py
  scripts/clustering_diagnostics.py  purity, coverage, speaker count, solo confusion (results/clustering_diagnostics.*)
  scripts/stopping_rule_study.py     stop rules replayed on saved merge histories (results/stopping_rule_study.*)
  scripts/pipeline_check/     test run on one recording, BIC lambda sweep, synthetic checks
  scripts/sepformer3_demo.py  input/output demo of the 3-speaker SepFormer on one excerpt
  scripts/export_separated.py separated 2 s segments as WAV + segments.csv (outputs/separated/, input for MFCC)
  scripts/sepwin_score.py     label-based score of the windowed separation (results/sepwin_scores.csv)
  scripts/sepformer_prefilter_test.py  SepFormer after Wiener / high-pass pre-filters (results/sepformer_prefilter.csv)
  scripts/eval_checks.py      sanity checks of the harness
  docs/sepformer_guide.md     guide to the windowed SepFormer stage: inputs, outputs, caveats for B2
  scripts/dataset_analysis/   dataset analysis scripts (reference.py builds the reference RTTMs)
  outputs/dataset_analysis/   reference/<track>/<session>.rttm, uem/, vad/ (gitignored;
                              ignore reference/*/ALL.rttm, it concatenates all sessions)
  outputs/systems/<name>/     system RTTMs <track>/<session>.rttm (gitignored)
  outputs/models/overlap/     first overlap detector models, tune split (gitignored)
  outputs/models/overlap_full_training/  trainset.joblib (+ .json: recordings used/excluded), default detector
  data/                       dev-set caches (gitignored): cache16k/, wiener16k/, sepformer16k/, sepwin16k/,
                              pretrained_models/ (SepFormer, downloaded by SpeechBrain)
  results/                    DER result tables (tracked)
05_ear1-baselines-main/       official EAR-1 baselines (organisers' repo), READ-ONLY, never modify
06_Paper/                     system report / 2-page paper: main.tex (IEEE conference template, IEEEtran),
                              references.bib, IEEEtran.cls/.bst next to main.tex, figures/, docs/ (HOWTOs,
                              extra .bib/.bst); build output is gitignored. ICASSP may require its own
                              paper kit (spconf.sty) instead: not confirmed by the organisers yet.
  icassp/                     system-description report: main_v2.tex shortened to 2 pages in the ICASSP 2027 paper kit (organisers' guidelines,
                              13 Dec 2026): system_report.tex + spconf.sty, references.bib, IEEEtran.bst; 2 pages + refs.
                              Build here: pdflatex, bibtex, pdflatex x2. Red \todo marks = info still needed from the team.
08_Inference_Package/         EAR-1 review (organisers' mail 16 Dec 2026): README.md (package README: setup, commands,
                              runtime), build_package.py (assembles code + ubm_512.pkl + trainset.joblib into a ZIP;
                              needs --ubm), make_submission.py (OpenBench ZIP with format checks),
                              SUBMISSION_RECORDS.md (IDs, scores, team info, compliance; [brackets] to fill in)
07_Presentation & Other deliverables/  report draft (.docx) and presentations (.pptx); gitignored,
                              shared through the team drive
```

Paper deadlines (EAR-1 site): system-description report Dec 22, 2026; invited 2-page papers Jan 7, 2027
(camera-ready Jan 28). External models must be declared by email before the eval data release (Dec 8, 2026).

## Official baselines (`05_ear1-baselines-main/`, read-only)

Verbatim copy of the organisers' repository https://github.com/earchallenge/ear1-baselines.
**Never change anything in this folder** (no edits, no new files, no outputs written into it, no
reformatting). To use something from it, copy or reimplement it in `04_Code/` and say where it
came from. It targets Linux + CUDA GPU + Conda; it does not run in our CPU venv.

What it is for (reference, not part of our pipeline):

- `diarization/ear1_baseline.py` + `run_baseline.sh`: DiariZen (`BUT-FIT/diarizen-wavlm-large-s80-md-v2`,
  WavLM-based) on D1 and R1 separately, stages `prepare` (reference RTTM from `A/P*.TextGrid`),
  `infer`, `score` (pyannote.metrics DER, zero collar, overlap scored, micro-averaged over sessions).
  Contributor-reported dev DER: **D1 31.2 %, R1 33.7 %** (per session in its README). This is the
  number to compare our system against, but note it is **not** an ESD-ON result: it does **not**
  use oracle VAD and scores against a **full-recording UEM** (silence included, so FA counts),
  with references from the close-talk `A/` TextGrids instead of the device TextGrid. Our harness
  scores differently, so compare with that caveat. DiariZen is a pretrained-embedding/EEND system
  outside our agreed pipeline: do not adopt it without the team's OK.
- `asr/`: Whisper large-v3 ASR with oracle segments (CER) and on DiariZen RTTMs (cpCER), for the
  ESR task; not relevant for ESD-ON except as context.
- Top-level `README.md`: challenge inputs (D1 only for the fixed track, R1 only for the moving
  track; all train/dev audio incl. H1/H2/H3 and headsets may be used as auxiliary **training**
  material), and the organisers' data corrections (sessions 20260909-6, 20260911-1/-5/-6,
  speaker-ID fixes in 20260910-4, 20260924-2, 20260924-8, exclude 20260916-5). The ASR README
  also mentions a timestamp-offset correction (`EAR1_timestamp_offsets.csv`) for R1 clock drift.

## Configuration

Dataset root, in order of priority: `--data-root` argument → environment variable
`EAR1_DATASET_ROOT` → the default OneDrive path in `04_Code/src/config.py`.

## Commands

Setup (Windows; venv in the repository root, gitignored):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r 04_Code/requirements.txt
```

Run from `04_Code/`:

```bash
../.venv/Scripts/python.exe scripts/train_overlap_trainset.py            # if the default detector is missing
../.venv/Scripts/python.exe main.py --session 20260908-1 --track R1 --ubm <UBM-path>
../.venv/Scripts/python.exe main.py --session 20260908-1 --track R1 --stop-after features
../.venv/Scripts/python.exe scripts/run_candidate_tests.py all --ubm <UBM-path> --variants V6 --through-b3
../.venv/Scripts/python.exe scripts/dataset_analysis/reference.py         # rebuild reference RTTM/UEM/VAD
```

- `main.py` needs the overlap model (default `--overlap-model trainset`:
  `outputs/models/overlap_full_training/trainset.joblib`; `--overlap-model tune` uses the first
  tune-split models from `scripts/train_overlap.py`) and a diagonal GMM UBM passed with `--ubm`
  (the team's `ubm_512.pkl`: 512 Gaussians, 20 MFCCs, trained on headset audio of the training set).
  MFCC extraction runs in frame batches; its recording-level CMVN uses all frames from the
  Wiener-filtered recording. The same statistics normalise the separated overlap streams.
- B2 defaults (= variant V6): BIC lambda 2, average linkage, stop threshold per recording
  (`--ahc-theta-mode relative`, theta -0.1: mean + theta x std of the seed-pair CLRs), 1-10 speakers,
  separated streams scored only (`--stream-mode score`). The first setting (V0: lambda 1, readapt,
  absolute theta 0, 2-8 speakers, streams clustered) is still available through the options.
- `--reuse-b1` reuses saved B1 results (overlap regions, Wiener output, SepFormer streams) to compare
  B2 settings on the same B1 output.
- `--stop-after features` writes the full-recording feature matrix and CMVN statistics under
  `outputs/pipeline/<session>/<track>/b2/features/` without requiring a UBM.

Pipeline (writes `outputs/systems/<name>/<track>/<session>.rttm`, scores, logs to `results/der_results.csv`):

```bash
../.venv/Scripts/python.exe run_pipeline.py --name <name> --split tune --max-minutes 5 --desc "..."
../.venv/Scripts/python.exe run_pipeline.py --name r2_reseg --split tune --set threshold=1.0 reseg=true switch_penalty=200
```

- Config keys (`--set key=value`): see `Config` in `04_Code/diarization/pipeline.py`.
- `--no-log` for sweeps; log only the runs that belong in the ablation table.
- First run of a dev recording fills the 16 kHz cache `04_Code/data/cache16k/` (~640 MB in total).
- `overlap=second|sepformer` needs the detector models: `../.venv/Scripts/python.exe scripts/train_overlap.py`
  (~1.5 min). Tune sessions use a leave-one-session-out model, all others the all-tune model.
- `overlap=sepformer` is slow on CPU (~10 min per full recording, ~real time); separated signals are
  cached in `data/sepformer16k/`, so a rerun or an interrupted run reuses them. Use `--jobs 2` (RAM).
- `overlap=oracle` uses reference overlap regions: **headroom only, never a valid system**.
- 3-speaker SepFormer demo (writes `outputs/sepformer3_demo/`): `../.venv/Scripts/python.exe scripts/sepformer3_demo.py --session 20260924-5 --track D1`

Evaluation (system RTTMs in `<hyp-dir>/<track>/<session>.rttm`, file ID `<session>_<track>`):

```bash
../.venv/Scripts/python.exe evaluate.py outputs/systems/<name> --split tune --config <name> --desc "..."
../.venv/Scripts/python.exe evaluate.py outputs/systems/<name> --sessions 20260908-1 --tracks D1 --max-minutes 5 --no-log
../.venv/Scripts/python.exe scripts/eval_checks.py --split dev     # harness sanity checks
```

- Prints DER / miss / FA / confusion per session and pooled per track (`ALL`, seconds summed),
  and appends the rows to `results/der_results.csv` (timestamp, git commit, config, description).
- `--max-minutes N` scores only the first N minutes (UEM cut), for quick runs.
- `eval_checks.py`: reference → DER 0; oracle VAD as one speaker → FA 0 and DER = 1 − (time of
  the most active speaker)/(total speaker time) (dev: ~51 % on both tracks); shifted and random-label
  references are cross-checked against pyannote.metrics. Logs to `results/der_checks.csv`.
- Hold-out session `20260923-5` has almost no overlap in its labels (0.18 s): annotated differently.

## Current pipeline (main.py): ablation (pooled DER %, dev; tune = tuned on, hold-out = never tuned on)

Rows 1-5 include B1 (Wiener, overlap detector at 0.5, SepFormer) and are scored on the B2 candidate
list (clustering label per candidate); row 6 runs through B3. Sources: `results/b2_der_results.csv`
(V-variants), `results/overlap_detector_der.csv`, `results/b3_der_results.csv`, row 0 from
`results/der_results.csv`. Reports: `results/b2_test_report.md`, `overlap_detector.md`,
`clustering_diagnostics.md`, `stopping_rule_study.md`.

| Row | System | Tune D1 | Tune R1 | Hold-out D1 | Hold-out R1 |
| --- | --- | --- | --- | --- | --- |
| 0 | Oracle VAD as one speaker | 51.5 | 51.5 | 50.0 | 49.9 |
| 1 | V0: B1 + B2 first setting (lambda 1, readapt, theta 0, 2-8 spk, streams clustered) | 44.9 | 46.4 | 37.5 | 41.6 |
| 2 | V2: + average linkage, BIC lambda 2 | 40.5 | 43.3 | 35.1 | 41.6 |
| 3 | V3: + streams scored only | 38.8 | 41.0 | 34.6 | 41.4 |
| 4 | V6: + stop threshold per recording (theta -0.1), 1-10 spk | 40.9 | 39.8 | 18.3 | 11.5 |
| 5 | V6 + overlap detector trained on the training set | 38.2 | 38.4 | 14.8 | 9.6 |
| 6 | + B3 (Hungarian, Viterbi): full system (`b3_V6_ovl_trainset_t050`) | 37.6 | 37.9 | 13.3 | 9.0 |
| diag | V4: V2 with the reference speaker count (not valid) | 43.1 | 47.4 | 18.3 | 11.1 |

Full system pooled over all 7 dev sessions: D1 29.0 %, R1 27.7 %. Tune error is mostly miss (20.3 %,
undetected overlap) and confusion (16.3-16.9 %); false alarm < 1 %. With a fixed threshold the
clustering stopped at 2 speakers almost everywhere; the per-recording threshold fixes the hold-out
speaker count. The training-set detector marks about half as much overlap as the tune-split one
(fewer false alarms and less confusion); lower thresholds (0.35, 0.25) raised DER. R1 is not worse
than D1 (equal on tune, lower on hold-out, mainly 20260923-1).

## First baseline (run_pipeline.py, diarization/): ablation (pooled DER %, dev)

| Row | System | Tune D1 | Tune R1 | Hold-out D1 | Hold-out R1 |
| --- | --- | --- | --- | --- | --- |
| 0 | Oracle VAD as one speaker (`max_speakers=1`) | 51.5 | 51.5 | 50.0 | 49.9 |
| 1 | MFCC+Δ+ΔΔ, CMVN, 1.5 s windows, AHC cosine/average (`threshold=1.0`) | 54.2 | 57.3 | 42.2 | 43.3 |
| 2 | + GMM(16)/Viterbi resegmentation (`reseg=true switch_penalty=200`) | 53.1 | 51.4 | 25.1 | 39.6 |
| 3 | + mild Wiener, gain floor 0.3 (`wiener=true`), penalty re-tuned to 100 | 44.3 | 47.3 | 17.4 | 41.8 |
| 4a | + overlap detector, 2nd speaker = second-best GMM (`overlap=second`) | 45.3 | 46.5 | 21.9 | 43.3 |
| 4b | + overlap detector, SepFormer (whamr16k) + Hungarian assignment (`overlap=sepformer`) | 45.2 | 47.1 | 22.3 | 43.8 |
| H | Headroom (not valid): oracle overlap regions, second-best GMM (`overlap=oracle`) | 32.0 | 34.5 | 16.3 | 40.4 |

Notes: MFCC window statistics separate speakers poorly (ARI ~0.2–0.3 with the oracle speaker
count on tune). Tune sessions have much more overlap (miss 22.8 %) than hold-out (4.3 %).
The AHC threshold is a cliff: >= 1.1 gives one speaker everywhere. A strong Wiener filter
(gain floor 0.1) hurts. The Wiener cache is `04_Code/data/wiener16k/` (~1.3 GB for 2 gain floors);
at 16 kHz the filter takes ~10 s per recording (at 48 kHz it needs ~8 GB RAM and swaps).
Overlap detector (frame F1, threshold 0.5): ~0.4–0.5 on the overlap-rich tune sessions (precision
0.65–0.83), poor on hold-out (little overlap there), so it mostly adds false alarms on hold-out.
SepFormer (4b) gives no gain over second-best GMM (4a): the bottleneck is speaker modelling
(confusion 24–37 %), not separation. It takes ~10–25 min per recording on CPU (cached in
`04_Code/data/sepformer16k/`).
Pre-filtering before SepFormer (Wiener 0.3 / 0.1, 100 Hz high-pass, both; 6 three-speaker excerpts per track,
label-based activity score) changes nothing (differences <= 0.02). `sepformer-wsj03mix` (3 outputs) barely
separates (outputs correlate 0.6–0.8 with each other); `sepformer-whamr16k` (2 outputs) does (0.06–0.27).
Windowed separation (`diarization/separate_windows.py`): 2 s windows, hop 1 s, samples outside the VAD
set to 0, sepformer-whamr16k; the weaker output is kept if within `drop_db` of the stronger one (or, for
comparison, only in windows flagged by the overlap detector). Segments are not linked across windows.
First 5 min of 20260924-5: separation gain +0.06 (D1) / +0.16 (R1); the energy rule gets the segment
count right in only 55–64 % of the windows ("always one" baseline 48 %). Hop 0.5 s: same scores;
1 s windows: no gain on D1. Raw outputs cached in `data/sepwin16k/` (~15 MB per 5 min per track).
The first detector was trained on the tune split because the training set was online-only in OneDrive;
the current default detector is trained on 95 of 112 training recordings (`scripts/train_overlap_trainset.py`,
recordings with misaligned or chunked annotation excluded, 1000 iterations; see `results/overlap_detector.md`).
Pretrained model used: SepFormer `speechbrain/sepformer-whamr16k` (SpeechBrain; cite Subakan et al.,
"Attention is all you need in speech separation", ICASSP 2021); 3-speaker demo: `speechbrain/sepformer-wsj03mix`
(8 kHz, same citation).
