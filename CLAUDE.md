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
  TextGrids are for scoring only. Overlap must be detected from the audio.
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

Plan document: `03_Literature/Claude/ESD-ON_pipeline_plan.md`.
M04 decision note (results, findings, proposal): `03_Literature/Claude/M04_decision_note.md`.

## Repository layout

```
04_Code/
  main.py                     Wiener-filter demo on one session/track
  wiener_filter.py            VAD-controlled adaptive Wiener filter
  sepformer_separation.py     SepFormer separation of overlap regions (SpeechBrain)
  src/config.py               dataset root, output paths, tune/hold-out split
  src/analysis_utils.py       TextGrid/RTTM/UEM I/O, interval tools, DER (NIST method)
  src/evaluation.py           scoring of system RTTMs per session/track, results CSV
  evaluate.py                 CLI for src/evaluation.py
  run_pipeline.py             run the pipeline on sessions/tracks, score, log
  diarization/                the pipeline: audio.py (16 kHz cache, Wiener cache, oracle VAD),
                              features.py (MFCC, CMVN, windows), clustering.py (AHC, spectral),
                              resegment.py (GMM + Viterbi), embeddings.py (ECAPA),
                              overlap.py (overlap detector),
                              assign.py (2nd speaker: second-best GMM or SepFormer + Hungarian),
                              pipeline.py (Config + diarize())
  scripts/train_overlap.py    trains the overlap detector on the tune split
  scripts/eval_checks.py      sanity checks of the harness
  scripts/dataset_analysis/   dataset analysis scripts (reference.py builds the reference RTTMs)
  outputs/dataset_analysis/   reference/<track>/<session>.rttm, uem/, vad/ (gitignored;
                              ignore reference/*/ALL.rttm, it concatenates all sessions)
  outputs/systems/<name>/     system RTTMs <track>/<session>.rttm (gitignored)
  outputs/models/overlap/     overlap detector models (gitignored)
  data/                       dev-set caches (gitignored): cache16k/, wiener16k/, sepformer16k/, ecapa16k/, pyannote16k/,
                              pretrained_models/ (SepFormer, ECAPA, pyannote)
  results/                    DER result tables (tracked)
```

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
../.venv/Scripts/python.exe main.py --session 20260908-1 --track R1      # Wiener demo
../.venv/Scripts/python.exe scripts/dataset_analysis/reference.py         # rebuild reference RTTM/UEM/VAD
```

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
- `ov_detector=pyannote` uses the gated model `pyannote/segmentation-3.0`: accept its terms on
  huggingface.co and log in once with `.venv/Scripts/hf.exe auth login` (Read token; never commit it).
  Posteriors are cached in `data/pyannote16k/` (~20 s per recording on CPU the first time).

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

## Ablation so far (pooled DER %, dev; tune = tuned on, hold-out = never tuned on)

| Row | System | Tune D1 | Tune R1 | Hold-out D1 | Hold-out R1 |
| --- | --- | --- | --- | --- | --- |
| 0 | Oracle VAD as one speaker (`max_speakers=1`) | 51.5 | 51.5 | 50.0 | 49.9 |
| 1 | MFCC+Δ+ΔΔ, CMVN, 1.5 s windows, AHC cosine/average (`threshold=1.0`) | 54.2 | 57.3 | 42.2 | 43.3 |
| 2 | + GMM(16)/Viterbi resegmentation (`reseg=true switch_penalty=200`) | 53.1 | 51.4 | 25.1 | 39.6 |
| 3 | + mild Wiener, gain floor 0.3 (`wiener=true`), penalty re-tuned to 100 | 44.3 | 47.3 | 17.4 | 41.8 |
| 4a | + overlap detector, 2nd speaker = second-best GMM (`overlap=second`) | 45.3 | 46.5 | 21.9 | 43.3 |
| 4b | + overlap detector, SepFormer (whamr16k) + Hungarian assignment (`overlap=sepformer`) | 45.2 | 47.1 | 22.3 | 43.8 |
| 5 | Row 3 with ECAPA window embeddings instead of MFCC statistics, no reseg (`embed=ecapa threshold=1.0 reseg=false`) | 37.1 | 36.7 | 17.0 | 20.7 |
| 5a | Row 5 + overlap detector, second-best GMM (`overlap=second`) | 37.8 | 35.9 | 21.6 | 23.6 |
| 6 | Row 5 with NME spectral clustering, eigengap speaker count (`cluster=spectral`) | 35.4 | 35.5 | **6.5** | **9.0** |
| 6a | Row 6 + overlap detector, second-best GMM (`overlap=second`) | 36.3 | 34.9 | 11.0 | 11.9 |
| 7 | Row 6 + pyannote segmentation-3.0 overlap detection, second-best GMM (`overlap=second ov_detector=pyannote ov_threshold=0.4`) | **31.3** | **31.0** | 6.7 | 9.3 |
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
ECAPA (row 5) separates speakers far better than MFCC (ARI with the oracle speaker count 0.29–0.99
vs 0.01–0.44) and closes most of the D1/R1 gap on hold-out. Its embeddings are mean-centred and
L2-normalised, so cosine distances sit near 1: threshold cliff, 1.0–1.02 best, >= 1.06 collapses.
GMM reseg on top of ECAPA hurts slightly. The speaker count is still underestimated (8 → 2).
ECAPA cache: `04_Code/data/ecapa16k/` (small); ~1–2 min per recording on CPU the first time.
Spectral clustering (row 6, NME-SC: Park et al., IEEE SPL 2019) estimates the speaker count from
the eigengap, with no threshold to tune. It finds 3–6 speakers on hold-out (ref 4/4/7) but still
2 for the 8-speaker tune session 20260924-5. Tune is now dominated by miss (overlap, 22.8 %).
pyannote overlap detection (row 7) has frame F1 0.65–0.72 on the tune sessions at threshold 0.3 (own
classifier 0.32–0.51) and halves the tune miss (22.8 → 12.8 %), but confusion rises (second-best GMM
picks the wrong 2nd speaker). Hold-out has little overlap, so it stays at row-6 level there.
WeSpeaker ResNet34 embeddings (`embed=wespeaker`, `pyannote/wespeaker-voxceleb-resnet34-LM`) and longer
ECAPA windows (2 s, 3 s) give no gain on tune (32.1–32.5 % D1) and the same speaker counts. Cause of the
undercount: in the 2-speaker tune sessions two speakers hold 85–86 % of the speech, the others 1–9 % each,
so they never form a cluster; mean-centring of the embeddings is not the cause (tested).
The training set is online-only in OneDrive; the detector is therefore trained on the tune split.
Pretrained model used: SepFormer `speechbrain/sepformer-whamr16k` (SpeechBrain; cite Subakan et al.,
"Attention is all you need in speech separation", ICASSP 2021). ECAPA-TDNN
`speechbrain/spkrec-ecapa-voxceleb` (cite Desplanques et al., "ECAPA-TDNN", Interspeech 2020).
pyannote `pyannote/segmentation-3.0` (cite Plaquet & Bredin, "Powerset multi-class cross entropy loss
for neural speaker diarization", Interspeech 2023; Bredin, "pyannote.audio 2.1", Interspeech 2023). WeSpeaker (tested only; cite Wang et al., "Wespeaker", ICASSP 2023).
