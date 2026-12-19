# EAR-1 ESD-ON inference package: team "The Guess Who('s talking)"

This package reproduces our OpenBench submissions for **ESD-ON / D1** and **ESD-ON / R1**
(speaker diarization with oracle VAD). The system is described in the technical report
(`system_report.pdf`): Wiener filter, overlap regions from the overlapping oracle-VAD rows, SepFormer on the overlap
regions, MFCC + BIC + MAP-adapted GMM-UBM + agglomerative clustering, Hungarian assignment and Viterbi
smoothing. The same code and models are used for both tracks; only the input audio differs
(D1 audio for D1, R1 audio for R1).

## Contents

```
ear1_esd-on_guesswho/
  README.md                 this file
  make_submission.py        builds the OpenBench ZIP (one submission.rttm) per track, with format checks
  SHA256SUMS.txt            checksums of the two model files below
  04_Code/                  inference code (Python)
    main.py                 the pipeline (B1 -> B2 -> B3) for one recording
    scripts/run_evaluation.py   runs main.py on every evaluation recording and writes the RTTMs
    requirements.txt        dependencies with versions
    ubm_512.pkl             GMM-UBM (512 diagonal Gaussians on MFCCs), trained on EAR-1 training headset audio
    outputs/models/overlap_full_training/trainset.joblib   overlap detector (scikit-learn
                            HistGradientBoosting, 95 EAR-1 training recordings); not used with --overlap-source vad,
                            included for the development configuration
```

SHA-256 of `trainset.joblib` (as used for the submission): `aa2e7a9506bbd59528d855d9abfd0ad3e54e13062bf453429d0e750f69dbd9cd`.

SepFormer is not included: SpeechBrain downloads `speechbrain/sepformer-whamr16k` from Hugging Face on
the first run (revision `21a5b500c6f52fddc387c5d9e5fb13ffd6f039c5`, the current `main`; listed in the
EAR-1 declared resources) into `04_Code/outputs/pretrained_models/`. To pin the revision offline,
download that revision with `huggingface-cli download speechbrain/sepformer-whamr16k --revision 21a5b500c6f52fddc387c5d9e5fb13ffd6f039c5 --local-dir 04_Code/outputs/pretrained_models/sepformer-whamr16k`.
The SHA-256 of its `masknet.ckpt` is `e5fb8c690668e5d1bbbc9a8256974577093a09cd08e845e9f30024fdd33472ce`.

## Requirements

- Python 3.11, Windows 10/11 or Linux. **CPU only** is enough (no GPU needed; SepFormer uses CUDA if available).
- RAM: about 4 GB per recording processed in parallel.
- Disk: about 1 GB for the environment and models, plus intermediate outputs (~50 MB per recording).
- Runtime: about half the recording duration per recording on one laptop CPU core group
  (87 % of it in SepFormer). The full evaluation set (18 recordings of ~25 min per track, both tracks)
  took about 2.2 h on a laptop with 4 recordings in parallel x 4 threads.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux: source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r 04_Code/requirements.txt
```

## Input

The evaluation set as released by the organisers, unzipped into one folder `<EVAL>`:

```
<EVAL>/EAR1_Test_D1_audio/<session>.wav
<EVAL>/EAR1_Test_R1_audio/<session>.wav
<EVAL>/EAR1_Test_oracle_vad/{D1,R1}/oracle_vad.tsv     (session_id, start_s, end_s)
```

The oracle VAD rows are used twice: their union gives the speech regions, and the frames where two or
more rows are active give the overlap regions (`--overlap-source vad`; the rows are anonymous speech turns
that overlap where people talk at once). The submitted system therefore does not use the overlap detector at
evaluation time. The speaker counts (`speaker_counts.tsv`) are **not** used.

## Commands (run from `04_Code/`)

```bash
# 1. Diarize all evaluation recordings of both tracks (resumable: finished recordings are skipped)
python scripts/run_evaluation.py --system B_vad --overlap-source vad --eval-root <EVAL> --ubm ubm_512.pkl --jobs 4 --threads 4

# 2. Build the OpenBench ZIPs (checks every segment against the audio duration)
python ../make_submission.py --system-dir outputs/evaluation/B_vad --eval-root <EVAL> --tracks D1 R1
```

Per track only: add `--tracks D1` (or `R1`) to both commands.

Outputs:

| File | Content |
| --- | --- |
| `outputs/evaluation/B_vad/B_vad_D1.rttm`, `B_vad_R1.rttm` | all sessions of a track, file ID = session ID |
| `outputs/evaluation/B_vad/submission/ESD-ON_D1.zip`, `ESD-ON_R1.zip` | the OpenBench ZIPs (`submission.rttm` at the root) |
| `outputs/evaluation/B_vad/rttm/<track>/<session>.rttm` | one RTTM per recording |
| `outputs/evaluation/B_vad/logs/<session>_<track>.log` | `main.py` output per recording |
| `outputs/evaluation/B_vad/settings.json` | the settings of the run |

Settings: `main.py` defaults, i.e. the configuration frozen on the development set: Wiener gain floor 0.3,
overlap regions from the VAD rows (`--overlap-source vad`, the only setting that differs from the
frozen development configuration; chosen on the development set with a rule fixed before the evaluation run), SepFormer with 0.5 s context and
2 streams, MFCC c1-c19 with recording-level CMVN, BIC lambda 2 (1.5 s windows, 0.75 s hop), MAP relevance
factor 16, average-linkage AHC on CLR with a per-recording stop threshold mu + (-0.1) sigma, 1-10 speakers,
streams scored (not clustered), Hungarian assignment, Viterbi switch penalty 0.25.

To run one recording directly:

```bash
python main.py --eval-root <EVAL> --session 20261120-1 --track D1 --ubm ubm_512.pkl --overlap-source vad --stop-after b3
```

## Randomness

None at inference: the trained models are fixed files, SepFormer runs in evaluation mode and the
clustering and decoding are deterministic. A rerun on the development set reproduced the earlier DER
on every recording; timelines differed only in the sixth decimal of confidence values.

## Training (for reference, not needed to reproduce the submission)

- Overlap detector: `python scripts/train_overlap_trainset.py` (EAR-1 training set, D1 + R1; see
  `results/overlap_detector.md` in the source repository).
- UBM: 512-component diagonal GMM (scikit-learn 1.9.1) on MFCCs of the EAR-1 training headset recordings.
