# Archive: experiments beyond the agreed pipeline

These experiments went beyond the pipeline the team agreed on (B1–B4: Wiener → SepFormer → MFCC →
GMM/AHC → Hungarian/Viterbi). On 6 Nov 2026 they were taken out of the main pipeline, because the
goal is the agreed implementation, not the lowest DER. They are kept here to come back to later.

**Not imported by anything.** The files in this folder are copies of the modules as they were at
commit `9eb9388`; they import each other as `diarization.*` and will not run from this folder.

## How to go back

The complete working state is on the local branch `archive/beyond-plan` (commit `9eb9388`):

```bash
git switch archive/beyond-plan        # look at / run the full version
git switch main                       # back
```

Or bring single modules back into `04_Code/diarization/` from this folder (and `pyannote.audio` back
into `requirements.txt` for the pyannote parts).

## What is here

| File | What it added |
| --- | --- |
| `embeddings.py` | ECAPA-TDNN (`embed=ecapa`) and WeSpeaker ResNet34 (`embed=wespeaker`) window embeddings, cached in `data/ecapa16k/` |
| `clustering.py` | NME spectral clustering with eigengap speaker count (`cluster=spectral`), next to AHC |
| `overlap.py` | pyannote segmentation-3.0 overlap posteriors (`ov_detector=pyannote`), cached in `data/pyannote16k/` |
| `pipeline.py` | `Config` + `diarize()` with the options above |

## Results (pooled DER %, dev; same harness as the main ablation table)

| Row | System | Tune D1 | Tune R1 | Hold-out D1 | Hold-out R1 |
| --- | --- | --- | --- | --- | --- |
| 5 | Row 3 with ECAPA window embeddings instead of MFCC statistics, no reseg (`embed=ecapa threshold=1.0 reseg=false`) | 37.1 | 36.7 | 17.0 | 20.7 |
| 5a | Row 5 + overlap detector, second-best GMM (`overlap=second`) | 37.8 | 35.9 | 21.6 | 23.6 |
| 6 | Row 5 with NME spectral clustering, eigengap speaker count (`cluster=spectral`) | 35.4 | 35.5 | 6.5 | 9.0 |
| 6a | Row 6 + overlap detector, second-best GMM (`overlap=second`) | 36.3 | 34.9 | 11.0 | 11.9 |
| 7 | Row 6 + pyannote segmentation-3.0 overlap detection (`overlap=second ov_detector=pyannote ov_threshold=0.4`) | 31.3 | 31.0 | 6.7 | 9.3 |

All runs are also in `04_Code/results/der_results.csv` (with git commit and config).

## Findings

- ECAPA separates speakers far better than MFCC statistics (ARI with the oracle speaker count
  0.29–0.99 vs 0.01–0.44) and closes most of the D1/R1 gap on hold-out. Embeddings are mean-centred
  and L2-normalised, so cosine distances sit near 1: AHC threshold 1.0–1.02 best, >= 1.06 collapses.
  GMM reseg on top of ECAPA hurts slightly.
- Spectral clustering finds 3–6 speakers on hold-out (reference 4/4/7) but still 2 for the
  8-speaker tune session 20260924-5.
- pyannote overlap detection: frame F1 0.65–0.72 on tune (own classifier 0.32–0.51); halves the tune
  miss (22.8 → 12.8 %), but confusion rises (second-best GMM picks the wrong 2nd speaker).
- WeSpeaker and longer ECAPA windows (2 s, 3 s): no gain (tune D1 32.1–32.5 %), same speaker counts.
- Speaker undercount cause: in three tune sessions two speakers hold 85–86 % of the speech and the
  others 1–9 % each, so the minor speakers never form a cluster. Mean-centring is not the cause.
- Plan not implemented: clustering *local speakers* (pyannote segmentation per 10 s chunk + one
  embedding per local speaker + clustering), as in the pyannote 3.x pipeline.

## Setup for the pyannote parts

`pyannote/segmentation-3.0` and `pyannote/wespeaker-voxceleb-resnet34-LM` are gated: accept the terms on
huggingface.co and log in once with `.venv/Scripts/hf.exe auth login` (Read token; never commit it).

## Citations (if any of this is reported)

- ECAPA-TDNN `speechbrain/spkrec-ecapa-voxceleb`: Desplanques et al., "ECAPA-TDNN", Interspeech 2020.
- NME-SC: Park et al., IEEE Signal Processing Letters 2019.
- pyannote `segmentation-3.0`: Plaquet & Bredin, "Powerset multi-class cross entropy loss for neural
  speaker diarization", Interspeech 2023; Bredin, "pyannote.audio 2.1", Interspeech 2023.
- WeSpeaker: Wang et al., "Wespeaker", ICASSP 2023.
