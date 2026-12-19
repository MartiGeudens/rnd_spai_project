# EAR-1 review: submission records and team information

Team: **The Guess Who('s talking)** (OpenBench team name: [fill in if different])
Reply to the organisers' mail of 16 December 2026 by **22 December 2026, 23:59 AoE**, with:
the report (`06_Paper/icassp/system_report.pdf`), the inference package (ZIP made by
`08_Inference_Package/build_package.py`, or a download link) and the text below.

Fields in [brackets] still have to be filled in. The submission IDs are the numbers in the result-page links
under **My Submissions** (OpenBench shows no field labelled "Submission ID").

## 1. Submission records

| Team | Task / track | Submission ID | Metric | Score |
| --- | --- | --- | --- | --- |
| The Guess Who('s talking) | ESD-ON / D1 | 1586 | DER | 52.945 % |
| The Guess Who('s talking) | ESD-ON / R1 | 1587 | DER | 53.4169 % |

Result pages: https://www.open-bench.net/community/competitions/31/submissions/1586 (D1, submitted 15 Dec 2026 05:33 AoE)
and https://www.open-bench.net/community/competitions/31/submissions/1587 (R1, 05:34 AoE); both scored on all 18 meetings.

Same checkpoints, configuration and command for both tracks (only the input audio differs):

- Checkpoints: `04_Code/ubm_512.pkl` (GMM-UBM), `04_Code/outputs/models/overlap_full_training/trainset.joblib`
  (overlap detector, not used by this system), `speechbrain/sepformer-whamr16k` revision `21a5b500c6f52fddc387c5d9e5fb13ffd6f039c5`
  (downloaded automatically). Checksums in `SHA256SUMS.txt`.
- Configuration: `main.py` defaults (configuration frozen on the development set) with overlap regions taken
  from the frames where two or more oracle-VAD rows are active (`--overlap-source vad`); uploaded ZIPs:
  `07_Challenge_Submission/ESD-ON_D1_B_vad.zip` and `ESD-ON_R1_B_vad.zip`. Settings written to
  `outputs/evaluation/B_vad/settings.json` by the run.
- Inference command (from `04_Code/`):
  `python scripts/run_evaluation.py --system B_vad --overlap-source vad --eval-root <EVAL> --ubm ubm_512.pkl --tracks D1` (or `R1`),
  then `python ../make_submission.py --system-dir outputs/evaluation/B_vad --eval-root <EVAL> --tracks D1` (or `R1`).


## 2. Team members

| Name | Affiliation | Department / programme | E-mail |
| --- | --- | --- | --- |
| Gus Hoebrechts | KU Leuven | Faculty of Engineering Technology, Group T Leuven Campus | gus.hoebrechts@student.kuleuven.be |
| Vinolia Saju | KU Leuven | Faculty of Engineering Technology, Group T Leuven Campus | vinolia.saju@student.kuleuven.be |
| Marti Geudens | KU Leuven | Faculty of Engineering Technology, Group T Leuven Campus | marti.geudens@student.kuleuven.be |
| Jonathan Van de Velde | KU Leuven | Faculty of Engineering Technology, Group T Leuven Campus | jonathan.vandevelde@student.kuleuven.be |

Changes since registration: [none / describe].

## 3. Compliance

- All contributors are listed above; each member took part in only this EAR-1 team.
- The system was developed independently within the team, as a student R&D project at KU Leuven; no code,
  weights, training results or predictions were shared with other EAR-1 teams.
- Training data: EAR-1 training set only (D1/R1 audio and labels for the overlap detector; headset audio for
  the UBM). The development set was used for tuning and testing only. No evaluation labels, trajectories,
  video or auxiliary sensors were used; at evaluation each track uses only its own audio and the oracle VAD.
- External resources: one public pretrained model, SpeechBrain SepFormer WHAMR 16 kHz
  (`speechbrain/sepformer-whamr16k`, revision `21a5b500c6f52fddc387c5d9e5fb13ffd6f039c5`), which is on the
  official EAR-1 declared-resource list. Software: SpeechBrain 1.1.2, PyTorch 2.15 (CPU), scikit-learn 1.9.1.
- [Complete the membership and resource declarations of the attached guide if it has a form for them.]
