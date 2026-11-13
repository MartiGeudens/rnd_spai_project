# Guide: windowed SepFormer separation (B1)

For whoever builds a module that comes **after** the SepFormer step (B2: MFCC + clustering).
This guide covers only the separation part: what goes in, what comes out and what happens in
between.

Files involved (all relative to `04_Code/`):

| File | Role |
| --- | --- |
| `diarization/separate_windows.py` | **The module.** Cuts the recording into windows, runs them through SepFormer, decides which outputs are kept. |
| `scripts/export_separated.py` | CLI: writes the segments as WAV files + `segments.csv`. |
| `sepformer_separation.py` | Thin wrapper around SpeechBrain (`SepformerSeparator`): loads the model. |
| `scripts/sepwin_score.py` | Evaluation of the separation against the labels (scoring only). |

> Not to be confused with `diarization/assign.py` (`overlap=sepformer`, row 4b in the ablation).
> That one only separates the regions found by the overlap detector, *inside* the existing pipeline.
> This guide is about the new windowed approach, which separates the **whole** recording.

---

## 1. What it does, in short

1. The recording (D1 or R1, 16 kHz) is cut into windows of **2 s**, every **1 s** (so consecutive
   windows overlap by 50 %).
2. Everything outside the oracle VAD is set to **0**. Windows with less than **0.2 s** of speech are
   skipped.
3. Every window goes through **`speechbrain/sepformer-whamr16k`** (trained on noisy, reverberant
   2-speaker mixtures, 16 kHz). It always gives **2 outputs** per window.
4. Per window, 1 or 2 outputs are kept (see §3).
5. Result: a list of **segments**, each a 2 s piece of audio that (ideally) holds one speaker.

Why short windows: the shorter the window, the fewer different speakers it holds. On the dev set
(D1) a 2 s window holds at most 2 speakers in 89 % of the windows (98 %: at most 3). SepFormer with
2 outputs fits that well.

**Important:** SepFormer does not know *who* is speaking. The order of output 0 and output 1 is
arbitrary per window. Output 0 in window 5 is not necessarily the same speaker as output 0 in
window 6. **Segments are not linked across windows: your module (the clustering) has to solve
that.**

---

## 2. Input

Allowed input only (challenge rules):

- **Audio of one track**: `D1` (fixed mic) or `R1` (moving mic), via `diarization/audio.py`:
  `load_audio()` → mono float32, 16 kHz (cached in `data/cache16k/`). Optionally Wiener-filtered via
  `load_enhanced()` (parameter `wiener=<gain floor>`, e.g. `0.3`).
- **Oracle VAD**: `load_vad()` → list of `(start, end)` in seconds (union of all TextGrid tiers,
  no speaker identity).

No labels, no close-talk audio. The labels are only used in `sepwin_score.py`, to score afterwards.

---

## 3. Which outputs are kept (`mode`, `drop_db`)

Per window, the levels (dB, mean power) of the 2 outputs are computed.

- **`mode="all"`** (default): every speech window is separated. The weaker output is only kept if it
  is **at most `drop_db` dB** (default **15**) below the stronger one. Otherwise we assume there was
  only one speaker and the weak output is residue → 1 segment.
- **`mode="overlap"`** (for comparison): only windows where the overlap detector
  (`diarization/overlap.py`) finds at least 0.1 s of overlap use the SepFormer outputs (with the same
  `drop_db` rule). All other windows give the **unseparated** (VAD-masked) mixture as one segment
  (`out = -1`).

How well that choice works (first 5 min of `20260924-5`, `results/sepwin_scores.csv`): the right
number of segments is chosen in only ~55–64 % of the windows. So expect some segments to still hold
2 speakers, and some 2-speaker windows to give only 1 segment.

---

## 4. Output

### 4a. In Python (recommended for a new module)

```python
from diarization.separate_windows import segments

segs = segments("20260924-5", "D1", mode="all", drop_db=15.0,
                win_s=2.0, hop_s=1.0, wiener=None, max_minutes=5)
```

Returns a `list[Segment]`, sorted by window and, within a window, strongest output first:

| Field | Type | Meaning |
| --- | --- | --- |
| `start`, `end` | float (s) | Start/end of the **window** in the recording (always `end - start = win_s`). |
| `window` | int | Index of the window **among the kept windows** (skipped silent windows do not count, so `window` ≠ `start / hop_s`). |
| `out` | int | SepFormer output `0` or `1`; `-1` = unseparated mixture (only with `mode="overlap"`). |
| `level_db` | float | Level of the output in dB on the raw SepFormer scale (only comparable within a recording). |
| `rel_db` | float | Level relative to the strongest output of the same window (`0` = strongest, e.g. `-13.5` = weaker). |
| `signal` | `np.ndarray` (float32) | The audio, 16 kHz, length `win_s * 16000` (= 32000 samples). |

Lower-level building blocks, if you want more control:

- `separated_windows(session, track, ...)` → `starts (n,)`, `mix (n, L)` (masked mixtures),
  `outputs (n, 2, L)` (raw SepFormer outputs, both always present).
- `levels_db(outputs)` → `(n, 2)` levels; `keep_outputs(lv, drop_db)` → 1 or 2 per window.

### 4b. As files (`export_separated.py`)

```bash
../.venv/Scripts/python.exe scripts/export_separated.py --session 20260924-5 --track D1 --max-minutes 5
```

Options: `--win 2 --hop 1 --mode all|overlap --drop-db 15 --wiener 0.3`.

Writes to
`outputs/separated/<session>_<track>/win<w>_hop<h>_<mode>_drop<d>/` (gitignored):

- `w<window>_<start>_o<k>.wav`, e.g. `w00002_00003.00_o1.wav` = window 2, starting at 3.00 s,
  output 1. `_mix.wav` = unseparated window (`mode=overlap`).
  16 kHz, 16-bit mono, **peak-normalised to −1 dBFS** (SepFormer's scale is arbitrary; the original
  levels are in the CSV).
- `segments.csv`: one row per WAV file (see §4c for the exact format).

`outputs/` is gitignored, so these files are **not** in the repository: everyone generates them
locally with the command above. That needs the venv (`04_Code/requirements.txt`), access to the
dataset (OneDrive, dev set), and an internet connection on the first run (model download).

### 4c. `segments.csv` format

Plain comma-separated text (ASCII, Windows line endings `\r\n`), one header row, no index column,
written by `pandas.DataFrame.to_csv`. One row per segment = one row per WAV file in the same folder.
Rows are sorted by `window` (so by `start`), and within a window the strongest output comes first.

| Column | Type | Unit | Meaning |
| --- | --- | --- | --- |
| `file` | str | – | WAV file name, relative to the folder of the CSV. Pattern `w<window:05d>_<start:08.2f>_o<out>.wav`, or `..._mix.wav` when `out = -1`. |
| `start` | float | s | Window start, measured from the start of the recording (same time axis as the RTTM / VAD). Multiple of `hop_s`. |
| `end` | float | s | Window end = `start + win_s`. |
| `window` | int | – | Window index among the kept (non-silent) windows, from 0. Rows with the same `window` come from the same piece of audio. |
| `out` | int | – | `0` or `1` = SepFormer output; `-1` = unseparated mixture (only with `--mode overlap`). Arbitrary per window: no speaker identity. |
| `level_db` | float (2 dec.) | dB | Mean power of the output before normalisation (raw SepFormer scale). Only compare within one recording. |
| `rel_db` | float (2 dec.) | dB | `level_db` minus that of the strongest output of the same window. `0` = strongest; always ≥ `-drop_db`. |

Example:

```
file,start,end,window,out,level_db,rel_db
w00000_00001.00_o1.wav,1.0,3.0,0,1,-67.42,0.0
w00001_00002.00_o0.wav,2.0,4.0,1,0,-55.95,0.0
w00002_00003.00_o0.wav,3.0,5.0,2,0,-62.26,0.0
w00002_00003.00_o1.wav,3.0,5.0,2,1,-75.8,-13.53
```

Window 0 starts at 1.0 s, because the window at 0.0 s held too little speech and was skipped.
Window 2 gave two segments (the weak output is 13.5 dB below the strong one, within 15 dB); windows 0
and 1 gave one each.

Every WAV: 16 kHz, mono, 16-bit PCM, exactly `win_s` long (2 s = 32000 samples), peak −1 dBFS.
Sample `i` of a WAV is at time `start + i / 16000` in the recording.

The folder name holds the settings used: `win<w>_hop<h>_<mode>_drop<d>` (e.g.
`win2_hop1_all_drop15`), and the parent folder is `<session>_<track>`.

### 4d. Minimal loader (tested)

From the CSV to MFCCs of the speech frames only, with the project's own feature code. Run from
`04_Code/`:

```python
from pathlib import Path
import pandas as pd
import soundfile as sf
from diarization.audio import load_vad
from diarization.features import HOP_S, frame_mask, mfcc

session, track = "20260924-5", "D1"
seg_dir = Path(f"outputs/separated/{session}_{track}/win2_hop1_all_drop15")
df = pd.read_csv(seg_dir / "segments.csv")
vad = load_vad(session, track)                       # [(start, end), ...] in s, whole recording

feats = []                                           # one (n_speech_frames, 57) array per row of df
for row in df.itertuples():
    x, sr = sf.read(seg_dir / row.file, dtype="float32")         # 32000 samples at 16 kHz
    F = mfcc(x, sr)                                              # (201, 57): 19 MFCC + Δ + ΔΔ, hop 10 ms
    # VAD inside this window, in window-relative seconds
    local = [(max(s, row.start) - row.start, min(e, row.end) - row.start)
             for s, e in vad if e > row.start and s < row.end]
    feats.append(F[frame_mask(local, len(F))])                   # drop the non-speech frames
# frame i of a segment is at time row.start + i * HOP_S in the recording
```

On the exported 20260924-5 D1 segments this gives 40–200 speech frames per segment. CMVN
(`features.cmvn`) and the clustering come next, in your module.

Why the VAD mask instead of "non-zero samples": outside the VAD the outputs are almost always exactly
0 in the WAV (16-bit rounding), but SepFormer can leave tiny residue there (checked: up to ~−50 dBFS
in a few samples). The VAD mask is exact and matches the rest of the pipeline.

---

## 5. What to watch out for in the next module (B2)

1. **Silences are zeros.** Every segment is 2 s long, but outside the VAD it is exactly 0. MFCCs on
   zero frames are meaningless (log of zero energy). Use only frames inside the VAD: build a mask with
   `load_vad()` for the window's `[start, end]`, or with `diarization/features.py` → `frame_mask()`
   (frame hop 10 ms).
2. **Windows overlap.** With hop 1 s, every second of audio is in 2 windows (and so in 2–4
   segments). When you go back to a timeline/RTTM, you have to combine those overlapping decisions
   (e.g. vote per frame, or use only the middle part of each window).
3. **No speaker links.** `out=0` and `out=1` are arbitrary per window. Treat every segment as an
   independent piece of audio; the clustering decides who is who.
4. **Times are window bounds**, not speech bounds. A segment of 3.0–5.0 s may hold only 0.4 s of
   speech.
5. **Same sample rate.** Everything is 16 kHz. Compute MFCCs of any unseparated audio you want to
   compare with it at 16 kHz too (see CLAUDE.md, B2).
6. **Levels**: use `rel_db` if you want a confidence weight (weak second outputs are more often
   residue). `level_db` is only comparable within one recording, and the WAVs are normalised, so take
   levels from the CSV, not from the WAV.
7. **Quality is limited.** On the first 5 min of `20260924-5` the outputs follow an individual
   speaker only slightly better than the mixture does (gain +0.06 on D1, +0.16 on R1, label-based
   score). Do not expect clean sources.

---

## 6. Cache, run time and rules

- **Cache**: raw outputs per recording and setting in
  `data/sepwin16k/<session>_<track>_<raw|w0.3>_win<w>_hop<h>.npz` (int16 + scale, ~15 MB per
  5 min per track). Dev sessions only. A run on the first N minutes is stored; a later, longer run
  only separates the missing windows. `mode` and `drop_db` can change without running SepFormer
  again.
- **Run time**: SepFormer on CPU is slow (roughly real time or slower; with hop 1 s, about 2× the
  recording length of audio goes through the model). Start with `--max-minutes 5`.
- **Model**: downloaded by SpeechBrain on the first run into `data/pretrained_models/`.
- **Citation**: `speechbrain/sepformer-whamr16k`, Subakan et al., "Attention is all you need in
  speech separation", ICASSP 2021.
- `mode="overlap"` needs the overlap detector models:
  `../.venv/Scripts/python.exe scripts/train_overlap.py`.

## 7. Evaluating the separation itself

```bash
../.venv/Scripts/python.exe scripts/sepwin_score.py --session 20260924-5 --max-minutes 5
```

Writes to `results/sepwin_scores.csv`: whether the number of segments per window is right (`acc`,
`keep1_given1`, `keep2_given2`) and how well the outputs follow individual speakers (`act_out`,
`act_in`, `gain`, `xcorr`). See the script's docstring for the definitions.
