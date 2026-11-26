"""Project-wide settings: where the dataset is, where outputs go, and how the dev set is split.

Dataset root, in order of priority:
  1. the --data-root argument of a script;
  2. the environment variable EAR1_DATASET_ROOT;
  3. the shared OneDrive folder at its usual place:
     <home>/OneDrive - KU Leuven/Gus Hoebrechts's files - Full Dataset

The dataset is read-only: nothing in this project writes into it.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # 04_Code/

DEFAULT_DATASET_ROOT = Path.home() / "OneDrive - KU Leuven" / "Gus Hoebrechts's files - Full Dataset"
DATASET_ROOT = Path(os.environ.get("EAR1_DATASET_ROOT", DEFAULT_DATASET_ROOT))

# Session folders live in one of these subfolders of the dataset root ("Train&Dev" = older layout;
# the development set folder is spelled "Development set" in some copies and "Developmentset" in others).
SET_FOLDERS = ("Development set", "Developmentset", "Training set", "Train&Dev")

TRACK_DEVICES = ("D1", "R1")        # D1 = Fixed-Array track input, R1 = Moving-Array track input

# ---------------------------------------------------------------------------- outputs
DATA_CACHE_DIR = PROJECT_ROOT / "data"                       # 16 kHz dev-set cache (gitignored)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"                       # generated files (gitignored)
ANALYSIS_DIR = OUTPUTS_DIR / "dataset_analysis"
REFERENCE_DIR = ANALYSIS_DIR / "reference"                   # <track>/<session>.rttm (ignore ALL.rttm)
UEM_DIR = ANALYSIS_DIR / "uem"                               # <track>/<session>.uem
RESULTS_DIR = PROJECT_ROOT / "results"                       # small DER tables, tracked in git

# ---------------------------------------------------------------------------- dev-set split
# Tune only on TUNE_SESSIONS. HOLDOUT_SESSIONS are scored and reported separately, never tuned on.
TUNE_SESSIONS = ("20260908-1", "20260908-2", "20260923-2", "20260924-5")
HOLDOUT_SESSIONS = ("20260923-1", "20260923-5", "20260924-2")
DEV_SESSIONS = tuple(sorted(TUNE_SESSIONS + HOLDOUT_SESSIONS))
SPLITS = {"tune": TUNE_SESSIONS, "holdout": HOLDOUT_SESSIONS, "dev": DEV_SESSIONS}
