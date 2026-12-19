"""Assemble the reproducible inference package for the EAR-1 review into one folder (and a ZIP).

Copies the inference code of 04_Code/ (no data, outputs, caches or dataset-analysis results), the two
model files the team trained, this folder's README and make_submission.py. SepFormer is not copied:
SpeechBrain downloads it on the first run (speechbrain/sepformer-whamr16k, revision 21a5b500, see README).

Usage (from the repository root):
    python 08_Inference_Package/build_package.py --ubm <path to ubm_512.pkl> --out <output folder>
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "04_Code"
OVERLAP_MODEL = CODE / "outputs" / "models" / "overlap_full_training" / "trainset.joblib"
SKIP_DIRS = {"data", "outputs", "results", "__pycache__", ".ipynb_checkpoints", "docs"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ubm", type=Path, required=True, help="the team's ubm_512.pkl")
    p.add_argument("--out", type=Path, required=True, help="output folder (created)")
    p.add_argument("--no-zip", action="store_true")
    a = p.parse_args()
    for f in (a.ubm, OVERLAP_MODEL):
        if not f.is_file():
            raise SystemExit(f"missing: {f}")
    pkg = a.out / "ear1_esd-on_guesswho"
    if pkg.exists():
        raise SystemExit(f"{pkg} exists: remove it first")
    shutil.copytree(CODE, pkg / "04_Code",
                    ignore=lambda d, names: [n for n in names if n in SKIP_DIRS or n.endswith((".pyc", ".wav", ".WAV"))])
    # src/ must stay; results/ and outputs/ are rebuilt by the run. Keep only the model files we need.
    model_dst = pkg / "04_Code" / "outputs" / "models" / "overlap_full_training"
    model_dst.mkdir(parents=True)
    shutil.copy2(OVERLAP_MODEL, model_dst / "trainset.joblib")
    json_meta = OVERLAP_MODEL.with_suffix(".json")
    if json_meta.is_file():
        shutil.copy2(json_meta, model_dst / json_meta.name)
    shutil.copy2(a.ubm, pkg / "04_Code" / "ubm_512.pkl")
    (pkg / "04_Code" / "results").mkdir()
    for name in ("README.md", "make_submission.py"):
        shutil.copy2(Path(__file__).with_name(name), pkg / name)
    report = ROOT / "06_Paper" / "icassp" / "system_report.pdf"
    if report.is_file():
        shutil.copy2(report, pkg / report.name)
    sums = {rel: sha256(pkg / rel) for rel in ("04_Code/ubm_512.pkl",
                                               "04_Code/outputs/models/overlap_full_training/trainset.joblib")}
    (pkg / "SHA256SUMS.txt").write_text("".join(f"{h}  {rel}\n" for rel, h in sums.items()), encoding="utf-8")
    for rel, h in sums.items():
        print(f"{h}  {rel}")
    if not a.no_zip:
        archive = shutil.make_archive(str(pkg), "zip", a.out, pkg.name)
        print(f"package: {archive}")


if __name__ == "__main__":
    main()
