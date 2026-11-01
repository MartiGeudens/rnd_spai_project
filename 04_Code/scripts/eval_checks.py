"""Sanity checks of the evaluation harness with trivial systems built from the reference.

  check_reference    the reference itself                         -> DER must be 0
  check_one_speaker  oracle VAD (union of all tiers) as 1 speaker -> FA = 0, and
                     DER = 1 - (talk time of the most active speaker) / (total speaker time), exactly
  check_shifted      reference shifted by +0.25 s                 -> cross-checked with pyannote.metrics
  check_random       each reference turn gets a random label      -> cross-checked with pyannote.metrics

The pyannote.metrics cross-check (optional dependency) recomputes miss / FA / confusion
independently, with the same UEM, zero collar and overlap scored.

Writes RTTMs to outputs/systems/check_*/ and logs to results/der_checks.csv.

Usage (from 04_Code/):
    python scripts/eval_checks.py --split dev
    python scripts/eval_checks.py --sessions 20260908-1 --max-minutes 5
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 04_Code/, so "src" can be imported
from src.analysis_utils import merge, recording_id, setup_console, union, write_rttm  # noqa: E402
from src.config import OUTPUTS_DIR, RESULTS_DIR, SPLITS, TRACK_DEVICES  # noqa: E402
from src.evaluation import (append_results, format_table, hyp_path, load_reference, load_uem,  # noqa: E402
                            read_recording, score_system)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    p.add_argument("--sessions", nargs="*")
    p.add_argument("--tracks", nargs="*", default=list(TRACK_DEVICES), choices=TRACK_DEVICES)
    p.add_argument("--max-minutes", type=float)
    return p.parse_args()


def clip(intervals, u0, u1):
    return [(max(s, u0), min(e, u1)) for s, e in intervals if min(e, u1) > max(s, u0)]


def systems(ref: dict, seed: int) -> dict:
    rng = random.Random(seed)
    labels = sorted(ref)
    rand: dict[str, list] = {}
    for ivs in ref.values():
        for iv in ivs:
            rand.setdefault(f"spk{rng.randrange(len(labels))}", []).append(iv)
    return {"check_reference": ref,
            "check_one_speaker": {"spk0": union(ref)},
            "check_shifted": {k: [(s + 0.25, e + 0.25) for s, e in v] for k, v in ref.items()},
            "check_random": {k: merge(v) for k, v in rand.items()}}


def pyannote_der(ref: dict, hyp: dict, uem) -> dict | None:
    try:
        from pyannote.core import Annotation, Segment, Timeline
        from pyannote.metrics.diarization import DiarizationErrorRate
    except ImportError:
        return None

    def annotation(d):
        a = Annotation()
        for spk, ivs in d.items():
            for i, (s, e) in enumerate(ivs):
                a[Segment(s, e), f"{spk}_{i}"] = spk
        return a

    metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    c = metric(annotation(ref), annotation(hyp), uem=Timeline([Segment(*uem)]), detailed=True)
    return {"total_s": c["total"], "miss_s": c["missed detection"], "fa_s": c["false alarm"],
            "conf_s": c["confusion"]}


def main():
    setup_console()
    args = parse_args()
    sessions = args.sessions or list(SPLITS[args.split])
    failures = []
    for i, session in enumerate(sessions):
        for track in args.tracks:
            ref = load_reference(track, session)
            for name, hyp in systems(ref, seed=i).items():
                path = hyp_path(OUTPUTS_DIR / "systems" / name, track, session)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_rttm(path, recording_id(session, track), hyp)

    for name in ("check_reference", "check_one_speaker", "check_shifted", "check_random"):
        hyp_dir = OUTPUTS_DIR / "systems" / name
        rows = score_system(hyp_dir, sessions, args.tracks, args.max_minutes)
        print(f"== {name}\n{format_table(rows)}")
        append_results(rows, name, "harness sanity check", args.max_minutes, 0.0, RESULTS_DIR / "der_checks.csv")
        for r in (r for r in rows if r["session"] != "ALL"):
            uem = load_uem(r["track"], r["session"], args.max_minutes)
            ref = load_reference(r["track"], r["session"])
            tag = f"{name} {r['track']} {r['session']}"
            if name == "check_reference" and r["DER"] > 0.01:
                failures.append(f"{tag}: DER {r['DER']:.3f} != 0")
            if name == "check_one_speaker":
                talk = [sum(e - s for s, e in clip(ivs, *uem)) for ivs in ref.values()]
                expected = 100.0 * (1.0 - max(talk) / sum(talk))
                if r["FA"] > 0.01 or abs(r["DER"] - expected) > 0.05:
                    failures.append(f"{tag}: DER {r['DER']:.3f} (expected {expected:.3f}), FA {r['FA']:.3f}")
            hyp = read_recording(hyp_path(hyp_dir, r["track"], r["session"]), recording_id(r["session"], r["track"]))
            other = pyannote_der(ref, hyp, uem)
            if other is not None:
                for k in ("total_s", "miss_s", "fa_s", "conf_s"):
                    if abs(other[k] - r[k]) > 0.05:
                        failures.append(f"{tag}: {k} {r[k]:.2f} s, pyannote {other[k]:.2f} s")
    print("\n".join(["FAILED:"] + failures) if failures else "All checks passed.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
