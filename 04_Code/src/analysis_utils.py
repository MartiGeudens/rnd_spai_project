"""Shared helpers for the dataset-analysis scripts in scripts/dataset_analysis/.

Sections
  1. paths       where the dataset is and where outputs go
  2. files       sessions, case-insensitive file lookup, official split list
  3. TextGrid    a small reader for Praat TextGrid files
  4. speakers    tier name -> speaker ID, speech intervals per speaker
  5. intervals   merge, union (= oracle-VAD replica), gaps, overlap counting
  6. formats     RTTM, .lab and UEM files
  7. DER         diarization error rate
  8. envelopes   energy envelope of a recording and the time lag between two envelopes

Nothing here changes or filters audio, and nothing writes into the dataset.
"""
from __future__ import annotations

import codecs
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# ============================================================================ 1. paths

# Paths and track names come from src/config.py (dataset root: --data-root, EAR1_DATASET_ROOT or the default).
from .config import ANALYSIS_DIR as OUT_DIR  # noqa: E402
from .config import DATASET_ROOT, PROJECT_ROOT, SET_FOLDERS, TRACK_DEVICES  # noqa: E402,F401


def setup_console() -> None:
    """Make print() work with Chinese text on a Windows console (default code page cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def make_out_dir(path, data_root=DATASET_ROOT) -> Path:
    """Create an output folder; refuse any folder inside the (read-only) dataset."""
    out, data = Path(path).resolve(), Path(data_root).resolve()
    if out == data or data in out.parents:
        raise SystemExit(f"Refusing to write into the dataset folder: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _portable(value):
    """Paths relative to the repository root, so saved settings contain no machine-specific folders."""
    if isinstance(value, Path):
        try:
            return os.path.relpath(value, PROJECT_ROOT)
        except ValueError:                       # e.g. on another drive
            return value.name
    if isinstance(value, (list, tuple)):
        return [_portable(v) for v in value]
    return value


def save_settings(out_dir, script: str, args) -> None:
    """Write the command-line settings of a run next to its outputs (paths relative to the repository root)."""
    info = {"script": Path(script).name, "run_at": datetime.now().isoformat(timespec="seconds"),
            "args": {k: _portable(v) for k, v in vars(args).items()}}
    path = Path(out_dir) / f"{Path(script).stem}_settings.json"
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


# ============================================================================ 2. files

SESSION_RE = re.compile(r"^\d{8}-\d+$")
DEVICE_RE = re.compile(r"^[DHR]\d+$", re.IGNORECASE)
DEVICE_KIND = {"D": "fixed far-field mic", "H": "table mic", "R": "moving mic"}


def _set_folders(data_root) -> list[Path]:
    """The existing set folders ("Development set", "Training set", or the older "Train&Dev")."""
    folders = [Path(data_root) / name for name in SET_FOLDERS if (Path(data_root) / name).is_dir()]
    if not folders:
        raise SystemExit(f"No session folders found in {data_root} (expected one of: {', '.join(SET_FOLDERS)}). "
                         "Pass --data-root or set EAR1_DATASET_ROOT.")
    return folders


def list_sessions(data_root=DATASET_ROOT, only=None) -> list[str]:
    """Session folder names, sorted by date and then take number (20260909-2 before 20260909-10)."""
    names = sorted({p.name for root in _set_folders(data_root) for p in root.iterdir()
                    if p.is_dir() and SESSION_RE.match(p.name)},
                   key=lambda n: (int(n.split("-")[0]), int(n.split("-")[1])))
    if only:
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise SystemExit(f"Unknown session(s): {', '.join(unknown)}")
        names = [n for n in names if n in set(only)]
    return names


def session_dir(data_root, session: str) -> Path:
    """Folder of one session, in whichever set folder it is."""
    for root in _set_folders(data_root):
        if (root / session).is_dir():
            return root / session
    raise SystemExit(f"Session {session} not found under {data_root}")


def find_file(folder: Path | None, stem: str, ext: str) -> Path | None:
    """Case-insensitive lookup; the data mixes .WAV and .wav."""
    if folder is None or not folder.is_dir():
        return None
    for p in folder.iterdir():
        if p.is_file() and p.stem.upper() == stem.upper() and p.suffix.lower() == ext.lower():
            return p
    return None


def session_files(data_root, session: str) -> dict[str, dict]:
    """{device: {"kind", "wav", "textgrid"}} for D1, H1.., R1 and every headset in A/ (e.g. "P010").

    "wav" or "textgrid" is None when that file is missing.
    """
    sdir = session_dir(data_root, session)
    adir = next((p for p in sdir.iterdir() if p.is_dir() and p.name.upper() == "A"), None)
    out = {}
    for folder, headset in ((sdir, False), (adir, True)):
        if folder is None:
            continue
        stems = sorted({p.stem.upper() for p in folder.iterdir()
                        if p.is_file() and p.suffix.lower() in (".wav", ".textgrid")})
        for stem in stems:
            if not headset and not DEVICE_RE.match(stem):
                continue
            out[stem] = {"kind": "headset" if headset else DEVICE_KIND[stem[0]],
                         "wav": find_file(folder, stem, ".wav"),
                         "textgrid": find_file(folder, stem, ".textgrid")}
    return out


def read_official_split(data_root=DATASET_ROOT) -> dict[str, str]:
    """split_tr56_dev7.lst -> {session: "train" or "dev"} (empty if the file is missing)."""
    path = Path(data_root) / "split_tr56_dev7.lst"
    if not path.is_file():
        return {}
    out, current = {}, None
    for line in read_text(path).splitlines():
        s = line.strip()
        if s.lower().startswith("train"):
            current = "train"
        elif s.lower().startswith("dev"):
            current = "dev"
        elif SESSION_RE.match(s) and current:
            out[s] = current
    return out


def read_text(path) -> str:
    """Read a text file of unknown encoding (UTF-8 / UTF-16, with or without BOM, or GB18030)."""
    raw = Path(path).read_bytes()
    if raw.startswith(codecs.BOM_UTF8):
        return raw[3:].decode("utf-8")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    if len(raw) >= 2 and raw[0] != 0 and raw[1] == 0:
        return raw.decode("utf-16-le")
    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


# ============================================================================ 3. TextGrid

# A TextGrid is a list of quoted strings, numbers and <exists> flags; the words in
# between ("xmin =", "intervals [3]:") only describe them, so they are skipped.
_TOKEN_RE = re.compile(
    r'"((?:[^"]|"")*)"'                                  # quoted string ("" = escaped quote)
    r'|(\[[^\]"\n]*\])'                                  # index such as [3] -> ignored
    r'|(<exists>|<absent>)'                              # flag
    r'|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)'      # number
)


def read_textgrid(path) -> dict:
    """Read a Praat TextGrid (long or short text format).

    Returns {"xmin": float, "xmax": float, "tiers": [(tier_name, [(start, end, text), ...]), ...]}.
    Only interval tiers are returned; every interval is kept, including empty ones.
    """
    tokens = []
    for m in _TOKEN_RE.finditer(read_text(path)):
        string, _index, flag, number = m.groups()
        if string is not None:
            tokens.append(string.replace('""', '"'))
        elif flag is not None:
            tokens.append(flag)
        elif number is not None:
            tokens.append(float(number))
    it = iter(tokens)
    if next(it, None) != "ooTextFile" or next(it, None) != "TextGrid":
        raise ValueError(f"{path}: not a text TextGrid")
    xmin, xmax = next(it), next(it)
    tiers = []
    if next(it) == "<exists>":
        for _ in range(int(next(it))):
            cls, name, _t0, _t1, n = next(it), next(it), next(it), next(it), int(next(it))
            if cls == "IntervalTier":
                tiers.append((name, [(next(it), next(it), next(it)) for _ in range(n)]))
            else:                                # point tier: (time, mark) pairs, skipped
                for _ in range(2 * n):
                    next(it)
    return {"xmin": xmin, "xmax": xmax, "tiers": tiers}


# ============================================================================ 4. speakers

def speaker_aliases(data_root, session: str) -> dict[str, str]:
    """Tier-name fixes learned from the headset TextGrids.

    A/<speaker>.TextGrid has one tier for its wearer. If that tier's name differs from
    the file name (file P019, tier "P09"), the tier name is mapped to the file's ID.
    """
    aliases = {}
    for device, f in session_files(data_root, session).items():
        if f["kind"] == "headset" and f["textgrid"] is not None:
            tiers = read_textgrid(f["textgrid"])["tiers"]
            if len(tiers) == 1 and tiers[0][0].strip() != device:
                aliases[tiers[0][0].strip()] = device
    return aliases


def is_speech(text: str) -> bool:
    """Convention: any interval with non-empty text is speech (including '*' = unintelligible)."""
    return bool(text.strip())


def speaker_intervals(tg: dict, aliases: dict | None = None, end: float | None = None) -> dict:
    """{speaker: merged speech intervals} from one device's TextGrid, cut at `end` (default: its xmax)."""
    end = tg["xmax"] if end is None else end
    out: dict[str, list] = {}
    for name, intervals in tg["tiers"]:
        speaker = (aliases or {}).get(name.strip(), name.strip())
        out.setdefault(speaker, []).extend((s, min(e, end)) for s, e, text in intervals
                                           if is_speech(text) and min(e, end) > s)
    return {spk: merge(ivs) for spk, ivs in sorted(out.items()) if ivs}


# ============================================================================ 5. intervals

def merge(intervals) -> list[tuple[float, float]]:
    """Sort intervals and join the ones that overlap or touch."""
    out: list[tuple[float, float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if out and s <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def total(intervals) -> float:
    return float(sum(e - s for s, e in intervals))


def union(spk_intervals: dict) -> list[tuple[float, float]]:
    """Speech of all speakers together, names removed: the oracle-VAD replica."""
    return merge(iv for ivs in spk_intervals.values() for iv in ivs)


def gaps(intervals, start: float, end: float) -> list[tuple[float, float]]:
    """The parts of [start, end] not covered by the intervals."""
    out, cur = [], start
    for s, e in merge(intervals):
        if s > cur:
            out.append((cur, min(s, end)))
        cur = max(cur, e)
        if cur >= end:
            break
    if cur < end:
        out.append((cur, end))
    return [(s, e) for s, e in out if e > s]


def inside(points, intervals) -> np.ndarray:
    """Boolean mask: which points lie inside the merged intervals."""
    points = np.asarray(points, dtype=float)
    mask = np.zeros(points.shape, dtype=bool)
    if len(intervals) == 0:
        return mask
    arr = np.asarray(intervals, dtype=float)
    idx = np.searchsorted(arr[:, 0], points, side="right") - 1
    ok = idx >= 0
    mask[ok] = points[ok] < arr[idx[ok], 1]
    return mask


def count_profile(spk_intervals: dict) -> tuple[np.ndarray, np.ndarray]:
    """How many speakers talk at once: counts[i] speakers on [bounds[i], bounds[i+1])."""
    times, steps = [], []
    for ivs in spk_intervals.values():
        for s, e in ivs:
            times += [s, e]
            steps += [1, -1]
    if not times:
        return np.zeros(0), np.zeros(0, dtype=int)
    bounds, inv = np.unique(np.asarray(times), return_inverse=True)
    step = np.zeros(len(bounds), dtype=int)
    np.add.at(step, inv, steps)
    return bounds, np.cumsum(step)[:-1]


def overlap_stats(spk_intervals: dict) -> dict:
    """Seconds of speech (anyone talking), speaker time (summed per speaker) and overlap."""
    bounds, counts = count_profile(spk_intervals)
    d = np.diff(bounds)
    if d.size == 0:
        return {"speech_s": 0.0, "speaker_time_s": 0.0, "overlap_s": 0.0, "overlap_excess_s": 0.0,
                "max_simultaneous": 0}
    return {"speech_s": float(d[counts >= 1].sum()),
            "speaker_time_s": float((d * counts).sum()),
            "overlap_s": float(d[counts >= 2].sum()),
            # speaker time that a system giving one label at a time must miss
            "overlap_excess_s": float((d * np.maximum(counts - 1, 0)).sum()),
            "max_simultaneous": int(counts.max())}


# ============================================================================ 6. formats

def recording_id(session: str, device: str) -> str:
    """File ID used inside RTTM/UEM files, e.g. '20260911-1_D1'."""
    return f"{session}_{device}"


def write_rttm(path, file_id: str, spk_intervals: dict, append: bool = False) -> int:
    """SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>, sorted by start."""
    turns = sorted((s, e, spk) for spk, ivs in spk_intervals.items() for s, e in ivs)
    with Path(path).open("a" if append else "w", encoding="utf-8", newline="\n") as f:
        for s, e, spk in turns:
            f.write(f"SPEAKER {file_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    return len(turns)


def read_rttm(path) -> dict[str, dict[str, list]]:
    """-> {file_id: {speaker: merged intervals}}."""
    out: dict[str, dict[str, list]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            start, dur = float(p[3]), float(p[4])
            out.setdefault(p[1], {}).setdefault(p[7], []).append((start, start + dur))
    return {fid: {spk: merge(ivs) for spk, ivs in spks.items()} for fid, spks in out.items()}


def write_lab(path, intervals) -> None:
    """One 'start<TAB>end<TAB>speech' line per region (seconds)."""
    Path(path).write_text("".join(f"{s:.3f}\t{e:.3f}\tspeech\n" for s, e in intervals), encoding="utf-8")


def read_lab(path) -> list[tuple[float, float]]:
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return merge((float(r[0]), float(r[1])) for r in rows if len(r) >= 2)


def write_uem(path, file_id: str, start: float, end: float, append: bool = False) -> None:
    """Scored region of a file: '<file> 1 <start> <end>'."""
    with Path(path).open("a" if append else "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{file_id} 1 {start:.3f} {end:.3f}\n")


def read_uem(path) -> dict[str, tuple[float, float]]:
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return {r[0]: (float(r[2]), float(r[3])) for r in rows if len(r) >= 4}


# ============================================================================ 7. DER

def der(ref: dict, hyp: dict, uem: tuple[float, float] | None = None, collar: float = 0.0) -> dict:
    """Diarization error rate of one recording (NIST md-eval method, overlap scored).

    ref, hyp: {speaker: [(start, end), ...]}. Steps:
      1. cut the timeline wherever any speaker starts or stops, so who-is-active is
         constant inside each piece;
      2. ignore pieces outside the UEM and within +-collar s of a reference boundary;
      3. pair hypothesis and reference speakers one-to-one so that paired speakers
         share the most time (Hungarian algorithm);
      4. per piece of length d with N_ref reference and N_hyp hypothesis speakers,
         N_ok of them correctly paired:
            missed  += d * max(0, N_ref - N_hyp)
            false   += d * max(0, N_hyp - N_ref)
            confused += d * (min(N_ref, N_hyp) - N_ok)
            total   += d * N_ref     (two people talking for 1 s = 2 s of reference time)
    Returns seconds (total_s, miss_s, fa_s, conf_s); use der_percent() for percentages.
    """
    from scipy.optimize import linear_sum_assignment

    ref = {k: merge(v) for k, v in ref.items() if v}
    hyp = {k: merge(v) for k, v in hyp.items() if v}
    everything = [iv for d in (ref, hyp) for ivs in d.values() for iv in ivs]
    if uem is None:
        if not everything:
            return {"total_s": 0.0, "miss_s": 0.0, "fa_s": 0.0, "conf_s": 0.0}
        uem = (min(s for s, _ in everything), max(e for _, e in everything))
    u0, u1 = uem
    no_score = merge((b - collar, b + collar) for ivs in ref.values() for iv in ivs for b in iv) if collar > 0 else []
    scored = gaps(no_score, u0, u1)

    cuts = {u0, u1} | {b for s, e in everything + scored for b in (s, e)}
    t = np.array(sorted(c for c in cuts if u0 <= c <= u1))
    if len(t) < 2:
        return {"total_s": 0.0, "miss_s": 0.0, "fa_s": 0.0, "conf_s": 0.0}
    mid = 0.5 * (t[:-1] + t[1:])
    w = np.diff(t) * inside(mid, scored)

    ref_names, hyp_names = sorted(ref), sorted(hyp)
    R = np.array([inside(mid, ref[k]) for k in ref_names], dtype=float).reshape(len(ref_names), len(mid))
    H = np.array([inside(mid, hyp[k]) for k in hyp_names], dtype=float).reshape(len(hyp_names), len(mid))
    n_ref, n_hyp = R.sum(axis=0), H.sum(axis=0)
    n_ok = np.zeros_like(w)
    if ref_names and hyp_names:
        shared = (R * w) @ H.T                       # seconds each (ref, hyp) pair is active together
        for r, h in zip(*linear_sum_assignment(shared, maximize=True)):
            n_ok += R[r] * H[h]
    return {"total_s": float((w * n_ref).sum()),
            "miss_s": float((w * np.maximum(n_ref - n_hyp, 0)).sum()),
            "fa_s": float((w * np.maximum(n_hyp - n_ref, 0)).sum()),
            "conf_s": float((w * (np.minimum(n_ref, n_hyp) - n_ok)).sum())}


def der_percent(res: dict) -> dict:
    """DER and its parts as % of reference speaker time (works on summed results too)."""
    tot = res["total_s"]
    pct = (lambda x: 100.0 * x / tot) if tot > 0 else (lambda x: float("nan"))
    return {"DER": pct(res["miss_s"] + res["fa_s"] + res["conf_s"]), "miss": pct(res["miss_s"]),
            "FA": pct(res["fa_s"]), "confusion": pct(res["conf_s"])}


# ============================================================================ 8. envelopes

def power_envelope(wav, frame_s: float = 0.1, max_s: float | None = None) -> np.ndarray:
    """Mean square of consecutive frames of a WAV (first channel), i.e. its energy over time.

    Frame k covers [k*frame_s, (k+1)*frame_s). max_s reads only the first max_s seconds.
    """
    import soundfile as sf

    info = sf.info(str(wav))
    stop = None if max_s is None else int(max_s * info.samplerate)
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True, stop=stop)
    x = x[:, 0]
    n = int(frame_s * sr)
    m = len(x) // n
    return (x[: m * n].reshape(m, n).astype(np.float64) ** 2).mean(axis=1)


def to_db(power) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-20))


def best_lag(a, b, frame_s: float, max_lag_s: float, exclude_s: float = 2.0) -> tuple[float, float, float]:
    """Time shift that best lines up two equally sampled signals (cross-correlation via FFT).

    Returns (lag_s, corr, peak_ratio):
      lag_s      > 0 means b's events happen lag_s seconds LATER than a's;
      corr       normalised correlation at that lag (1 = identical shape);
      peak_ratio best peak / best other peak at least exclude_s away (how unambiguous it is).
    Only lags within +-max_lag_s are searched; both signals are cut to the shorter length.
    """
    n0 = min(len(a), len(b))
    a = np.asarray(a[:n0], dtype=float) - np.mean(a[:n0])
    b = np.asarray(b[:n0], dtype=float) - np.mean(b[:n0])
    norm = np.sqrt((a * a).sum() * (b * b).sum())
    if n0 < 2 or norm == 0:
        return 0.0, float("nan"), float("nan")
    nfft = 1 << (2 * n0 - 2).bit_length()
    cc = np.fft.irfft(np.fft.rfft(b, nfft) * np.conj(np.fft.rfft(a, nfft)), nfft)
    k = min(int(max_lag_s / frame_s), n0 - 1)
    lags = np.r_[0:k + 1, -k:0]
    vals = np.r_[cc[: k + 1], cc[len(cc) - k:] if k else []] / norm
    i = int(np.argmax(vals))
    far = np.abs(lags - lags[i]) > exclude_s / frame_s
    second = vals[far].max() if far.any() else float("nan")
    ratio = float(vals[i] / second) if far.any() and second > 0 else float("nan")
    return float(lags[i] * frame_s), float(vals[i]), ratio
