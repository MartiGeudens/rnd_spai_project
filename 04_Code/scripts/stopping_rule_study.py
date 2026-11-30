"""Offline study of stopping rules for the speaker clustering, from the saved merge histories.

The clustering merges the seed pieces (pieces of at least 2 s) one pair at a time and saves every merge
with its score (recording_ahc_history.csv). A stopping rule decides after how many merges to stop, which
is the number of speakers K. This script replays the saved histories (no audio, no new scores) and asks
for several rules: how many speakers would the rule give, and how good is the labelling of the seed
pieces with that many speakers?

Rules (merge scores are CLR values, as saved):
  raw         stop before the first merge whose score is below t (the clustering's own cut(); t = 0 now)
  z           the same with a threshold set per recording: mu + c * sigma, where mu and sigma are the
              mean and spread of the score over all pairs of seed pieces of that recording
  gap         stop at the K (2..10) just before the largest drop between two successive merge scores
  raw+size,   a threshold rule, then only clusters with at least m s of seed speech count as speakers;
  z+size      the seeds of smaller clusters go to the large cluster they are most similar to
                  (highest mean pair score)
Reference rows: K = 2 (the current lower limit, which every run hits) and K = the reference count.

Seed DER: DER of the seed labels on the solo seed pieces only, against the reference cut to the same
stretches. It stands in for the final labelling, in which the shorter pieces are added afterwards.

Parameters are chosen on the tune sessions only (both tracks together): smallest mean speaker-count
error |K - K_ref|, then lowest pooled seed DER. The hold-out sessions are reported with those parameters.

Writes results/stopping_rule_study.md (a hand-written "## Observations" section is kept on rebuild),
results/stopping_rule_study.csv and results/figures/stopping_rule_merge_scores.png.

Usage (from the Code folder):
    python scripts/stopping_rule_study.py
    python scripts/stopping_rule_study.py --variants V2 V3
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from ahc_clustering import cut, labels_at  # noqa: E402
from src.analysis_utils import der, merge, setup_console  # noqa: E402
from src.config import HOLDOUT_SESSIONS, OUTPUTS_DIR, RESULTS_DIR, TRACK_DEVICES, TUNE_SESSIONS  # noqa: E402
from src.evaluation import load_reference  # noqa: E402

PIPELINE_DIR = OUTPUTS_DIR / "pipeline"
OUT_MD = RESULTS_DIR / "stopping_rule_study.md"
OUT_CSV = RESULTS_DIR / "stopping_rule_study.csv"
OUT_FIG = RESULTS_DIR / "figures" / "stopping_rule_merge_scores.png"
SESSIONS = list(TUNE_SESSIONS) + list(HOLDOUT_SESSIONS)
K_CAP = 10                                              # rules may return 1..K_CAP speakers
RAW_GRID = np.round(np.arange(-0.2, 1.0001, 0.025), 3) + 0.0     # + 0.0 turns -0.0 into 0.0
Z_GRID = np.round(np.arange(-1.0, 3.0001, 0.1), 2) + 0.0
SIZE_GRID = (5.0, 10.0, 20.0, 30.0, 60.0)               # minimum seed seconds of a speaker cluster
OBSERVATIONS = "## Observations"
FIG_COLORS = {"series": "#257de0", "text": "#191919", "text2": "#666666", "grid": "#e6e6e6", "ref": "#666666"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pipeline-dir", type=Path, default=PIPELINE_DIR)
    p.add_argument("--variants", nargs="+", default=["V0", "V2", "V3"],
                   help="B2 variant folders (V4 has the same merges as V2)")
    p.add_argument("--figure-variant", default="V2", help="variant whose merge scores are plotted")
    p.add_argument("--out-md", type=Path, default=OUT_MD)
    p.add_argument("--out-csv", type=Path, default=OUT_CSV)
    p.add_argument("--out-fig", type=Path, default=OUT_FIG)
    return p.parse_args()


def group_of(session: str) -> str:
    return "tune" if session in TUNE_SESSIONS else "holdout"


def relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT).as_posix()
    except ValueError:
        return Path(path).name


def intersect(a, b) -> list[tuple[float, float]]:
    """Parts of the intervals in a that lie inside the intervals in b."""
    a, b = merge(a), merge(b)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


# ============================================================================ one recording, one variant

class Recording:
    """Saved merge history, seeds and seed-pair scores of one recording and variant."""

    def __init__(self, vdir: Path, session: str, track: str, ref: dict):
        self.session, self.track, self.variant = session, track, vdir.name
        self.history = pd.read_csv(vdir / "recording_ahc_history.csv")
        ahc = pd.read_csv(vdir / "recording_ahc_pieces.csv")
        seeds = ahc[ahc["role"] == "seed"].sort_values("seed_index")
        self.n = len(seeds)
        if self.n != len(self.history) + 1:
            raise ValueError(f"{vdir}: {self.n} seeds but {len(self.history)} merges")
        ids = seeds["piece_id"].to_numpy()
        clr = pd.read_csv(vdir / "recording_clr.csv", index_col=0).reindex(index=ids, columns=ids)
        c = clr.to_numpy(dtype=float)
        self.pair = np.where(np.isnan(c), c.T, c)                       # seed x seed scores
        iu = np.triu_indices(self.n, k=1)
        vals = self.pair[iu]
        vals = vals[np.isfinite(vals)]
        self.mu, self.sigma = float(vals.mean()), float(vals.std())
        self.seconds = (seeds["end_s"] - seeds["start_s"]).to_numpy(dtype=float)
        self.solo = (seeds["kind"] == "solo").to_numpy()
        self.solo_iv = list(zip(seeds["start_s"][self.solo], seeds["end_s"][self.solo]))
        self.ref = ref
        self.k_ref = len(ref)
        cover = merge(self.solo_iv)
        self.ref_in = {k: intersect(v, cover) for k, v in ref.items()}
        self.scores = self.history["clr"].to_numpy(dtype=float)        # merge i: n - i -> n - i - 1 clusters
        self._der_cache: dict[tuple, dict] = {}

    def score_at(self, k: int) -> float:
        """Score of the merge that takes k clusters to k - 1."""
        return float(self.scores[self.n - k]) if 2 <= k <= self.n else float("nan")

    def labels(self, k: int) -> np.ndarray:
        return labels_at(self.history, self.n, max(1, min(k, self.n)))

    def seed_der(self, labels: np.ndarray) -> dict:
        key = tuple(labels[self.solo])
        if key not in self._der_cache:
            hyp: dict[int, list] = {}
            for (s, e), lab in zip(self.solo_iv, labels[self.solo]):
                hyp.setdefault(int(lab), []).append((s, e))
            self._der_cache[key] = der(self.ref_in, hyp)
        return self._der_cache[key]

    def size_filtered(self, k0: int, min_s: float) -> np.ndarray:
        """Labels at k0 clusters, with clusters under min_s seconds of seed speech folded into large ones."""
        lab = self.labels(k0)
        sizes = {c: self.seconds[lab == c].sum() for c in np.unique(lab)}
        big = [c for c, s in sizes.items() if s >= min_s] or [max(sizes, key=sizes.get)]
        out = lab.copy()
        for c in sizes:
            if c in big:
                continue
            members = lab == c
            sims = [np.nanmean(self.pair[np.ix_(members, lab == b)]) for b in big]
            out[members] = big[int(np.nanargmax(sims))] if np.isfinite(sims).any() else big[0]
        _, out = np.unique(out, return_inverse=True)
        return out


def evaluate(rec: Recording) -> list[dict]:
    """One row per rule and parameter: K and the seed DER at that K."""
    rows = []

    def add(rule: str, param, labels: np.ndarray):
        d = rec.seed_der(labels)
        rows.append({"session": rec.session, "track": rec.track, "group": group_of(rec.session),
                     "variant": rec.variant, "rule": rule, "param": param, "k": int(len(np.unique(labels))),
                     "k_ref": rec.k_ref, "abs_err": abs(int(len(np.unique(labels))) - rec.k_ref),
                     "seed_total_s": d["total_s"], "seed_err_s": d["miss_s"] + d["fa_s"] + d["conf_s"],
                     "seed_conf_s": d["conf_s"]})

    add("K = 2", "", rec.labels(2))
    add("reference K", "", rec.labels(rec.k_ref))
    for t in RAW_GRID:
        add("raw", float(t), rec.labels(cut(rec.history, float(t), 1, K_CAP, n_items=rec.n)))
    for c in Z_GRID:
        add("z", float(c), rec.labels(cut(rec.history, rec.mu + float(c) * rec.sigma, 1, K_CAP, n_items=rec.n)))
    ks = [k for k in range(2, min(K_CAP, rec.n - 1) + 1)]
    if ks:
        drops = [rec.score_at(k + 1) - rec.score_at(k) for k in ks]
        add("gap", "", rec.labels(ks[int(np.nanargmax(drops))]))
    for m in SIZE_GRID:
        for t in RAW_GRID:
            k0 = cut(rec.history, float(t), 1, rec.n, n_items=rec.n)
            add("raw+size", f"t={float(t):g}, m={m:g}", rec.size_filtered(k0, m))
        for c in Z_GRID:
            k0 = cut(rec.history, rec.mu + float(c) * rec.sigma, 1, rec.n, n_items=rec.n)
            add("z+size", f"c={float(c):g}, m={m:g}", rec.size_filtered(k0, m))
    return rows


# ============================================================================ selection and report

def pooled(g: pd.DataFrame) -> dict:
    tot = g["seed_total_s"].sum()
    return {"recordings": len(g), "mean_abs_err": g["abs_err"].mean(),
            "seed_der": 100 * g["seed_err_s"].sum() / tot if tot else float("nan"),
            "seed_conf": 100 * g["seed_conf_s"].sum() / tot if tot else float("nan")}


def choose(df: pd.DataFrame) -> pd.DataFrame:
    """Per variant and rule: the parameter with the smallest mean |K - K_ref| on the tune sessions, then
    the lowest pooled seed DER there."""
    out = []
    tune = df[df["group"] == "tune"]
    for (variant, rule), g in tune.groupby(["variant", "rule"], sort=False):
        best = None
        for param, gp in g.groupby("param", sort=False):
            p = pooled(gp)
            key = (round(p["mean_abs_err"], 6), p["seed_der"])
            if best is None or key < best[0]:
                best = (key, param)
        out.append({"variant": variant, "rule": rule, "param": best[1]})
    return pd.DataFrame(out)


def fmt(x, digits=1) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{digits}f}"


def table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


RULE_ORDER = ["K = 2", "raw", "z", "gap", "raw+size", "z+size", "reference K"]


def param_text(rule: str, param) -> str:
    if rule == "raw":
        return f"t = {float(param):g}"
    if rule == "z":
        return f"c = {float(param):g}"
    return str(param) if param != "" else "–"


def summary_section(df: pd.DataFrame, chosen: pd.DataFrame) -> str:
    sel = df.merge(chosen, on=["variant", "rule", "param"])
    rows = []
    for variant in sorted(sel["variant"].unique()):
        for rule in RULE_ORDER:
            g = sel[(sel["variant"] == variant) & (sel["rule"] == rule)]
            if g.empty:
                continue
            param = g["param"].iloc[0]
            cells = [variant, rule, param_text(rule, param)]
            for group in ("tune", "holdout"):
                gg = g[g["group"] == group]
                p = pooled(gg)
                ks = ",".join(str(k) for k in gg.sort_values(["track", "session"])["k"])
                cells += [ks, fmt(p["mean_abs_err"], 2), fmt(p["seed_der"]), fmt(p["seed_conf"])]
            rows.append(cells)
    return "\n".join([
        "## Results: chosen parameter per rule, tune and hold-out", "",
        "Parameters chosen on the tune sessions (D1 and R1 together). Speakers: K per recording, D1 then R1, "
        "sessions in the order " + ", ".join(TUNE_SESSIONS) + " (tune) and " + ", ".join(HOLDOUT_SESSIONS)
        + " (hold-out). Reference counts: tune 4,4,4,8 (each track), hold-out 4,4,7.", "",
        table(["Variant", "Rule", "Parameter", "Tune: speakers", "Tune: mean abs. error", "Tune: seed DER %",
               "Tune: confusion %", "Hold-out: speakers", "Hold-out: mean abs. error", "Hold-out: seed DER %",
               "Hold-out: confusion %"], rows)])


def recording_section(df: pd.DataFrame, chosen: pd.DataFrame, variant: str) -> str:
    sel = df.merge(chosen, on=["variant", "rule", "param"])
    sel = sel[sel["variant"] == variant]
    rules = [r for r in RULE_ORDER if r in set(sel["rule"])]
    rows = []
    for session in SESSIONS:
        for track in TRACK_DEVICES:
            g = sel[(sel["session"] == session) & (sel["track"] == track)].set_index("rule")
            if g.empty:
                continue
            cells = [session, track, int(g["k_ref"].iloc[0])]
            for r in rules:
                x = g.loc[r]
                cells.append(f"{int(x['k'])} ({fmt(100 * x['seed_err_s'] / x['seed_total_s'])})")
            rows.append(cells)
    return "\n".join([f"### {variant}", "", table(["Session", "Track", "Reference K"] + rules, rows)])


def merge_score_figure(recs: dict, variant: str, out: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:                      # the figure is a convenience only
        print(f"figure skipped: {exc}")
        return False
    col = FIG_COLORS
    fig, axes = plt.subplots(len(TRACK_DEVICES), len(SESSIONS), figsize=(18, 5.6), squeeze=False)
    for j, session in enumerate(SESSIONS):
        for i, track in enumerate(TRACK_DEVICES):
            ax = axes[i, j]
            rec = recs.get((session, track, variant))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(col["grid"])
            ax.tick_params(colors=col["text2"], labelsize=7)
            ax.grid(axis="y", color=col["grid"], lw=0.8)
            ax.set_axisbelow(True)
            if rec is None:
                ax.set_axis_off()
                continue
            ks = np.arange(2, min(12, rec.n) + 1)
            ax.plot(ks, [rec.score_at(k) for k in ks], color=col["series"], lw=1.6, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=3)
            ax.axhline(0.0, color=col["text2"], lw=0.8, zorder=2)
            ax.axvline(rec.k_ref, color=col["ref"], lw=1.0, ls="--", zorder=1)
            right = rec.k_ref > ks[0] + 0.6 * (ks[-1] - ks[0])       # label left of the line near the edge
            ax.annotate(f"reference K = {rec.k_ref}", xy=(rec.k_ref, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(-3 if right else 3, -2), textcoords="offset points", fontsize=7,
                        color=col["text2"], va="top", ha="right" if right else "left")
            ax.set_xticks(ks[::2])
            ax.set_title(f"{session} {track} ({group_of(session).replace('holdout', 'hold-out')})",
                         fontsize=8, color=col["text"])
            if j == 0:
                ax.set_ylabel("merge score (CLR)", fontsize=8, color=col["text2"])
            if i == len(TRACK_DEVICES) - 1:
                ax.set_xlabel("K before the merge", fontsize=8, color=col["text2"])
    fig.suptitle(f"Score of the merge from K to K-1 clusters ({variant}); stopping before a merge leaves K speakers",
                 fontsize=10, color=col["text"])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return True


def build_report(df, chosen, recs, args, figure_ok: bool) -> None:
    observations = f"{OBSERVATIONS}\n\n(added after review)\n"
    if args.out_md.is_file():
        old = args.out_md.read_text(encoding="utf-8")
        if OBSERVATIONS in old:
            observations = old[old.index(OBSERVATIONS):]
    fig_link = Path("figures") / args.out_fig.name if args.out_fig.parent == args.out_md.parent / "figures" \
        else relative(args.out_fig)
    parts = [
        "# Stopping rule study (offline, from saved merge histories)", "",
        f"Generated {datetime.now().isoformat(timespec='minutes')} by `scripts/stopping_rule_study.py` from the "
        f"saved outputs in `{relative(args.pipeline_dir)}` (variants {', '.join(sorted(df['variant'].unique()))}; "
        "V4 has the same merges as V2).", "",
        "## Method", "",
        "- The clustering merges the **seed pieces** (solo pieces of at least 2 s, and in stream mode \"cluster\" "
        "also separated streams of at least 2 s) one pair at a time. A stopping rule decides how many speakers K "
        "remain. The saved merge histories are replayed with the clustering's own `cut()` and `labels_at()`; "
        "no score is computed again.",
        "- **Rules.** *raw*: stop before the first merge scoring below t (now t = 0). *z*: the same with t = "
        "mu + c·sigma per recording (mean and spread of the score over all seed pairs of the recording). *gap*: "
        "stop just before the largest drop between two successive merge scores (K from 2 to 10). *+size*: after a "
        "threshold cut, only clusters with at least m seconds of seed speech count as speakers; the seeds of "
        "smaller clusters go to the most similar large cluster. *K = 2* and *reference K* are shown for "
        f"comparison. Rules return 1 to {K_CAP} speakers.",
        "- **Seed DER**: DER of the seed labels on the solo seed pieces only (reference cut to the same "
        "stretches). The final labelling adds the shorter pieces afterwards, so this is a stand-in.",
        "- **Choice of parameters**: on the tune sessions only, D1 and R1 together: smallest mean |K − K_ref|, "
        "then lowest seed DER. The hold-out sessions are reported with the same parameters.", "",
    ]
    if figure_ok:
        parts += ["## Merge scores near the reference speaker count", "",
                  f"![merge scores]({Path(fig_link).as_posix()})", ""]
    parts += [summary_section(df, chosen), "", "## Per recording: speakers (seed DER %) per rule", ""]
    for variant in sorted(df["variant"].unique()):
        parts += [recording_section(df, chosen, variant), ""]
    parts += [observations.rstrip() + "\n"]
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(parts), encoding="utf-8")


# ============================================================================ main

def main():
    setup_console()
    args = parse_args()
    rows, recs = [], {}
    for session in SESSIONS:
        for track in TRACK_DEVICES:
            ref = {k: merge(v) for k, v in load_reference(track, session).items() if v}
            for variant in args.variants:
                vdir = args.pipeline_dir / session / track / "b2" / variant
                if not (vdir / "recording_ahc_history.csv").is_file():
                    print(f"{session} {track} {variant}: no saved merge history, skipped")
                    continue
                rec = Recording(vdir, session, track, ref)
                recs[(session, track, variant)] = rec
                r = evaluate(rec)
                rows += r
                print(f"{session} {track} {variant}: {rec.n} seeds, reference K {rec.k_ref}, "
                      f"pair score mean {rec.mu:.3f} spread {rec.sigma:.3f}", flush=True)
    if not rows:
        raise SystemExit("No saved merge histories found.")
    df = pd.DataFrame(rows)
    df["seed_der"] = 100 * df["seed_err_s"] / df["seed_total_s"]
    df["seed_confusion"] = 100 * df["seed_conf_s"] / df["seed_total_s"]
    chosen = choose(df)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False, float_format="%.4f")
    figure_ok = merge_score_figure(recs, args.figure_variant, args.out_fig)
    build_report(df, chosen, recs, args, figure_ok)
    print(f"\n{len(df)} rows: {relative(args.out_csv)}, {relative(args.out_md)}"
          + (f", {relative(args.out_fig)}" if figure_ok else ""))


if __name__ == "__main__":
    main()
