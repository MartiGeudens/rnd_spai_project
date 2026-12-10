"""Partial DER against the oracle-VAD rows, for recordings whose reference is hidden (the evaluation set).

The evaluation oracle VAD is a table of speech turns with the names removed (one row per turn, rows overlap
where people talk at the same time). The number of rows active at a moment is the number of reference
speakers N_ref at that moment. DER per piece of the timeline (analysis_utils.der, NIST md-eval method) is

    missed   += d * max(0, N_ref - N_hyp)
    false    += d * max(0, N_hyp - N_ref)
    confused += d * (min(N_ref, N_hyp) - N_ok)

Missed speech and false alarm need only N_ref, so they are EXACT from the VAD rows. Confusion needs to know
who is who (N_ok), so only a LOWER BOUND is possible: inside a stretch where exactly one row is active, that
row is one speaker's turn, and at most one system label can be that speaker; all labelled time of the other
labels inside the row's single-speaker stretches is certainly confusion. Summed over rows.

So a recording's DER lies between (miss + false alarm + confusion lower bound) and the full DER from the
organisers' scoring.

The exact values assume that the VAD rows are the reference turns (same annotation). On the development set,
where the reference is known, check_against_reference() compares them with the real scorer.

All numbers are seconds; percent() divides by the reference speaker time (two people talking for 1 s = 2 s).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .analysis_utils import der, inside, is_speech, merge, read_textgrid


def rows_as_reference(rows) -> dict:
    """Each VAD row as its own anonymous 'speaker': the count of active speakers is then exact."""
    return {f"row{i:05d}": [(float(s), float(e))] for i, (s, e) in enumerate(rows) if e > s}


def tsv_rows(path, session: str, end: float | None = None) -> list[tuple[float, float]]:
    """Rows of one session from the evaluation oracle-VAD table (session_id, start_s, end_s)."""
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["session_id"].strip() == session:
                s, e = float(r["start_s"]), float(r["end_s"])
                if end is not None:
                    e = min(e, end)
                if e > s:
                    rows.append((s, e))
    return sorted(rows)


def textgrid_rows(path, end: float | None = None) -> list[tuple[float, float]]:
    """Development-set replica of the evaluation table: every speech interval of every tier, names removed,
    not merged (as the evaluation table lists turns)."""
    tg = read_textgrid(path)
    end = tg["xmax"] if end is None else end
    return sorted((float(s), min(float(e), end)) for _, ivs in tg["tiers"] for s, e, text in ivs
                  if is_speech(text) and min(float(e), end) > float(s))


def _pieces(rows, hyp: dict, uem):
    """Timeline cut at every boundary inside the UEM: piece mid points, lengths, row and label activity."""
    u0, u1 = uem
    cuts = {u0, u1} | {b for s, e in rows for b in (s, e)} | {b for ivs in hyp.values() for s, e in ivs
                                                             for b in (s, e)}
    t = np.array(sorted(c for c in cuts if u0 <= c <= u1))
    if len(t) < 2:
        return None
    mid = 0.5 * (t[:-1] + t[1:])
    w = np.diff(t)
    R = np.array([(mid >= s) & (mid < e) for s, e in rows], dtype=bool).reshape(len(rows), len(mid))
    labels = sorted(hyp)
    H = np.array([inside(mid, hyp[k]) for k in labels], dtype=bool).reshape(len(labels), len(mid))
    return w, R, H


def confusion_lower_bound(rows, hyp: dict, uem) -> float:
    """Seconds of confusion that are certain: per row, inside the stretches where only that row is active and
    some label is active, all labelled time minus the time of the row's most frequent label."""
    hyp = {k: merge(v) for k, v in hyp.items() if v}
    if not rows or not hyp:
        return 0.0
    parts = _pieces(rows, hyp, uem)
    if parts is None:
        return 0.0
    w, R, H = parts
    solo = (R.sum(axis=0) == 1) & H.any(axis=0)
    if not solo.any():
        return 0.0
    owner = R[:, solo].argmax(axis=0)                       # the one active row of each solo piece
    ws, Hs = w[solo], H[:, solo]
    labelled = np.zeros(len(rows))                          # per row: time with at least one label
    np.add.at(labelled, owner, ws)
    per_label = np.zeros((len(rows), H.shape[0]))           # per row and label: time of that label
    for j in range(H.shape[0]):
        np.add.at(per_label[:, j], owner, ws * Hs[j])
    return float((labelled - per_label.max(axis=1)).sum())


def partial_scores(rows, hyp: dict, uem) -> dict:
    """Seconds: total (reference speaker time), miss and false alarm (exact), confusion lower bound, plus
    descriptive numbers (labels, speech, overlap, two-label time)."""
    hyp = {k: merge(v) for k, v in hyp.items() if v}
    res = der(rows_as_reference(rows), hyp, uem=uem)          # confusion from this call is meaningless
    out = {"total_s": res["total_s"], "miss_s": res["miss_s"], "fa_s": res["fa_s"],
           "conf_lb_s": confusion_lower_bound(rows, hyp, uem) if hyp else 0.0, "n_labels": len(hyp)}
    parts = _pieces(rows, hyp, uem)
    if parts is not None:
        w, R, H = parts
        n_ref, n_hyp = R.sum(axis=0), H.sum(axis=0)
        out.update(speech_s=float(w[n_ref >= 1].sum()), overlap_s=float(w[n_ref >= 2].sum()),
                   labelled_s=float(w[n_hyp >= 1].sum()), two_labels_s=float(w[n_hyp >= 2].sum()),
                   overlap_two_labels_s=float(w[(n_ref >= 2) & (n_hyp >= 2)].sum()))
    return out


def percent(res: dict) -> dict:
    """Percent of the reference speaker time: miss, false alarm, confusion lower bound and their sum."""
    total = res["total_s"] or float("nan")
    p = {f"{k}_pct": 100 * res[k] / total for k in ("miss_s", "fa_s", "conf_lb_s")}
    p["der_lb_pct"] = p["miss_s_pct"] + p["fa_s_pct"] + p["conf_lb_s_pct"]
    return {k.replace("_s_pct", "_pct"): v for k, v in p.items()}


def check_against_reference(rows, ref: dict, hyp: dict, uem) -> dict:
    """Development set: partial scores from the VAD rows next to the real scorer's (reference with names).
    Miss and false alarm must agree; the confusion bound must not exceed the real confusion."""
    part = partial_scores(rows, hyp, uem)
    real = der(ref, hyp, uem=uem)
    return {"total_s": real["total_s"], "total_rows_s": part["total_s"],
            "miss_s": real["miss_s"], "miss_rows_s": part["miss_s"],
            "fa_s": real["fa_s"], "fa_rows_s": part["fa_s"],
            "conf_s": real["conf_s"], "conf_lb_s": part["conf_lb_s"]}
