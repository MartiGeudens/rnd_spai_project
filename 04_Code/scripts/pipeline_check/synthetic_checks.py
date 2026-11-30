"""Checks of the speaker-clustering code on made-up data (no dataset needed, a few seconds).

What is checked (PASS / FAIL per line):
  1. BIC windows and pieces on the 6 s example (voice A until 4.2 s, then B):
     7 windows, one boundary at the pair (w5, w6), pieces 0-4.125 s (412 frames) and 4.125-6.0 s (188 frames)
     with frame centres at (i + 0.5) * 10 ms; 413 / 187 frames with centres at i * 10 ms.
  2. A stronger voice difference: peak-only still gives 2 pieces; every-pair gives more (shown, not judged).
  3. Edge cases: 0.3 s segment -> "short"; 1.0 s -> 1 window, 1 piece; 2.0 s -> end-aligned windows
     with the split at 1.0 s; one voice for 6 s -> 1 piece; a run of bad frames -> "undecided" -> new piece.
  4. The stop rule cut() on a hand-made merge history.
  5. recording_mfcc(): the batch size does not change the result; after CMVN every coefficient has
     mean 0 and spread 1 over the recording; raw_mfcc() normalised with the returned statistics (the
     path the separated streams take) gives the same frames.
  6. Three fake voices, a small UBM fitted on other fake voices: BIC -> GMM scoring -> AHC ("readapt" and
     "average") with theta = SYNTH_THETA finds K = 3 with every seed piece in the right cluster.
     SYNTH_THETA lies in the gap of this data: same-voice CLRs are about 10-15, different-voice CLRs
     below about 2. Two different fake voices can still have a CLR above 0, so theta = 0 may merge them;
     K at theta = 0 is printed as INFO, not judged (CLR > 0 does not mean "same voice").
     The relative stop threshold (theta_mode "relative", c = -0.1, K 1..10) equals mean + c * spread
     of the seed-pair CLRs and also finds K = 3 with pure seed clusters.
  7. Two fake separated streams in one overlap region, in stream modes "cluster" and "score": each
     stream's best-scoring speaker is its true voice; the candidate list has the required fields, finite
     scores of length K, at most K streams per region, and a gap candidate for a short stretch.
  8. The module defaults are the chosen setting: BIC lambda 2, average linkage, relative stop threshold
     c = -0.1, 1-10 speakers, stream mode "score"; main.py's overlap detector default is "trainset".

Usage (from the Code folder):
    python scripts/pipeline_check/synthetic_checks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the Code folder
from ahc_clustering import AhcClusterer, cut  # noqa: E402
from bic_segmentation import BicSegmenter, mfcc_frame_times  # noqa: E402
from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm  # noqa: E402
from speaker_candidates import (REQUIRED, CandidateBuilder, Stream, StreamSet,  # noqa: E402
                                extend_with_streams, raw_mfcc, recording_mfcc)

RESULTS = []
SYNTH_THETA = 5.0          # stop threshold for the fake voices: inside the gap between ~2 and ~10
# Checks 1-7 were designed for the first setting (BIC lambda 1, a fixed stop threshold, 2-8 speakers)
# and pass it explicitly, so a change of the module defaults does not change them. Check 8 checks the defaults.
CHECK_LAMBDA = 1.0
FIXED = dict(theta_mode="absolute", k_min=2, k_max=8)


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def info(text: str) -> None:
    print(f"INFO  {text}")


def two_voice(n_frames, change_s, shift, centres, rng, d=20):
    """Frames of voice A until change_s and voice B (mean + shift) after; column 0 plays c0."""
    x = rng.standard_normal((n_frames, d))
    x[centres >= change_s, 1:] += shift
    return x


# ============================================================================ 1-3. BIC

def bic_checks(rng):
    t = np.round((np.arange(600) + 0.5) * 0.01, 6)                 # cell-centred grid, 0..6 s
    x = two_voice(600, 4.2, 1.0, t, rng)
    r = BicSegmenter(lam=CHECK_LAMBDA).segment(x, [(0.0, 6.0)], frame_times=t)
    w = r.windows
    check("BIC 6 s: 7 windows at 0, 0.75, ..., 4.5 s",
          len(w) == 7 and np.allclose(w["start_s"], np.arange(7) * 0.75), f"{len(w)} windows")
    new = r.pairs[r.pairs["decision"] != "same"]
    check("BIC 6 s: only pair (w5, w6) starts a new piece",
          len(new) == 1 and int(new["win_a"].iloc[0]) == 5, str(new[["win_a", "win_b", "split_s"]].values.tolist()))
    p = r.pieces
    got = list(zip(p["start_s"].round(3), p["end_s"].round(3), p["n_frames"]))
    check("BIC 6 s: pieces 0-4.125 s (412 frames) and 4.125-6.0 s (188 frames)",
          got == [(0.0, 4.125, 412), (4.125, 6.0, 188)], str(got))

    t2 = np.round(np.arange(600) * 0.01, 6)                         # librosa-style grid
    r2 = BicSegmenter(lam=CHECK_LAMBDA).segment(two_voice(600, 4.2, 1.0, t2, rng), [(0.0, 6.0)], frame_times=t2)
    got2 = list(zip(r2.pieces["start_s"].round(3), r2.pieces["end_s"].round(3), r2.pieces["n_frames"]))
    check("BIC 6 s, frame centres at i*10 ms: same 4.125 s boundary, 413 / 187 frames",
          got2 == [(0.0, 4.125, 413), (4.125, 6.0, 187)], str(got2))

    xs = two_voice(600, 4.2, 2.0, t, rng)
    peak = BicSegmenter(lam=CHECK_LAMBDA).segment(xs, [(0.0, 6.0)], frame_times=t).pieces
    every = BicSegmenter(lam=CHECK_LAMBDA, peak_only=False).segment(xs, [(0.0, 6.0)], frame_times=t).pieces
    check("BIC strong difference: peak-only still gives 2 pieces", len(peak) == 2,
          f"peak-only {len(peak)} pieces; every-pair {len(every)} pieces at "
          f"{every['start_s'].round(3).tolist()}")

    # edge cases on one 60 s grid
    tt = np.round((np.arange(6000) + 0.5) * 0.01, 6)
    xx = rng.standard_normal((6000, 20))
    segs = [(1.0, 1.3), (5.0, 6.0), (10.0, 12.0), (20.0, 26.0)]
    re = BicSegmenter(lam=CHECK_LAMBDA).segment(xx, segs, frame_times=tt)
    st = re.segments.set_index("start_s")
    check("BIC 0.3 s segment -> status short, no window", st.loc[1.0, "status"] == "short" and st.loc[1.0, "n_windows"] == 0)
    check("BIC 1.0 s segment -> 1 window, 1 piece", st.loc[5.0, "n_windows"] == 1 and st.loc[5.0, "n_pieces"] == 1)
    w2 = re.windows[re.windows["seg_id"] == st.loc[10.0, "seg_id"]]
    pr2 = re.pairs[re.pairs["seg_id"] == st.loc[10.0, "seg_id"]]
    check("BIC 2.0 s segment -> windows 10-11.5 and 10.5-12 s, split at 11.0 s",
          list(zip(w2["start_s"], w2["end_s"])) == [(10.0, 11.5), (10.5, 12.0)] and np.isclose(pr2["split_s"].iloc[0], 11.0),
          str(list(zip(w2["start_s"], w2["end_s"]))))
    check("BIC one voice for 6 s -> 1 piece", st.loc[20.0, "n_pieces"] == 1, f"{st.loc[20.0, 'n_pieces']} pieces")

    bad = (tt >= 22.9) & (tt < 24.4)
    rb = BicSegmenter(lam=CHECK_LAMBDA).segment(xx, [(20.0, 26.0)], frame_times=tt, bad=bad)
    check("BIC run of bad frames -> an 'undecided' pair -> new piece",
          (rb.pairs["decision"] == "undecided").any() and len(rb.pieces) > 1,
          f"decisions {rb.pairs['decision'].tolist()}")


# ============================================================================ 4. cut()

def cut_checks():
    h = pd.DataFrame({"clr": [3.0, 2.0, 1.0, -1.0, -2.0]})       # 6 items, 5 merges
    cases = [((0.0, 2, 8), 3), ((10.0, 2, 8), 6), ((10.0, 2, 4), 4), ((-10.0, 2, 8), 2)]
    ok = all(cut(h, th, kmin, kmax, n_items=6) == k for (th, kmin, kmax), k in cases)
    check("cut(): theta stop, K limited to [k_min, k_max]", ok,
          str([cut(h, th, kmin, kmax, n_items=6) for (th, kmin, kmax), _ in cases]))


# ============================================================================ 5. recording_mfcc

def mfcc_check(rng):
    fs = 16000
    tsec = np.arange(3 * fs) / fs
    sig = (0.1 * rng.standard_normal(len(tsec)) + 0.3 * np.sin(2 * np.pi * 220 * tsec)).astype(np.float32)
    small, _ = recording_mfcc(sig, 20, batch_frames=37)
    big, (mean, std) = recording_mfcc(sig, 20, batch_frames=100_000)
    check("recording_mfcc(): batch size does not change the frames",
          small.shape == big.shape and np.allclose(small, big, atol=1e-4),
          f"shape {big.shape}, max diff {np.abs(small - big).max():.2e}")
    check("recording_mfcc(): mean 0 and spread 1 per coefficient after CMVN",
          np.allclose(big.mean(axis=0), 0, atol=1e-3) and np.allclose(big.std(axis=0), 1, atol=1e-3),
          f"largest |mean| {np.abs(big.mean(axis=0)).max():.1e}, spread {big.std(axis=0).min():.4f}.."
          f"{big.std(axis=0).max():.4f}")
    streamed = (raw_mfcc(sig, 20) - mean) / (std + 1e-8)       # how stream_features() normalises a stream
    n = min(len(streamed), len(big))
    check("raw_mfcc() + recording statistics == recording_mfcc() frames (stream path)",
          n >= len(big) - 1 and np.allclose(streamed[:n], big[:n], atol=1e-3),
          f"{len(streamed)} vs {len(big)} frames, max diff {np.abs(streamed[:n] - big[:n]).max():.2e}")


# ============================================================================ 6-7. GMM, AHC, candidates

def fake_recording(rng, voices, n_segments=15, d=20):
    """Solo segments of 3-6 s, voices in turn, 0.5 s pauses; frames on the extractor's grid."""
    segs, who, t0 = [], [], 0.5
    for i in range(n_segments):
        dur = float(rng.uniform(3.0, 6.0))
        segs.append((round(t0, 2), round(t0 + dur, 2)))
        who.append(i % len(voices))
        t0 += dur + 0.5
    n = int((t0 + 2.0) / 0.01)                                  # grid also covers the stream region and the gap
    t = mfcc_frame_times(n)
    x = rng.standard_normal((n, d)) * 0.5                        # pauses: low-level noise
    for (s, e), v in zip(segs, who):
        m = (t >= s) & (t < e)
        x[m] = voices[v] + rng.standard_normal((m.sum(), d))
    return x, t, segs, who


def gmm_ahc_checks(rng):
    d = 20
    background = [rng.normal(0, 1.0, d) for _ in range(30)]     # other speakers, for the UBM
    from sklearn.mixture import GaussianMixture
    train = np.vstack([v + rng.standard_normal((400, d)) for v in background])
    gm = GaussianMixture(n_components=16, covariance_type="diag", random_state=0).fit(train)
    ubm = load_ubm(gm)                                          # drops dimension 0 (c0) -> 19
    check("load_ubm(GaussianMixture) drops c0", ubm.dim == d - 1 and ubm.n_components == 16, f"D = {ubm.dim}")

    voices = [rng.normal(0, 1.0, d) for _ in range(3)]
    x, t, segs, who = fake_recording(rng, voices)
    seg = BicSegmenter(lam=CHECK_LAMBDA).segment(x, segs, frame_times=t)
    scorer = GmmSpeakerScorer(ubm)
    scores = scorer.score(x, seg)
    true_of_piece = []
    for r in seg.pieces.itertuples(index=False):
        mid = 0.5 * (r.start_s + r.end_s)
        true_of_piece.append(next(v for (s, e), v in zip(segs, who) if s <= mid < e))
    true_of_piece = np.array(true_of_piece)

    for method in ("readapt", "average"):
        cl = AhcClusterer(scorer, method=method, theta=SYNTH_THETA, **FIXED).cluster(x, seg, scores)
        lab = cl.pieces["speaker"].to_numpy()
        seeds = (cl.pieces["role"] == "seed").to_numpy()
        pure = all(len(set(true_of_piece[seeds & (lab == s)])) == 1 for s in set(lab[seeds]))
        last = cl.history["clr"].round(2).tolist()[-3:]
        check(f"AHC {method}, theta = {SYNTH_THETA:g}: K = 3, every seed piece in a one-voice cluster",
              cl.k == 3 and pure, f"K = {cl.k}, seeds {int(seeds.sum())}, CLR of the last 3 merges {last}")
        n_seeds = int(seeds.sum())
        info(f"AHC {method}: theta = 0 would give K = {cut(cl.history, 0.0, 1, n_seeds, n_items=n_seeds)} "
             f"(two different fake voices can score CLR > 0)")

    # stop threshold set per recording: mean + c * spread of the seed-pair CLRs
    cl = AhcClusterer(scorer, method="average", theta=-0.1, theta_mode="relative", k_min=1, k_max=10) \
        .cluster(x, seg, scores)
    lab = cl.pieces["speaker"].to_numpy()
    seeds = (cl.pieces["role"] == "seed").to_numpy()
    pure = all(len(set(true_of_piece[seeds & (lab == s)])) == 1 for s in set(lab[seeds]))
    idx = np.flatnonzero(seeds)
    pair = scores.clr.to_numpy(float)[np.ix_(idx, idx)]
    vals = pair[np.triu_indices(len(idx), k=1)]
    vals = vals[np.isfinite(vals)]
    expected = vals.mean() - 0.1 * vals.std()
    check("AHC average, relative threshold (c = -0.1, K 1..10): threshold = mean + c * spread of the "
          "seed-pair CLRs; K = 3, every seed piece in a one-voice cluster",
          np.isclose(cl.settings["threshold"], expected) and cl.k == 3 and pure,
          f"threshold {cl.settings['threshold']:.2f} (mean {vals.mean():.2f}, spread {vals.std():.2f}), K = {cl.k}")

    # streams: one overlap region with voice 0 and voice 2 as two "separated" outputs
    s0, e0 = segs[-1][1] + 0.1, segs[-1][1] + 1.1
    sx = [voices[0] + rng.standard_normal((100, d)), voices[2] + rng.standard_normal((100, d))]
    streams = StreamSet([Stream("ov0000", 0, s0, e0, 16000, np.zeros(16000, np.float32)),
                         Stream("ov0000", 1, s0, e0, 16000, np.zeros(16000, np.float32))],
                        sx, [mfcc_frame_times(100, offset_s=s0)] * 2)
    speech = list(segs) + [(s0, e0), (e0 + 0.2, e0 + 0.45)]       # + a 0.25 s stretch with no piece
    for mode in ("cluster", "score"):
        if mode == "cluster":
            xm, sm = extend_with_streams(x, seg, streams)
        else:
            xm, sm = x, seg
        sc = scorer.score(xm, sm)
        cl = AhcClusterer(scorer, method="readapt", theta=SYNTH_THETA, **FIXED).cluster(xm, sm, sc)
        cands = CandidateBuilder(scorer, stream_mode=mode).build(cl, sm, xm, speech, streams).candidates
        k = cl.k
        ok_fields = all(all(f in c for f in REQUIRED) and len(c["speaker_scores"]) == k
                        and np.all(np.isfinite(c["speaker_scores"])) for c in cands)
        groups = pd.Series([c["overlap_group"] for c in cands if c["overlap_group"] is not None]).value_counts()
        check(f"candidates ({mode}): required fields, finite scores of length K = {k}, <= K streams per region",
              ok_fields and (groups.max() if len(groups) else 0) <= k)
        check(f"candidates ({mode}): a gap candidate for the 0.25 s stretch",
              any(c["kind"] == "gap" and abs(c["start_time"] - (e0 + 0.2)) < 0.02 for c in cands))
        # map clusters to true voices through the solo pieces, then check the streams' best speakers
        solo = cl.pieces[cl.pieces["kind"] == "solo"]
        spk_to_voice = {}
        for s in solo["speaker"].unique():
            if s:
                ids = solo.index[solo["speaker"] == s]
                spk_to_voice[s] = int(pd.Series(true_of_piece[ids]).mode()[0])
        best = {c["source_index"]: spk_to_voice.get(f"spk{int(np.argmax(c['speaker_scores'])) + 1}")
                for c in cands if c["kind"] == "stream"}
        check(f"streams ({mode}): stream 0 -> voice 0, stream 1 -> voice 2", best == {0: 0, 1: 2}, str(best))


def default_checks():
    """The defaults of the modules and of main.py are the chosen setting."""
    import ast

    import ahc_clustering as ahc
    import bic_segmentation as bic
    import speaker_candidates as sc

    got = {"lambda": bic.LAMBDA, "method": ahc.METHOD, "theta_mode": ahc.THETA_MODE, "theta": ahc.THETA,
           "k": (ahc.K_MIN, ahc.K_MAX), "stream_mode": sc.STREAM_MODE}
    want = {"lambda": 2.0, "method": "average", "theta_mode": "relative", "theta": -0.1, "k": (1, 10),
            "stream_mode": "score"}
    check("defaults: BIC lambda 2, average linkage, relative theta -0.1, 1-10 speakers, streams scored",
          got == want, str(got))
    # main.py imports the separation model, so its constant is read from the source instead
    main_src = (Path(__file__).resolve().parents[2] / "main.py").read_text(encoding="utf-8")
    value = next((ast.literal_eval(node.value) for node in ast.parse(main_src).body
                  if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "OVERLAP_MODEL" for t in node.targets)),
                 None)
    check("main.py: overlap detector default 'trainset'", value == "trainset", repr(value))


def main():
    rng = np.random.default_rng(0)
    bic_checks(rng)
    cut_checks()
    mfcc_check(rng)
    gmm_ahc_checks(rng)
    default_checks()
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail} of {len(RESULTS)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
