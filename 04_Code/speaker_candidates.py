"""
Candidate list for the next block (overlap_assignment.py): every stretch of speech, each with a score
for every speaker found by the clustering. This file also makes the features of the separated
(SepFormer) streams.

What overlap_assignment.assign_overlap_speakers() needs per candidate
-------------------------------------------------------------------
  segment_id      unique id
  start_time      seconds, recording clock
  end_time        seconds
  overlap_group   id shared by the separated streams of one overlap region; None for the mixture
  source_index    separator output k for a stream; 0 for the mixture
  speaker_scores  one score per speaker found by the clustering, higher = better: the LLR (average per
                  frame) under each final speaker model. Position j = speaker index j = spk(j+1) =
                  SPEAKER_0j in the next block. Always finite, same length K for every candidate.
Extra fields (the next block passes them along unchanged):
  kind            "solo" (labelled solo piece), "stream" (separated stream), "gap" (see below)
  track_id        "mix" for solo and gap candidates (one timeline: the mixture). Not set for streams:
                  the next block then groups them by source_index (SepFormer output order is arbitrary
                  per overlap region, so those tracks carry no identity across regions)
  n_frames        frames the scores are based on
  cluster_speaker speaker index given by the clustering (None if the candidate was not clustered)
  confidence      best minus second-best score (None when K = 1)

Three kinds of candidates
-------------------------
  solo    every labelled solo piece; scores = its row of clusters.piece_scores
  stream  every separated stream with at least MIN_STREAM_FRAMES frames:
            stream_mode "cluster" (now): the streams went through the GMM step and the clustering as
              extra pieces (extend_with_streams), so a stream's scores are its row of
              clusters.piece_scores and cluster_speaker its clustering label. Streams too short for their
              own model (fewer than the scorer's min_frames) are scored as in "score" mode.
            stream_mode "score": streams are only scored against the final speaker models (llr).
          If an overlap region has more streams than there are speakers, only the best-scoring ones
          are kept: the next block cannot give two simultaneous streams the same speaker.
  gap     speech (oracle VAD) covered by neither a labelled solo piece nor a scored stream: solo
          segments under 0.5 s, the guards cut beside each overlap, pieces with too few frames, and
          overlap regions without streams. Scored on their own mixture frames (at least
          MIN_GAP_FRAMES). Without a candidate, that speech would be missing from the final timeline.

Stream features
---------------
SpeechFeatureExtractor.extract_mfcc always ends with CMVN computed from the signal it is given. On a
~0.6 s stream that would remove the stream's own average spectrum, which carries much of the speaker
identity, and make it unlike the mixture features and the UBM (both use recording-level CMVN). So the
streams are normalised with the statistics of the whole recording:
  raw_mfcc()        the extractor's own steps (pre-emphasis, frames, FFT, mel, DCT) without its CMVN
  recording_mfcc()  the recording's MFCC exactly as extract_mfcc(audio, num_ceps=20) gives it, plus the
                    mean and spread its CMVN used
  stream features = (raw_mfcc(stream) - mean) / (spread + 1e-8)
Per-stream CMVN (extract_mfcc on the stream itself) is the alternative to compare later.

Streams come from SepformerSeparator.separate_regions() (sepformer_separation.py): one dict per
overlap region with start, end, fs and sources (n_sources, n_samples), sample 0 at time start. Use the
16 kHz model (speechbrain/sepformer-whamr16k): the default 8 kHz model leaves nothing above 4 kHz,
which the features (mel filters up to 8 kHz) and the speaker models do not expect (a warning is given).

Calling it from main.py (once the pipeline order is fixed; main.py is not changed yet)
-------------------------------------------------------------------------------------
    from speechfeatureextraction import SpeechFeatureExtractor
    from sepformer_separation import SepformerSeparator
    from bic_segmentation import BicSegmenter, solo_segments
    from gmm_speaker_scoring import GmmSpeakerScorer, load_ubm
    from ahc_clustering import AhcClusterer
    from speaker_candidates import (CandidateBuilder, extend_with_streams, recording_mfcc,
                                    stream_features, streams_from_regions)
    from overlap_assignment import assign_overlap_speakers

    # vad = oracle speech intervals (validated_intervals); overlaps = overlap regions (detector)
    extractor = SpeechFeatureExtractor(16000)
    mfcc, stats = recording_mfcc(extractor, audio16)            # = extract_mfcc(audio16, num_ceps=20)
    seg = BicSegmenter().segment(mfcc, solo_segments(vad, overlaps), duration_s=len(audio16) / 16000)
    regions = SepformerSeparator("speechbrain/sepformer-whamr16k").separate_regions(audio16, 16000, overlaps)
    streams = stream_features(extractor, streams_from_regions(regions), stats)
    scorer = GmmSpeakerScorer(load_ubm("ubm_512.pkl"))

    # stream_mode "cluster" (now): the streams also go through the GMM step and the clustering
    mfcc_x, seg_x = extend_with_streams(mfcc, seg, streams)
    clusters = AhcClusterer(scorer).cluster(mfcc_x, seg_x, scorer.score(mfcc_x, seg_x))
    cands = CandidateBuilder(scorer, stream_mode="cluster").build(clusters, seg_x, mfcc_x, vad, streams)
    # stream_mode "score" (later, if the comparison says so): cluster the solo pieces only
    #   clusters = AhcClusterer(scorer).cluster(mfcc, seg, scorer.score(mfcc, seg))
    #   cands = CandidateBuilder(scorer, stream_mode="score").build(clusters, seg, mfcc, vad, streams)

    for w in streams.warnings + cands.warnings:
        print("warning:", w)
    cands.save(args.out_dir, f"{args.session}_{args.track}")
    assigned = assign_overlap_speakers(cands.candidates)         # next block

Not done yet: checking the stream labels against the reference (is a stream's label one of the
speakers active in its overlap region?) and the DER of the final timeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from bic_segmentation import frame_range, mfcc_frame_times, solo_segments
from gmm_speaker_scoring import _write_csv, llr

# ============================================================================ settings

NUM_CEPS = 20            # extract_mfcc(num_ceps=20): c0..c19, as the team's UBM
STREAM_MODE = "cluster"  # "cluster" (streams go through GMM + clustering) or "score" (scored only)
MIN_STREAM_FRAMES = 5    # shorter streams are skipped (50 ms)
MIN_GAP_FRAMES = 3       # shorter gap stretches are skipped (30 ms)
MIX_TRACK = "mix"        # track_id of the solo and gap candidates
BAND_EDGE_HZ = 4000      # check for streams separated at 8 kHz (nothing above 4 kHz)
LOW_BAND_SHARE = 0.01    # warn when the median stream has less than 1 % of its energy above BAND_EDGE_HZ
REQUIRED = ("segment_id", "start_time", "end_time", "overlap_group", "source_index", "speaker_scores")


# ============================================================================ features

def raw_mfcc(extractor, signal, num_ceps: int = NUM_CEPS) -> np.ndarray:
    """(frames, num_ceps) MFCCs with the extractor's own steps, stopping before its CMVN."""
    frames = extractor.frame_and_window(extractor.pre_emphasis(np.asarray(signal)))
    mel = extractor.apply_mel_filters(extractor.fft_and_modulus(frames))
    return extractor.discrete_cosine_transform(mel, num_ceps=num_ceps)


def recording_mfcc(extractor, audio, num_ceps: int = NUM_CEPS) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """(mfcc, (mean, std)): the recording's MFCC exactly as extract_mfcc(audio, num_ceps) returns it,
    and the CMVN statistics it used (needed to normalise the streams the same way)."""
    raw = raw_mfcc(extractor, audio, num_ceps)
    mean = raw.mean(axis=0)
    std = (raw - mean).std(axis=0)
    return (raw - mean) / (std + 1e-8), (mean, std)


@dataclass
class Stream:
    """One separated stream: output source_index of SepFormer for one overlap region."""
    overlap_group: str
    source_index: int
    start: float
    end: float
    fs: int
    signal: np.ndarray = field(repr=False)

    @property
    def segment_id(self) -> str:
        return f"{self.overlap_group}_s{self.source_index}"


def streams_from_regions(results) -> list[Stream]:
    """SepformerSeparator.separate_regions() output -> streams; region i, output k -> 'ov{i:04d}', k."""
    out = []
    for i, r in enumerate(results):
        for k, sig in enumerate(np.atleast_2d(np.asarray(r["sources"]))):
            out.append(Stream(f"ov{i:04d}", k, float(r["start"]), float(r["end"]), int(r["fs"]), sig))
    return out


@dataclass
class StreamSet:
    """Streams with their features, normalised with the recording's statistics."""
    streams: list[Stream]
    features: list[np.ndarray]             # (n_frames, NUM_CEPS) per stream, c0..c19
    frame_times: list[np.ndarray]          # frame centre times (s, recording clock) per stream
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def stream_features(extractor, streams: list[Stream], stats, num_ceps: int = NUM_CEPS,
                    min_frames: int = MIN_STREAM_FRAMES) -> StreamSet:
    """MFCCs of every stream, normalised with the recording's (mean, std) from recording_mfcc()."""
    mean, std = stats
    fs = extractor.sample_rate
    frame_len, step = int(round(0.020 * fs)), int(round(0.010 * fs))     # extractor defaults: 20 ms / 10 ms
    kept, feats, times, skipped, high_share = [], [], [], [], []
    for s in streams:
        if s.fs != fs:
            raise ValueError(f"{s.segment_id}: stream at {s.fs} Hz but the extractor works at {fs} Hz")
        if len(s.signal) < frame_len + min_frames * step:
            skipped.append(s.segment_id)
            continue
        X = (raw_mfcc(extractor, s.signal, num_ceps) - mean) / (std + 1e-8)
        kept.append(s)
        feats.append(X)
        times.append(mfcc_frame_times(len(X), fs, 20, 10, offset_s=s.start))
        power = np.abs(np.fft.rfft(np.asarray(s.signal, dtype=np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(s.signal), 1.0 / fs)
        if power.sum() > 0:
            high_share.append(power[freqs > BAND_EDGE_HZ].sum() / power.sum())
    warn = []
    if skipped:
        warn.append(f"{len(skipped)} stream(s) shorter than {min_frames} frames skipped")
    if high_share and float(np.median(high_share)) < LOW_BAND_SHARE:
        warn.append(f"streams hold almost no energy above {BAND_EDGE_HZ} Hz (median {100 * np.median(high_share):.2f} %): "
                    f"separated at 8 kHz? Use speechbrain/sepformer-whamr16k")
    return StreamSet(kept, feats, times, skipped, warn)


def extend_with_streams(mfcc: np.ndarray, seg_result, stream_set: StreamSet):
    """For stream_mode "cluster": append the streams to the MFCC array and to the pieces table.

    Returns (mfcc_x, seg_x). Stream frames become extra rows after the recording's rows; each stream
    becomes one extra piece (kind "stream", seg_id = its overlap group, no windows). The bad-frame
    mask is extended; frame_times stays that of the recording (its first rows). GmmSpeakerScorer.score
    and AhcClusterer.cluster run unchanged on (mfcc_x, seg_x).
    """
    mfcc = np.asarray(mfcc, dtype=np.float64)
    n0 = len(mfcc)
    rows, blocks, cur = [], [], n0
    for s, X in zip(stream_set.streams, stream_set.features):
        if X.shape[1] != mfcc.shape[1]:
            raise ValueError(f"{s.segment_id}: {X.shape[1]} coefficients but the recording has {mfcc.shape[1]}")
        rows.append({"piece_id": s.segment_id, "seg_id": s.overlap_group, "start_s": s.start, "end_s": s.end,
                     "frame_start": cur, "frame_end": cur + len(X), "n_frames": len(X),
                     "n_valid": int(np.isfinite(X).all(axis=1).sum()), "first_win": 0, "last_win": -1,
                     "n_windows": 0, "kind": "stream"})
        blocks.append(X)
        cur += len(X)
    pieces = seg_result.pieces.copy()
    if "kind" not in pieces:
        pieces["kind"] = "solo"
    pieces_x = pd.concat([pieces, pd.DataFrame(rows, columns=list(pieces.columns))], ignore_index=True) \
        if rows else pieces
    bad = np.zeros(n0, dtype=bool) if seg_result.bad is None else np.asarray(seg_result.bad, dtype=bool)
    if len(bad) != n0:
        raise ValueError("seg_result.bad does not match the MFCC array (was it extended already?)")
    seg_x = replace(seg_result, pieces=pieces_x, bad=np.concatenate([bad, np.zeros(cur - n0, dtype=bool)]),
                    settings=dict(seg_result.settings, n_recording_frames=n0, n_stream_frames=cur - n0,
                                  n_streams=len(rows)))
    return np.vstack([mfcc] + blocks) if blocks else mfcc, seg_x


# ============================================================================ candidates

def _confidence(scores: np.ndarray) -> float | None:
    if len(scores) < 2:
        return None
    top = np.sort(scores)[::-1]
    return float(top[0] - top[1])


def _candidate(segment_id, start, end, group, source, scores, kind, n_frames, cluster_speaker, track_id=None) -> dict:
    c = {"segment_id": str(segment_id), "start_time": float(start), "end_time": float(end),
         "overlap_group": group, "source_index": int(source),
         "speaker_scores": [float(v) for v in scores], "kind": kind, "n_frames": int(n_frames),
         "cluster_speaker": None if cluster_speaker is None else int(cluster_speaker), "confidence": _confidence(np.asarray(scores))}
    if track_id is not None:
        c["track_id"] = track_id
    return c


@dataclass
class CandidateSet:
    """The candidate list for assign_overlap_speakers(), with a flat table and the warnings."""
    candidates: list[dict]
    warnings: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    @property
    def table(self) -> pd.DataFrame:
        """One row per candidate; speaker_scores spread over columns score_spk1..score_spkK."""
        rows = []
        for c in self.candidates:
            row = {k: v for k, v in c.items() if k != "speaker_scores"}
            row.update({f"score_spk{j + 1}": v for j, v in enumerate(c["speaker_scores"])})
            rows.append(row)
        return pd.DataFrame(rows)

    def save(self, out_dir, stem: str):
        """Write <stem>_candidates.json (the list itself), <stem>_candidates.csv and <stem>_candidates_settings.json."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{stem}_candidates.json").write_text(json.dumps(self.candidates, indent=1), encoding="utf-8")
        _write_csv(self.table, out / f"{stem}_candidates.csv")
        info = {"settings": self.settings, "warnings": self.warnings}
        (out / f"{stem}_candidates_settings.json").write_text(json.dumps(info, indent=2, default=str),
                                                              encoding="utf-8")
        return out


class CandidateBuilder:
    """Builds the candidate list (solo, stream, gap) from the clustering result."""

    def __init__(self, scorer, stream_mode: str = STREAM_MODE, min_gap_frames: int = MIN_GAP_FRAMES):
        """scorer: the GmmSpeakerScorer used for the clustering (same UBM, columns and fast scoring)."""
        if stream_mode not in ("cluster", "score"):
            raise ValueError(f"stream_mode must be 'cluster' or 'score', not {stream_mode!r}")
        self.scorer = scorer
        self.stream_mode = stream_mode
        self.min_gap_frames = min_gap_frames

    def _scores(self, X: np.ndarray, means: np.ndarray) -> np.ndarray:
        """LLR of frames X (all coefficients) under every speaker model, using the scorer's columns."""
        x = np.asarray(X, dtype=np.float64)[:, self.scorer.columns]
        x = x[np.isfinite(x).all(axis=1)]
        return np.atleast_1d(llr(x, means, self.scorer.ubm, self.scorer.top_c)) if len(x) else np.full(len(means), np.nan)

    def build(self, clusters, seg_result, mfcc, speech_intervals, streams: StreamSet | None = None) -> CandidateSet:
        """Candidates for every stretch of speech.

        clusters          ClusteringResult of AhcClusterer.cluster
        seg_result, mfcc  the same objects the clustering ran on ((mfcc_x, seg_x) in "cluster" mode)
        speech_intervals  oracle VAD of the recording: [(start, end), ...] in seconds
        streams           StreamSet from stream_features(), or None when there are no streams
        """
        K, warnings = clusters.k, []
        if K == 0 or clusters.piece_scores is None:
            return CandidateSet([], ["no speakers found by the clustering: no candidates"],
                                {"stream_mode": self.stream_mode, "k": K})
        if seg_result.frame_times is None:
            raise ValueError("seg_result has no frame_times: use the SegmentationResult of BicSegmenter.segment")
        means, ps, pieces = clusters.means, clusters.piece_scores, clusters.pieces
        spk_index = {f"spk{j + 1}": j for j in range(K)}
        cands, covered = [], []

        # solo pieces
        solo = pieces[(pieces["kind"] != "stream") & (pieces["speaker"] != "")]
        for r in solo.itertuples(index=False):
            cands.append(_candidate(r.piece_id, r.start_s, r.end_s, None, 0, ps.loc[r.piece_id].to_numpy(float),
                                    "solo", r.n_frames, spk_index[r.speaker], MIX_TRACK))
            covered.append((r.start_s, r.end_s))

        # streams
        n_trimmed = 0
        if streams is not None and streams.streams:
            in_clusters = set(pieces.loc[pieces["kind"] == "stream", "piece_id"]) if "kind" in pieces else set()
            if self.stream_mode == "cluster" and not in_clusters:
                raise ValueError("stream_mode='cluster' needs the clustering run on extend_with_streams(...) output; "
                                 "use stream_mode='score' otherwise")
            by_id = pieces.set_index("piece_id")
            groups: dict[str, list[dict]] = {}
            for s, X in zip(streams.streams, streams.features):
                spk = None
                if self.stream_mode == "cluster" and s.segment_id in in_clusters \
                        and by_id.loc[s.segment_id, "speaker"] != "":
                    scores = ps.loc[s.segment_id].to_numpy(float)
                    spk = spk_index[by_id.loc[s.segment_id, "speaker"]]
                else:
                    scores = self._scores(X, means)
                if not np.all(np.isfinite(scores)):
                    continue
                groups.setdefault(s.overlap_group, []).append(
                    _candidate(s.segment_id, s.start, s.end, s.overlap_group, s.source_index, scores, "stream",
                               len(X), spk))
            for g, members in groups.items():
                if len(members) > K:                                  # next block needs sources <= speakers
                    members.sort(key=lambda c: max(c["speaker_scores"]), reverse=True)
                    n_trimmed += len(members) - K
                    members = members[:K]
                cands += members
                covered.append((members[0]["start_time"], members[0]["end_time"]))
        if n_trimmed:
            warnings.append(f"{n_trimmed} stream(s) dropped: their overlap region had more streams than the "
                            f"{K} speaker(s) found")

        # gaps: speech covered by neither a labelled solo piece nor a scored stream
        t = np.asarray(seg_result.frame_times)
        n0 = len(t)
        bad = np.zeros(n0, dtype=bool) if seg_result.bad is None else np.asarray(seg_result.bad[:n0], dtype=bool)
        x0 = np.asarray(mfcc, dtype=np.float64)[:n0]
        n_gap_skipped, gap_skipped_s = 0, 0.0
        for i, (s, e) in enumerate(solo_segments(speech_intervals, covered, guard_s=0.0)):
            i0, i1 = frame_range(t, s, e)
            X = x0[i0:i1][~bad[i0:i1]]
            scores = self._scores(X, means) if len(X) >= self.min_gap_frames else None
            if scores is None or not np.all(np.isfinite(scores)):
                n_gap_skipped += 1
                gap_skipped_s += e - s
                continue
            cands.append(_candidate(f"gap{i + 1:04d}", s, e, None, 0, scores, "gap", len(X), None, MIX_TRACK))
        if n_gap_skipped:
            warnings.append(f"{n_gap_skipped} uncovered speech stretch(es), {gap_skipped_s:.2f} s in total, had fewer "
                            f"than {self.min_gap_frames} frames: no candidate")

        # final checks (what assign_overlap_speakers requires)
        for c in cands:
            missing = [k for k in REQUIRED if k not in c]
            assert not missing, f"{c['segment_id']}: missing {missing}"
            assert c["end_time"] > c["start_time"] >= 0, f"{c['segment_id']}: invalid interval"
            assert len(c["speaker_scores"]) == K and np.all(np.isfinite(c["speaker_scores"]))
        cands.sort(key=lambda c: (c["start_time"], c["end_time"], c["source_index"]))

        kinds = pd.Series([c["kind"] for c in cands]).value_counts()
        settings = {"stream_mode": self.stream_mode, "k": K, "min_gap_frames": self.min_gap_frames,
                    "n_solo": int(kinds.get("solo", 0)), "n_stream": int(kinds.get("stream", 0)),
                    "n_gap": int(kinds.get("gap", 0)), "n_streams_dropped": n_trimmed,
                    "n_gaps_skipped": n_gap_skipped, "gap_skipped_s": round(gap_skipped_s, 3),
                    "n_streams_skipped_short": len(streams.skipped) if streams is not None else 0}
        return CandidateSet(cands, warnings, settings)
