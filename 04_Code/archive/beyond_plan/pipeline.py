"""The diarization pipeline for one recording: audio + oracle VAD -> {anonymous speaker: intervals}.

Stages (each switched by Config, so every stage can be measured on its own):
  B1  mild VAD-controlled Wiener filter, noise from the VAD pauses     (wiener=true)
  B2  MFCC + deltas, CMVN -> windows inside the VAD -> window embeddings (MFCC statistics or
      pretrained ECAPA, embed=ecapa) -> AHC (cosine, threshold)
  B1  overlap detection on the raw audio (classifier, diarization/overlap.py)  (overlap != none)
  B3  GMM per cluster + Viterbi resegmentation with a switch penalty   (reseg=true)
  B3  second speaker in detected overlap: second-best GMM (overlap=second) or SepFormer +
      Hungarian assignment (overlap=sepformer)
The output always covers the oracle VAD exactly: every VAD region gets at least one speaker.
overlap=oracle takes the overlap regions from the reference: a HEADROOM experiment only, not a
valid system (the rules allow no speaker or overlap information as input).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

from src.analysis_utils import merge

from . import overlap as ov
from .assign import add_second_best, add_separated, separate
from .audio import SAMPLE_RATE, load_audio, load_enhanced, load_vad
from .clustering import ahc, spectral
from .embeddings import ecapa_embeddings
from .features import HOP_S, frame_mask, mfcc, window_embeddings, windows
from .resegment import gmm_resegment, speaker_gmms


@dataclass
class Config:
    # B1 enhancement
    wiener: bool = False
    wiener_min_gain: float = 0.3
    # B2 features
    n_mfcc: int = 20
    drop_c0: bool = True
    deltas: bool = True
    win_s: float = 1.5
    hop_s: float = 0.75
    embed: str = "mfcc"                # mfcc (window statistics) | ecapa (pretrained ECAPA-TDNN) | wespeaker (ResNet34)
    # B2 clustering
    cluster: str = "ahc"               # ahc (distance threshold) | spectral (NME-SC, eigengap speaker count)
    threshold: float = 0.9
    linkage: str = "average"
    max_speakers: int = 10
    min_cluster_frac: float = 0.02
    # B3 resegmentation
    reseg: bool = False
    gmm_components: int = 16
    switch_penalty: float = 50.0
    reseg_iters: int = 3
    smooth_frames: int = 0
    # B1/B3 overlap
    overlap: str = "none"              # none | second | sepformer | oracle (headroom only)
    ov_detector: str = "clf"           # clf (own MFCC classifier) | pyannote (segmentation-3.0)
    ov_threshold: float = 0.5
    ov_min_s: float = 0.2
    sep_context: float = 0.5

    @classmethod
    def from_overrides(cls, overrides: list[str] | None) -> "Config":
        """Config with 'key=value' overrides (types follow the defaults)."""
        cfg, types = cls(), {f.name: type(f.default) for f in fields(cls)}
        for item in overrides or []:
            key, _, value = item.partition("=")
            if key not in types:
                raise SystemExit(f"Unknown config key: {key} (known: {', '.join(types)})")
            t = types[key]
            setattr(cfg, key, value.lower() in ("1", "true", "yes") if t is bool else t(value))
        return cfg

    def as_dict(self) -> dict:
        return asdict(self)


def clip_vad(vad, end: float):
    return [(s, min(e, end)) for s, e in vad if min(e, end) > s]


def frame_labels_from_windows(vad, wins, win_labels, n_frames: int) -> np.ndarray:
    """Label per frame (-1 outside the VAD): the label of the nearest window centre in the same
    VAD region; regions without windows (too short) take the nearest window overall."""
    labels = np.full(n_frames, -1, dtype=int)
    centres = np.array([(s + e) / 2 for s, e in wins])
    for s, e in vad:
        a, b = int(np.ceil(s / HOP_S)), min(int(np.ceil(e / HOP_S)), n_frames)
        if b <= a:
            continue
        t = np.arange(a, b) * HOP_S
        own = np.flatnonzero((centres >= s) & (centres <= e))
        cand = own if len(own) else np.arange(len(centres))
        nearest = cand[np.argmin(np.abs(t[:, None] - centres[cand][None, :]), axis=1)]
        labels[a:b] = win_labels[nearest]
    return labels


def labels_to_intervals(vad, labels: np.ndarray) -> dict[str, list]:
    """Speaker intervals that cover each VAD region exactly, split where the frame label changes."""
    out: dict[str, list] = {}
    for s, e in vad:
        a, b = int(np.ceil(s / HOP_S)), min(int(np.ceil(e / HOP_S)), len(labels))
        if b <= a:
            continue
        seg = labels[a:b]
        change = np.flatnonzero(np.diff(seg)) + 1
        bounds = [s] + [float((a + c) * HOP_S - HOP_S / 2) for c in change] + [e]
        for k, (t0, t1) in enumerate(zip(bounds[:-1], bounds[1:])):
            lab = int(seg[0 if k == 0 else change[k - 1]])
            if t1 > t0 and lab >= 0:
                out.setdefault(f"spk{lab:02d}", []).append((t0, t1))
    return out


def diarize(session: str, track: str, cfg: Config, max_minutes: float | None = None) -> dict[str, list]:
    raw = load_audio(session, track, max_minutes=max_minutes)
    audio = load_enhanced(session, track, cfg.wiener_min_gain, max_minutes=max_minutes) if cfg.wiener else raw
    vad = clip_vad(load_vad(session, track), len(audio) / SAMPLE_RATE)

    def featurize(signal):
        return mfcc(signal, SAMPLE_RATE, n_mfcc=cfg.n_mfcc, drop_c0=cfg.drop_c0, deltas=cfg.deltas)

    feats = featurize(audio)
    speech = frame_mask(vad, len(feats))
    mu, sd = feats[speech].mean(axis=0), feats[speech].std(axis=0) + 1e-8      # CMVN statistics
    feats = (feats - mu) / sd

    # B1 overlap detection (from the raw audio, before any enhancement)
    if cfg.overlap == "none":
        ov_mask = np.zeros(len(feats), dtype=bool)
    elif cfg.overlap == "oracle":
        from src.evaluation import load_reference
        ov_mask = ov.reference_overlap(load_reference(track, session), len(feats)) & speech
    else:
        if cfg.ov_detector == "pyannote":
            p = ov.pyannote_posterior(session, track, raw, len(feats))
        else:
            x = ov.detector_features(raw, vad)[: len(feats)]
            p = ov.posterior(ov.load_model(session), x, speech[: len(x)])
            p = np.pad(p, (0, len(feats) - len(p)))
        ov_mask = ov.detect(p, speech, cfg.ov_threshold, min_s=cfg.ov_min_s)

    # B2 clustering of windows inside the VAD
    wins = windows(vad, cfg.win_s, cfg.hop_s)
    if cfg.embed in ("ecapa", "wespeaker"):
        tag = f"w{cfg.wiener_min_gain:g}" if cfg.wiener else "raw"
        emb = ecapa_embeddings(session, track, audio, wins, tag, model=cfg.embed)
    else:
        emb = window_embeddings(feats, wins)
    if cfg.cluster == "spectral":
        win_labels, _ = spectral(emb, min(cfg.max_speakers, 8), min_cluster_frac=cfg.min_cluster_frac)
    else:
        win_labels = ahc(emb, cfg.threshold, method=cfg.linkage, max_speakers=cfg.max_speakers,
                         min_cluster_frac=cfg.min_cluster_frac)
    labels = frame_labels_from_windows(vad, wins, win_labels, len(feats))

    # B3 resegmentation; speaker models are trained on frames without (detected) overlap
    if cfg.reseg:
        labels = gmm_resegment(feats, labels, cfg.gmm_components, cfg.switch_penalty, cfg.reseg_iters,
                               cfg.smooth_frames, train_mask=~ov_mask)
    out = labels_to_intervals(vad, labels)
    if cfg.overlap == "none" or not ov_mask.any():
        return out

    # B3 second speaker in the overlap regions
    regions = ov.mask_to_regions(ov_mask)
    keep, gmms = speaker_gmms(feats, labels, ~ov_mask, cfg.gmm_components)
    if cfg.overlap == "sepformer":
        tag = f"{'w' if cfg.wiener else 'r'}{cfg.overlap}{cfg.ov_threshold:g}c{cfg.sep_context:g}"
        sources = separate(session, track, audio, regions, tag, cfg.sep_context)
        labels2 = add_separated(labels, regions, sources, keep, gmms, lambda sig: (featurize(sig) - mu) / sd)
        out = labels_to_intervals(vad, labels)
    else:                                                    # second, oracle
        labels2 = add_second_best(labels, regions, keep, gmms, feats)
    for spk, ivs in labels_to_intervals(vad, labels2).items():
        out[spk] = merge(out.get(spk, []) + ivs)
    return out
