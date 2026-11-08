"""
Selective speech separation with SepFormer (SpeechBrain), Block 1 of the pipeline.

Only the overlap regions go through SepFormer; single-speaker regions are
left untouched. Each overlap region yields anonymous voice signals: 2 for the WHAM(R)
models, 3 for sepformer-wsj03mix (the number of outputs is fixed by the model).

Install:
    pip install speechbrain torchaudio soundfile

Usage as a script:
    python sepformer_separation.py meeting.wav overlaps.csv out_dir --channel 0
    (overlaps.csv: one "start,end" per line, in seconds)

Usage as a module:
    sep = SepformerSeparator()
    results = sep.separate_regions(audio, fs, [(12.3, 14.1), (30.0, 31.2)])
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from speechbrain.inference.separation import SepformerSeparation
from speechbrain.utils.fetching import LocalStrategy

# Sample rate each pretrained model was trained on.
MODEL_FS = {
    "speechbrain/sepformer-wham": 8000,      # noisy, 2 speakers, 8 kHz
    "speechbrain/sepformer-whamr": 8000,     # noisy + reverberant, 8 kHz
    "speechbrain/sepformer-whamr16k": 16000, # noisy + reverberant, 16 kHz
    "speechbrain/sepformer-wsj03mix": 8000,  # clean, 3 speakers, 8 kHz
}


class SepformerSeparator:
    def __init__(self, source: str = "speechbrain/sepformer-wham",
                 savedir: str = "pretrained_models", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_fs = MODEL_FS.get(source, 8000)
        # LocalStrategy.COPY avoids symlinks, which fail on Windows without admin rights.
        self.model = SepformerSeparation.from_hparams(
            source=source,
            savedir=str(Path(savedir) / source.split("/")[-1]),
            run_opts={"device": self.device},
            local_strategy=LocalStrategy.COPY,
        )
        self.model.eval()

    @torch.no_grad()
    def separate(self, mix: np.ndarray, fs: int, out_fs: int | None = None) -> np.ndarray:
        """Separate one mono segment. Returns (n_sources, n_samples) at out_fs (default: fs);
        n_sources = 2 (WHAM/WHAMR) or 3 (wsj03mix)."""
        out_fs = out_fs or fs
        x = torch.as_tensor(mix, dtype=torch.float32)
        if fs != self.model_fs:
            x = AF.resample(x, fs, self.model_fs)

        est = self.model.separate_batch(x.unsqueeze(0).to(self.device))  # (1, T, n_sources)
        est = est[0].T.cpu()                                               # (n_sources, T)

        if out_fs != self.model_fs:
            est = AF.resample(est, self.model_fs, out_fs)
        est = est.numpy()

        # SepFormer output scale is arbitrary: match each source's RMS to the mixture's RMS.
        rms_mix = np.sqrt(np.mean(mix ** 2)) + 1e-8
        est = est / (np.sqrt(np.mean(est ** 2, axis=1, keepdims=True)) + 1e-8) * rms_mix
        return est.astype(np.float32)

    def separate_regions(self, audio: np.ndarray, fs: int, regions: list[tuple[float, float]],
                         context: float = 0.5, out_fs: int | None = None) -> list[dict]:
        """
        Separate each overlap region (start, end) in seconds.

        `context` seconds of audio are added on both sides before separating
        (more context helps SepFormer tell the voices apart) and cropped off afterwards.
        """
        out_fs = out_fs or fs
        results = []
        for start, end in regions:
            a = max(0, int((start - context) * fs))
            b = min(len(audio), int((end + context) * fs))
            est = self.separate(audio[a:b], fs, out_fs)

            # Crop the context back off (in output-sample units).
            crop_a = int((start * fs - a) * out_fs / fs)
            crop_b = crop_a + int((end - start) * out_fs)
            results.append({"start": start, "end": end, "fs": out_fs,
                            "sources": est[:, crop_a:crop_b]})
        return results


def load_mono(path: str, channel: int | None = 0) -> tuple[np.ndarray, int]:
    """Load audio; pick one channel (SepFormer is single-channel) or average all if channel is None."""
    audio, fs = sf.read(path, dtype="float32", always_2d=True)  # (n_samples, n_channels)
    audio = audio.mean(axis=1) if channel is None else audio[:, channel]
    return audio, fs


def main():
    p = argparse.ArgumentParser(description="SepFormer separation of overlap regions")
    p.add_argument("audio")
    p.add_argument("regions_csv", help="CSV with start,end in seconds per overlap region")
    p.add_argument("out_dir")
    p.add_argument("--model", default="speechbrain/sepformer-wham", choices=list(MODEL_FS))
    p.add_argument("--channel", type=int, default=0, help="channel to use; -1 = average all channels")
    p.add_argument("--context", type=float, default=0.5)
    args = p.parse_args()

    audio, fs = load_mono(args.audio, None if args.channel < 0 else args.channel)
    with open(args.regions_csv) as f:
        regions = [(float(r[0]), float(r[1])) for r in csv.reader(f) if r and not r[0].startswith("#")]

    sep = SepformerSeparator(args.model)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sep.separate_regions(audio, fs, regions, args.context)):
        for k, src in enumerate(r["sources"]):
            sf.write(out / f"overlap{i:03d}_{r['start']:.2f}-{r['end']:.2f}_src{k}.wav", src, r["fs"])
    print(f"Separated {len(regions)} regions -> {out}")


if __name__ == "__main__":
    main()
