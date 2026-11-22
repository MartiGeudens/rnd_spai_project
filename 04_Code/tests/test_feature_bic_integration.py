import unittest

import numpy as np

from bic_segmentation import BicSegmenter
from ahc_clustering import AhcClusterer
from gmm_speaker_scoring import GmmSpeakerScorer, make_ubm
from speaker_candidates import (
    CandidateBuilder,
    Stream,
    extend_with_streams,
    stream_features,
)
from speechfeatureextraction import (
    extract_recording_mfcc,
    iter_recording_mfcc_batches,
    raw_mfcc,
    resample_audio,
)


class RecordingFeatureTests(unittest.TestCase):
    def test_dataset_audio_resamples_to_feature_rate(self):
        signal = np.sin(
            2 * np.pi * 440 * np.arange(48_000) / 48_000
        ).astype(np.float32)

        audio16 = resample_audio(signal, 48_000)

        self.assertEqual(len(audio16), 16_000)
        self.assertTrue(np.all(np.isfinite(audio16)))

    def test_batched_raw_features_match_full_signal_features(self):
        signal = np.random.default_rng(42).standard_normal(83_417).astype(np.float32)
        expected = raw_mfcc(signal)
        batches = [
            features
            for _, features in iter_recording_mfcc_batches(
                signal,
                batch_frames=37,
            )
        ]

        np.testing.assert_allclose(
            np.vstack(batches),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_recording_cmvn_uses_all_recording_frames(self):
        signal = np.concatenate(
            [
                np.random.default_rng(7).standard_normal(16_000).astype(np.float32),
                np.zeros(16_000, dtype=np.float32),
            ]
        )
        raw = raw_mfcc(signal)

        features, (mean, std) = extract_recording_mfcc(
            signal,
            batch_frames=31,
        )

        raw64 = raw.astype(np.float64)
        np.testing.assert_allclose(mean, raw64.mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(std, raw64.std(axis=0), atol=1e-5)
        np.testing.assert_allclose(features.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(features.std(axis=0), 1.0, atol=1e-4)

    def test_bic_frame_indexing_survives_stream_extension(self):
        signal = np.random.default_rng(13).standard_normal(48_000).astype(np.float32)
        mfcc, stats = extract_recording_mfcc(signal, batch_frames=53)
        duration = len(signal) / 16_000
        segmentation = BicSegmenter().segment(
            mfcc,
            [(0.01, duration - 0.01)],
            duration_s=duration,
        )
        stream = Stream(
            overlap_group="ov0000",
            source_index=0,
            start=0.5,
            end=1.5,
            fs=16_000,
            signal=np.random.default_rng(17).standard_normal(16_000).astype(np.float32),
        )
        stream_set = stream_features([stream], stats)

        extended_mfcc, extended_segmentation = extend_with_streams(
            mfcc,
            segmentation,
            stream_set,
        )

        self.assertEqual(len(segmentation.frame_times), len(mfcc))
        self.assertEqual(len(extended_segmentation.frame_times), len(mfcc))
        self.assertEqual(len(extended_segmentation.bad), len(extended_mfcc))
        self.assertEqual(
            int(extended_segmentation.pieces.iloc[-1]["frame_start"]),
            len(mfcc),
        )
        self.assertEqual(
            extended_segmentation.pieces.iloc[-1]["kind"],
            "stream",
        )

    def test_bic_gmm_and_candidate_stages_share_feature_indices(self):
        signal = np.random.default_rng(23).standard_normal(48_000).astype(np.float32)
        mfcc, stats = extract_recording_mfcc(signal, batch_frames=53)
        duration = len(signal) / 16_000
        segmentation = BicSegmenter().segment(
            mfcc,
            [(0.01, duration - 0.01)],
            duration_s=duration,
        )
        streams = stream_features(
            [
                Stream(
                    overlap_group="ov0000",
                    source_index=0,
                    start=0.5,
                    end=1.5,
                    fs=16_000,
                    signal=np.random.default_rng(29).standard_normal(16_000).astype(np.float32),
                )
            ],
            stats,
        )
        mfcc_x, seg_x = extend_with_streams(mfcc, segmentation, streams)
        ubm = make_ubm(
            weights=np.array([0.5, 0.5]),
            means=np.zeros((2, 19)),
            variances=np.ones((2, 19)),
        )
        scorer = GmmSpeakerScorer(ubm, min_frames=5)
        scores = scorer.score(mfcc_x, seg_x)
        clusters = AhcClusterer(scorer).cluster(mfcc_x, seg_x, scores)
        candidates = CandidateBuilder(scorer).build(
            clusters,
            seg_x,
            mfcc_x,
            [(0.01, duration - 0.01)],
            streams,
        )

        self.assertTrue(any(candidate["kind"] == "solo" for candidate in candidates.candidates))
        self.assertEqual(
            sum(candidate["kind"] == "stream" for candidate in candidates.candidates),
            1,
        )
        self.assertTrue(
            all(
                len(candidate["speaker_scores"]) == clusters.k
                for candidate in candidates.candidates
            )
        )


if __name__ == "__main__":
    unittest.main()
