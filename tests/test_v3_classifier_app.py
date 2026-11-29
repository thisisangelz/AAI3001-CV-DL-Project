"""The app's classifier v3 code (UI/v3_classifier.py) against the v3 training windows and the smoothing study."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "UI"), str(ROOT / "notebooks")]
import v3_classifier as v3  # noqa: E402
from video_pipeline.v3_windows import load_v3_manifest  # noqa: E402

MANIFEST = ROOT / "notebooks" / "work" / "privi_v3_phase_a_artifacts" / "manifest"


class WindowFramesTests(unittest.TestCase):
    @unittest.skipUnless((MANIFEST / "windows.csv.gz").exists(), "v3 manifest not available")
    def test_app_picks_the_same_16_frames_as_every_training_window(self):
        windows, videos, _ = load_v3_manifest(MANIFEST)
        mismatches = 0
        for video, group in windows.groupby("video_file"):
            meta = videos[video]
            fps = meta["fps_num"] / meta["fps_den"]
            for anchor, expected in zip(group.anchor_frame, group.sample_indices):
                mismatches += v3.window_indices(int(anchor), fps, int(meta["frame_count"])) != list(expected)
        self.assertEqual(len(windows), 46978)
        self.assertEqual(mismatches, 0)


class CropTests(unittest.TestCase):
    def test_square_crop_is_box_union_enlarged_1_3_times(self):
        crop = v3.window_crop([[100, 100, 200, 150], [120, 110, 220, 160]], 720, 576)
        # union x 100-220, y 100-160 -> centre (160, 130), square side 120 * 1.3 = 156
        self.assertEqual(crop, [82, 52, 238, 208])
        self.assertEqual(crop[2] - crop[0], crop[3] - crop[1])

    def test_crop_is_clipped_to_the_frame(self):
        crop = v3.window_crop([[0, 0, 50, 40]], 720, 576)
        self.assertEqual(crop[:2], [0, 0])


class SmoothingTests(unittest.TestCase):
    """smooth_results must match the smoothing evaluated in classifier_v3_temporal_smoothing.ipynb."""

    @staticmethod
    def rows(track, frames, probs):
        names = [f"c{i}" for i in range(probs.shape[1])]
        return [{"track_id": track, "frame": f, "probabilities": dict(zip(names, p)), "top_id": int(p.argmax()),
                 "top_name": names[int(p.argmax())], "top_score": float(p.max())} for f, p in zip(frames, probs)]

    def test_window_covers_plus_minus_four_seconds_within_a_track(self):
        rng = np.random.default_rng(0)
        fps, step = 25.0, 10                                   # samples 0.4 s apart, as in the study
        probs = rng.dirichlet(np.ones(16), size=60)
        frames = np.arange(60) * step
        out = v3.smooth_results(self.rows("a", frames, probs), fps, 8.4)
        smoothed = np.array([list(r["probabilities"].values()) for r in out])
        times = frames / fps
        for i in (0, 30, 59):
            near = np.abs(times - times[i]) <= 4.0 + 1e-6      # 21 samples in the middle of the track
            np.testing.assert_allclose(smoothed[i], probs[near].mean(0), atol=1e-5)
        self.assertEqual(int(np.abs(times - times[30]).__le__(4.0 + 1e-6).sum()), 21)

    def test_tracks_are_never_mixed(self):
        a = self.rows("a", [0, 10, 20], np.tile([[1.0, 0.0]], (3, 1)))
        b = self.rows("b", [0, 10, 20], np.tile([[0.0, 1.0]], (3, 1)))
        out = v3.smooth_results(a + b, 25.0, 8.4)
        self.assertEqual({r["track_id"]: r["top_name"] for r in out}, {"a": "c0", "b": "c1"})

    def test_zero_window_switches_smoothing_off(self):
        rows = self.rows("a", [0, 10], np.array([[0.9, 0.1], [0.2, 0.8]]))
        self.assertEqual([r["top_name"] for r in v3.smooth_results(rows, 25.0, 0)], ["c0", "c1"])


if __name__ == "__main__":
    unittest.main()
