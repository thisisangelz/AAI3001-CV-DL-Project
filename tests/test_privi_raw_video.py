import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from notebooks.predict_privi_raw_video import (
    build_sampling_plan,
    load_pose_threshold_setting,
    load_confidence_tracker_settings,
    load_tracker_method_setting,
    load_tracker_settings,
    summarize_action_durations,
)


class PriViRawVideoStatisticsTests(unittest.TestCase):
    def test_tracking_can_run_more_frequently_than_action_classification(self) -> None:
        action_frames, tracking_frames = build_sampling_plan(
            100, action_stride=10, tracking_stride=3, max_action_samples=4
        )

        self.assertEqual(action_frames, [0, 10, 20, 30])
        self.assertTrue(set(action_frames).issubset(tracking_frames))
        self.assertEqual(tracking_frames, [0, 3, 6, 9, 10, 12, 15, 18, 20, 21, 24, 27, 30])

    def test_tracking_stride_cannot_be_slower_than_action_stride(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be larger"):
            build_sampling_plan(100, action_stride=10, tracking_stride=20)

    def test_validation_selected_tracker_settings_can_be_reused(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory) / "tracker.json"
            path.write_text(
                json.dumps(
                    {"selected_tracker_iou": 0.15, "selected_max_missed": 5}
                ),
                encoding="utf-8",
            )

            self.assertEqual(load_tracker_settings(path), (0.15, 5))
            self.assertIsNone(load_pose_threshold_setting(path))
            self.assertEqual(load_tracker_method_setting(path), ("iou", 0.5))
            self.assertEqual(load_confidence_tracker_settings(path), (0.9, 0.1))

            path.write_text(
                json.dumps(
                    {
                        "selected_pose_threshold": 0.75,
                        "selected_tracker_iou": 0.15,
                        "selected_max_missed": 5,
                        "selected_tracker_type": "motion",
                        "selected_max_center_distance": 0.75,
                        "selected_high_score_threshold": 0.85,
                        "selected_low_match_iou": 0.2,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(load_pose_threshold_setting(path), 0.75)
            self.assertEqual(load_tracker_method_setting(path), ("motion", 0.75))
            self.assertEqual(load_confidence_tracker_settings(path), (0.85, 0.2))

    def test_multilabel_durations_are_counted_per_track(self) -> None:
        predictions = pd.DataFrame(
            [
                {"track_id": 1, "actions": "moving|climbing"},
                {"track_id": 1, "actions": "moving"},
                {"track_id": 2, "actions": "sleeping"},
            ]
        )
        tracks, actions = summarize_action_durations(
            predictions, sample_seconds=0.4
        )
        self.assertEqual(tracks["chimp_id"].tolist(), ["chimp_1", "chimp_2"])
        self.assertAlmostEqual(
            tracks.set_index("chimp_id").loc["chimp_1", "estimated_visible_seconds"],
            0.8,
        )
        chimp_one = actions.query("chimp_id == 'chimp_1'").set_index("action")
        self.assertAlmostEqual(chimp_one.loc["moving", "estimated_seconds"], 0.8)
        self.assertAlmostEqual(chimp_one.loc["climbing", "estimated_seconds"], 0.4)
        self.assertAlmostEqual(chimp_one.loc["moving", "percent_of_visible_time"], 100.0)


if __name__ == "__main__":
    unittest.main()
