from __future__ import annotations

import os
import sys
import unittest

import pandas as pd

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(root_dir)

from notebooks.video_pipeline.detection import (
    build_frame_detection_manifest,
    greedy_iou_match,
)
from notebooks.video_pipeline.tracking import (
    ConfidenceIoUTracker,
    IoUTracker,
    MotionIoUTracker,
    summarize_tracking,
)


class DetectionHelperTests(unittest.TestCase):
    def test_frame_manifest_groups_every_box_in_the_frame(self) -> None:
        per_chimp = pd.DataFrame(
            [
                {"video_id": "v", "video_path": "v.mp4", "centre_frame": 10, "chimp_id": "a", "bbox_xyxy": [0, 0, 10, 10], "split": "train"},
                {"video_id": "v", "video_path": "v.mp4", "centre_frame": 10, "chimp_id": "b", "bbox_xyxy": [20, 20, 30, 35], "split": "train"},
                {"video_id": "v", "video_path": "v.mp4", "centre_frame": 20, "chimp_id": "a", "bbox_xyxy": [1, 0, 11, 10], "split": "train"},
            ]
        )
        frame = build_frame_detection_manifest(per_chimp)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[0].gt_chimp_ids, ["a", "b"])
        self.assertEqual(frame.iloc[0].num_chimps, 2)

    def test_greedy_matching_is_one_to_one(self) -> None:
        predictions = [[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]]
        ground_truth = [[0, 0, 10, 10], [20, 20, 30, 30]]
        matches, unmatched_predictions, unmatched_ground_truth = greedy_iou_match(
            predictions, ground_truth, min_iou=0.5
        )
        self.assertEqual([(p, g) for p, g, _ in matches], [(2, 1), (0, 0)])
        self.assertEqual(unmatched_predictions, [1])
        self.assertEqual(unmatched_ground_truth, [])


class TrackerTests(unittest.TestCase):
    def test_low_confidence_detection_can_extend_but_not_start_a_track(self) -> None:
        tracker = ConfidenceIoUTracker(
            high_score_threshold=0.9,
            min_iou=0.3,
            low_min_iou=0.1,
            max_missed=1,
        )
        self.assertEqual(tracker.update([[0, 0, 10, 10]], [0.95]), [1])
        self.assertEqual(tracker.update([[1, 0, 11, 10]], [0.70]), [1])
        self.assertEqual(tracker.update([[30, 30, 40, 40]], [0.70]), [-1])

    def test_motion_tracker_reconnects_after_a_short_occlusion(self) -> None:
        tracker = MotionIoUTracker(
            min_iou=0.3,
            max_missed=2,
            max_center_distance=0.5,
            velocity_momentum=0.0,
        )
        self.assertEqual(tracker.update([[0, 0, 10, 10]]), [1])
        self.assertEqual(tracker.update([[4, 0, 14, 10]]), [1])
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([[12, 0, 22, 10]]), [1])

    def test_tracker_retains_then_expires_a_missing_track(self) -> None:
        tracker = IoUTracker(min_iou=0.3, max_missed=1)
        self.assertEqual(tracker.update([[0, 0, 10, 10]]), [1])
        self.assertEqual(tracker.update([]), [])
        self.assertEqual(tracker.update([[1, 0, 11, 10]]), [1])
        tracker.update([])
        tracker.update([])
        self.assertEqual(tracker.update([[1, 0, 11, 10]]), [2])

    def test_tracking_summary_counts_switches_fragmentation_and_coverage(self) -> None:
        assignments = pd.DataFrame(
            [
                ["v", 0, "a", 1],
                ["v", 10, "a", 1],
                ["v", 20, "a", 2],
                ["v", 0, "b", 3],
                ["v", 10, "b", None],
            ],
            columns=["video_id", "frame", "gt_chimp_id", "pred_track_id"],
        )
        observations = pd.DataFrame(
            [["v", 0, 1], ["v", 10, 1], ["v", 20, 2], ["v", 0, 3], ["v", 10, 4]],
            columns=["video_id", "frame", "pred_track_id"],
        )
        metrics = summarize_tracking(assignments, observations)
        self.assertEqual(metrics["id_switches"], 1)
        self.assertEqual(metrics["fragmentation"], 1)
        self.assertEqual(metrics["identity_merges"], 0)
        self.assertAlmostEqual(metrics["identity_purity"], 1.0)
        self.assertAlmostEqual(metrics["identity_assignment_coverage"], 0.6)
        self.assertAlmostEqual(metrics["identity_f1"], 0.6)
        self.assertAlmostEqual(metrics["track_coverage"], 0.8)
        self.assertEqual(metrics["unmatched_detector_tracks"], 1)

    def test_tracking_summary_penalises_one_track_merging_two_chimps(self) -> None:
        assignments = pd.DataFrame(
            [
                ["v", 0, "a", 1],
                ["v", 10, "a", 1],
                ["v", 20, "b", 1],
                ["v", 30, "b", 1],
            ],
            columns=["video_id", "frame", "gt_chimp_id", "pred_track_id"],
        )
        observations = pd.DataFrame(
            [["v", frame, 1] for frame in (0, 10, 20, 30)],
            columns=["video_id", "frame", "pred_track_id"],
        )

        metrics = summarize_tracking(assignments, observations)

        self.assertEqual(metrics["identity_merges"], 1)
        self.assertAlmostEqual(metrics["identity_purity"], 0.5)
        self.assertAlmostEqual(metrics["identity_consistent_coverage"], 0.5)
        self.assertAlmostEqual(metrics["identity_assignment_coverage"], 0.5)
        self.assertAlmostEqual(metrics["identity_f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
