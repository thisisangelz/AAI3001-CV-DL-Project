import argparse
import unittest

from notebooks.exploration.evaluate_pose_detector import (
    _parse_thresholds,
    keypoint_statistics,
    match_detections,
    summarise_accumulator,
)


class PoseEvaluationTests(unittest.TestCase):
    def test_matching_counts_false_positives_and_false_negatives(self):
        matches, false_positives, false_negatives = match_detections(
            predicted_boxes=[
                [0.0, 0.0, 10.0, 10.0],
                [50.0, 50.0, 60.0, 60.0],
                [20.0, 0.0, 30.0, 10.0],
            ],
            predicted_scores=[0.9, 0.8, 0.4],
            ground_truth_boxes=[
                [0.0, 0.0, 10.0, 10.0],
                [20.0, 0.0, 30.0, 10.0],
            ],
            score_threshold=0.5,
            iou_threshold=0.5,
        )

        self.assertEqual(matches, [(0, 0, 1.0)])
        self.assertEqual(false_positives, [1])
        self.assertEqual(false_negatives, [1])

    def test_keypoint_accuracy_uses_visible_ground_truth_points(self):
        correct, visible, error_sum = keypoint_statistics(
            predicted_keypoints=[[1.0, 1.0, 1.0], [10.0, 10.0, 1.0], [5.0, 5.0, 1.0]],
            ground_truth_keypoints=[[1.0, 1.0, 2.0], [5.0, 5.0, 2.0], [0.0, 0.0, 0.0]],
            ground_truth_box=[0.0, 0.0, 10.0, 10.0],
            pck_threshold=0.2,
        )

        self.assertEqual(correct, 1)
        self.assertEqual(visible, 2)
        self.assertAlmostEqual(error_sum, 2 ** 0.5 / 2, places=6)

    def test_summary_calculates_detection_metrics(self):
        summary = summarise_accumulator(
            {
                "true_positives": 8,
                "false_positives": 2,
                "false_negatives": 2,
                "matched_iou_sum": 6.4,
                "matched_box_count": 8,
                "keypoints_correct": 12,
                "keypoints_visible": 16,
                "keypoint_normalised_error_sum": 1.6,
            }
        )

        self.assertAlmostEqual(summary["precision"], 0.8)
        self.assertAlmostEqual(summary["recall"], 0.8)
        self.assertAlmostEqual(summary["f1"], 0.8)
        self.assertAlmostEqual(summary["mean_matched_box_iou"], 0.8)
        self.assertAlmostEqual(summary["pck"], 0.75)
        self.assertAlmostEqual(summary["mean_normalised_keypoint_error"], 0.1)

    def test_threshold_parser_validates_range(self):
        self.assertEqual(_parse_thresholds("0.85,0.50,0.50"), (0.5, 0.85))
        with self.assertRaises(argparse.ArgumentTypeError):
            _parse_thresholds("1.1")


if __name__ == "__main__":
    unittest.main()
