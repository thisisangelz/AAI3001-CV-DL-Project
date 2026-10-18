import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from notebooks.compare_privi_trackers import evaluate_tracker_output


class TrackerOutputComparisonTests(unittest.TestCase):
    def test_saved_detections_are_evaluated_against_chimpact_identities(self) -> None:
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            root = Path(directory)
            labels = {
                "images": [
                    {"id": 1, "file_name": "clip/images/000000.jpg"},
                    {"id": 2, "file_name": "clip/images/000001.jpg"},
                ],
                "annotations": [
                    {
                        "image_id": 1,
                        "bbox_id_ori": "chimp-a",
                        "bbox": [0, 0, 10, 10],
                    },
                    {
                        "image_id": 2,
                        "bbox_id_ori": "chimp-a",
                        "bbox": [1, 0, 10, 10],
                    },
                ],
            }
            label_path = root / "clip.json"
            label_path.write_text(json.dumps(labels), encoding="utf-8")
            detection_path = root / "detections.csv"
            pd.DataFrame(
                [
                    {"frame": 0, "track_id": 7, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
                    {"frame": 10, "track_id": 7, "x1": 1, "y1": 0, "x2": 11, "y2": 10},
                ]
            ).to_csv(detection_path, index=False)

            metrics = evaluate_tracker_output(
                detection_path,
                label_path,
                method="calibrated_iou",
                video_id="clip",
            )

            self.assertEqual(metrics["ground_truth_tracks"], 1)
            self.assertEqual(metrics["predicted_tracks"], 1)
            self.assertEqual(metrics["track_count_error"], 0)
            self.assertEqual(metrics["id_switches"], 0)
            self.assertEqual(metrics["fragmentation"], 0)
            self.assertAlmostEqual(metrics["identity_f1"], 1.0)
            self.assertAlmostEqual(metrics["track_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
