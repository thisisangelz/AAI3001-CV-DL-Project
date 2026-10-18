import json
import tempfile
import unittest
from pathlib import Path

from privi.fusion_baseline import (
    ObjectDetectionIndex,
    aggregate_statistics,
    canonical_object_label,
    iter_observations,
)


class FusionBaselineTests(unittest.TestCase):
    def test_canonical_object_labels(self):
        self.assertEqual(canonical_object_label("rope rope"), "rope_hose")
        self.assertEqual(canonical_object_label("cloth blanket"), "bedding_sack")
        self.assertEqual(canonical_object_label("puzzle feeder"), "puzzle_feeder")
        self.assertEqual(canonical_object_label("wire mesh net"), "net_mesh")
        self.assertIsNone(canonical_object_label("chimpanzee"))

    def test_join_features_and_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            label_path = Path(directory) / "synthetic_video.json"
            payload = {
                "images": [
                    {"id": 0, "width": [100], "height": 100, "file_name": "synthetic_video/images/000000.jpg"},
                    {"id": 1, "width": 100, "height": 100, "file_name": "synthetic_video/images/000001.jpg"},
                ],
                "annotations": [
                    {
                        "id": 0, "image_id": 0, "bbox_id": 7, "bbox": [10, 10, 30, 40],
                        "keypoints": [20, 20, 2] * 16, "behaviors": [6],
                    },
                    {
                        "id": 2, "image_id": 0, "bbox_id": 8, "bbox": [60, 10, 20, 30],
                        "keypoints": [65, 20, 2] * 16, "behaviors": [2],
                    },
                    {
                        "id": 1, "image_id": 1, "bbox_id": 7, "bbox": [12, 10, 30, 40],
                        "keypoints": [22, 20, 2] * 16, "behaviors": [6],
                    },
                ],
            }
            label_path.write_text(json.dumps(payload), encoding="utf-8")
            objects = ObjectDetectionIndex(
                {
                    "synthetic_video.mp4": [
                        {"frame": 0, "label": "rope rope", "confidence": 0.8, "bbox": [19, 19, 25, 25]},
                        {"frame": 15, "label": "rope", "confidence": 0.7, "bbox": [21, 19, 25, 25]},
                    ]
                }
            )
            rows = list(iter_observations(label_path, objects))

        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].labels, ("manipulating object",))
        self.assertEqual(rows[0].objects[0].label, "rope_hose")
        self.assertTrue(rows[0].objects[0].contact)
        self.assertEqual(rows[0].social_partner, "8")
        self.assertEqual(rows[0].features["motion_available"], 0.0)
        self.assertEqual(rows[2].features["motion_available"], 1.0)
        self.assertGreater(rows[2].features["motion_speed"], 0.0)

        selected = [rows[0], rows[2]]
        stats = aggregate_statistics(selected, [row.labels for row in selected])
        self.assertEqual(stats["actions"][0]["estimated_seconds"], 0.8)
        self.assertEqual(stats["objects"][0]["relation"], "interacting")
        self.assertEqual(stats["objects"][0]["estimated_seconds"], 0.8)


if __name__ == "__main__":
    unittest.main()
