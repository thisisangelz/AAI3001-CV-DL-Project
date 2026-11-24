"""Small annotation-import and viewer checks; no models or inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

import cv2
import numpy as np

from notebooks.video_pipeline import viewer as viewer_api
from notebooks.video_pipeline.chimpbehave_review import (
    ChimpBehaveReviewCatalog, ChimpBehaveReviewWorkbench,
    FRIEND1, FRIEND2, ORIGINAL, expand_region, submitted_tasks,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def region():
    return {"id": "extra", "type": "videorectangle", "value": {"framesCount": 6, "labels": ["chimpanzee"], "sequence": [
        {"frame": 1, "enabled": True, "x": 10, "y": 10, "width": 20, "height": 20},
        {"frame": 3, "enabled": False, "x": 30, "y": 10, "width": 20, "height": 20},
        {"frame": 5, "enabled": True, "x": 50, "y": 10, "width": 20, "height": 20}]}}


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        base = cls.root / "data/chimp_merge_v3"
        base.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "data/chimp_merge_v3/merge_core.py", base / "merge_core.py")
        build = base / "builds/test"
        build.mkdir(parents=True)
        write_json(base / "CURRENT.json", {"relative_build_path": "builds/test"})
        cols = ["video_uid", "native_video_id", "relative_path", "source_group", "split", "width", "height", "frame_count", "fps_num", "fps_den", "annotation_path", "annotation_sha256", "extra_json", "source_id"]
        with sqlite3.connect(build / "manifest.sqlite") as db:
            db.execute("CREATE TABLE videos (" + ",".join(cols) + ")")
            for vid, first in (("Review1_0_5", 0), ("Review2_10_15", 10)):
                rel = f"chimpbehave/original/{vid}.avi"
                path = cls.root / "data" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 64))
                if not writer.isOpened():
                    raise RuntimeError("Test needs OpenCV MJPEG support.")
                for _ in range(6):
                    writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
                writer.release()
                ann_rel = f"chimpbehave/bboxes/{vid}_bboxes.json"
                ann = cls.root / "data" / ann_rel
                write_json(ann, [{"frame_id": f, "track_bboxes": [[[0.0, 10, 10, 30, 40, .9]]]} for f in range(6)])
                digest = hashlib.sha256(ann.read_bytes()).hexdigest()
                if first == 0:
                    cls.annotation_sha = digest
                values = [f"chimpbehave/{vid}", vid, rel, f"chimpbehave/Review{first}", "train", 96, 64, 6, 25, 1,
                          ann_rel, digest, json.dumps({"parent_first": first, "parent_last": first + 5, "segment_label": "sitting"}), "chimpbehave"]
                db.execute("INSERT INTO videos VALUES (" + ",".join("?" for _ in values) + ")", values)
        incoming = cls.root / "data/chimp_merge_v4"
        uid = "chimpbehave/Review1_0_5"
        common = {"video_uid": uid, "status": "approved", "author": "reviewer", "reason": "Reviewed frame", "base_annotation_sha256": cls.annotation_sha}
        write_json(incoming / "friend1_corrections.json", {"schema_version": 1, "patches": [
            {**common, "patch_id": "add", "operation": "add_instance", "frame_index": 0,
             "instance_key": "extra", "track_local_id": None, "bbox_xyxy": [50, 10, 70, 30], "native_labels": []},
            {**common, "patch_id": "coverage", "operation": "set_frame_coverage", "frame_index": 0, "expected_scope": "focal_only", "scope": "full_scene_reviewed"}]})
        write_json(incoming / "friend1_reviews.json", {"sources": {}, "videos": {}, "frames": {
            uid + "/f0000000": {"alignment_approved": True, "full_scene_approved": True}}})
        result = [region(), {"type": "choices", "id": "extra", "from_name": "action", "value": {"choices": ["walking"]}},
                  {"type": "textarea", "id": "extra", "value": {"text": ["1-6: walking?"]}}]
        task = {"data": {"original_video_id": "Review2_10_15", "frame_count": 6, "fps": 25, "batch_key": "yc_batch_001"},
                "annotations": [{"id": 1, "was_cancelled": False, "updated_at": "2026-11-08", "result": result,
                                 "prediction": {"result": [{"fake_prediction_should_be_ignored": True}]}}]}
        write_json(incoming / "friend2_batch_001_reviewed.json", [task])
        write_json(incoming / "friend2_batch_016_reviewed.json", [task])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.catalog = ChimpBehaveReviewCatalog(self.root)
        self.open_viewers = []

    def tearDown(self):
        for view in self.open_viewers:
            view.close()

    def test_interpolation_offset_and_visibility_boundaries(self):
        expanded = list(expand_region(region(), 6, 100, 100))
        self.assertEqual([frame for frame, _, _ in expanded], [0, 1, 4, 5])
        self.assertEqual(expanded[1][1], (20, 10, 40, 30))
        self.assertEqual([stored for _, _, stored in expanded], [True, False, True, False])
        invalid = region()
        invalid["value"]["sequence"][0]["frame"] = 0
        with self.assertRaisesRegex(ValueError, "positions 1..N"):
            list(expand_region(invalid, 6, 100, 100))

    def test_duplicate_exports_and_prediction_payload_are_not_animals(self):
        self.assertEqual(self.catalog.duplicates, 1)
        self.assertEqual(len(self.catalog.rows()), 2)
        self.assertEqual(len(self.catalog.matching("Friend 2 · all")), 1)
        dataset, sources, details = self.catalog.load_video("Review2_10_15")
        self.assertEqual(len(sources[FRIEND2].frames["Review2_10_15", 0]), 1)
        self.assertEqual(sources[FRIEND2].frames["Review2_10_15", 0][0].actions, ("walking",))
        self.assertEqual(sources[FRIEND2].frames["Review2_10_15", 2], ())
        self.assertEqual(sources[FRIEND2].at("Review2_10_15", 2)[1], "no boxes in submitted annotation")
        self.assertEqual(details["notes"][0]["text"], ["1-6: walking?"])
        self.assertEqual(dataset.ground_truth.frames, {})

    def test_friend1_combines_focal_and_extra_without_extending_approval(self):
        _, sources, details = self.catalog.load_video("Review1_0_5")
        self.assertEqual(len(sources[ORIGINAL].frames["Review1_0_5", 0]), 1)
        self.assertEqual(len(sources[FRIEND1].frames["Review1_0_5", 0]), 2)
        self.assertEqual(len(sources[FRIEND1].frames["Review1_0_5", 1]), 1)
        self.assertEqual(details["approved_frames"], {0})
        self.assertIsNone(sources[FRIEND1].frames["Review1_0_5", 0][1].identity)
        self.assertEqual(self.catalog.rows()[0]["explicitly_approved_frames"], 1)

    def test_cancelled_annotations_are_rejected(self):
        path = self.root / "cancelled.json"
        write_json(path, [{"data": {"original_video_id": "v"}, "annotations": [{"was_cancelled": True, "result": []}]}])
        with self.assertRaisesRegex(ValueError, "non-cancelled"):
            submitted_tasks([path])

    def test_workbench_switching_preserves_appearance_and_raw_panels(self):
        workbench = ChimpBehaveReviewWorkbench(self.catalog, video_id="Review1_0_5")
        self.open_viewers.append(workbench)
        self.assertEqual(workbench.viewer.controls["left"].value, ORIGINAL)
        self.assertEqual(workbench.viewer.controls["right"].value, FRIEND1)
        workbench.viewer.configure(show_actions=False, show_ids=False, left="raw")
        old = workbench.viewer
        workbench.select_video("Review2_10_15").seek(1)
        self.assertTrue(old._closed)
        self.assertEqual(workbench.viewer.controls["left"].value, "raw")
        self.assertEqual(workbench.viewer.controls["right"].value, FRIEND2)
        self.assertFalse(workbench.viewer.controls["show_actions"].value)
        self.assertIn("interpolated boxes", workbench.detail_html.value)
        self.assertFalse(workbench.viewer.diagnostics()["available"])
        workbench.jump_review_frame(1)
        self.assertEqual(workbench.viewer.frame, 2)  # Disabled key is still a review boundary.
        self.assertNotIn("ground_truth", [v for _, v in workbench.viewer.controls["left"].options])

    def test_action_toggle_changes_labels_not_annotations_or_boxes(self):
        workbench = ChimpBehaveReviewWorkbench(self.catalog, video_id="Review2_10_15")
        self.open_viewers.append(workbench)
        view = workbench.viewer
        before = view.box_table()
        shown = view.image.value
        view.configure(show_actions=False)
        self.assertNotEqual(shown, view.image.value)
        self.assertEqual(before, view.box_table())
        view.configure(text="Concise")
        self.assertFalse(view.controls["show_actions"].value)
        view.configure(text="Full")
        self.assertTrue(view.controls["show_actions"].value)
        view.configure(show_actions=False)
        self.assertEqual(before, view.box_table())


if __name__ == "__main__":
    unittest.main()
