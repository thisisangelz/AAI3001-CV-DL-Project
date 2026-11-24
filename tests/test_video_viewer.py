"""Small synthetic tests: no training, inference, held-out evaluation, or large export."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from notebooks.video_pipeline import viewer as api


def tiny_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    if not writer.isOpened():
        raise RuntimeError("The test requires OpenCV MJPEG support.")
    for frame in range(30):
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        image[:, :, 2] = frame * 6
        image[10:40, 10:30, 1] = 100
        writer.write(image)
    writer.release()


class ViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.video = cls.root / "tiny.avi"
        tiny_video(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.viewers = []
        self.rows = [{"video_id": "v", "video_path": self.video, "frame": f, "split": "val"}
                     for f in range(30)]
        self.rows[0].update(gt_boxes=[[10, 10, 30, 40]], gt_track_ids=["1"], gt_actions=[["eat", "rest"]])
        self.rows[10].update(gt_boxes=[], gt_track_ids=[], gt_actions=[])
        self.rows[20].update(gt_boxes=[[10, 10, 30, 40]], gt_track_ids=["1"], gt_actions=[["rest"]])
        self.dataset = api.dataset_from_manifest(self.rows, class_names={0: "object"},
                                                  action_names={1: "eat", 2: "rest"})
        self.records = [
            {"video_id": "v", "frame": 0, "boxes": [[10, 10, 30, 40], [60, 5, 80, 25]],
             "scores": [.9, .2], "gt_actions": [["fake"], ["fake"]], "gt_chimp_ids": ["GT1", "GT2"]},
            {"video_id": "v", "frame": 10, "boxes": [], "scores": []},
            {"video_id": "v", "frame": 20, "boxes": [], "scores": []}]
        self.pred = api.prediction_source_from_records(self.records, class_names={0: "object"})

    def tearDown(self):
        for viewer in self.viewers:
            viewer.close()

    def viewer(self, **kwargs):
        viewer = api.compare_video(dataset=self.dataset, sources={"Detector": self.pred},
                                   video_id="v", right="Detector", **kwargs)
        self.viewers.append(viewer)
        return viewer

    def test_import_has_no_ui_video_scan_write_or_tasks(self):
        module_name = "_isolated_viewer_import_test"
        module = types.ModuleType(module_name)
        code = compile(Path(api.__file__).read_text(encoding="utf-8"), api.__file__, "exec")
        sys.modules[module_name] = module
        try:
            with patch("cv2.VideoCapture", side_effect=AssertionError("video opened")), \
                 patch("pathlib.Path.iterdir", side_effect=AssertionError("scan")), \
                 patch("pathlib.Path.write_text", side_effect=AssertionError("write")), \
                 patch("asyncio.create_task", side_effect=AssertionError("task")), \
                 patch("IPython.display.display", side_effect=AssertionError("UI")):
                exec(code, module.__dict__)
            self.assertTrue(callable(module.compare_video))
        finally:
            sys.modules.pop(module_name)

    def test_coordinate_conversions(self):
        base = {"video_id": "v", "frame": 0, "boxes": [[20, 20, 60, 80]]}
        source = api.prediction_source_from_records([base], coordinate_space="resized",
                    coordinate_metadata={"original_size": [96, 64], "input_size": [192, 128]})
        self.assertEqual(source.frames["v", 0][0].xyxy, (10, 10, 30, 40))
        base["boxes"] = [[10/96, 10/64, 30/96, 40/64]]
        source = api.prediction_source_from_records([base], coordinate_space="normalized",
                                                    coordinate_metadata={"original_size": [96, 64]})
        self.assertEqual(source.frames["v", 0][0].xyxy, (10, 10, 30, 40))
        base["boxes"] = [[25, 27, 65, 87]]
        source = api.prediction_source_from_records([base], coordinate_space="resized",
                    coordinate_metadata={"original_size": [96, 64], "scale": [2, 2], "offset": [5, 7]})
        self.assertEqual(source.frames["v", 0][0].xyxy, (10, 10, 30, 40))
        with self.assertRaisesRegex(ValueError, "original_size"):
            api.prediction_source_from_records([base], coordinate_space="normalized")

    def test_validation_rejects_bad_records(self):
        bad = [
            {"boxes": [[2, 2, 1, 5]]}, {"boxes": [[0, 0, float("nan"), 5]]},
            {"boxes": [[1, 1, 3, 5]], "scores": []},
            {"boxes": [], "frame": 1.5},
            {"boxes": [[1, 1, 3, 5]], "scores": [float("inf")]},
            {"boxes": [[1, 1, 3, 5]], "class_ids": [3]},
            {"boxes": [[1, 1, 3, 5]], "track_ids": ["invented"]}]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                api.prediction_source_from_records([{"video_id": "v", "frame": 0, **fields}], class_names={0: "object"})
        source = api.prediction_source_from_records([{"video_id": "v", "frame": 40, "boxes": []}])
        with self.assertRaisesRegex(ValueError, "outside"):
            api.compare_video(dataset=self.dataset, sources={"bad": source})
        source = api.prediction_source_from_records([{"video_id": "v", "frame": 0, "boxes": [[0, 0, 100, 20]]}])
        with self.assertRaisesRegex(ValueError, "bounds"):
            api.compare_video(dataset=self.dataset, sources={"bad": source})
        source = api.prediction_source_from_records([{"video_id": "v", "frame": 0,
                    "boxes": [[1, 1, 10, 10]], "width": 48, "height": 32}])
        with self.assertRaisesRegex(ValueError, "dimensions disagree"):
            api.compare_video(dataset=self.dataset, sources={"bad": source})

    def test_subset_paths_and_per_object_actions(self):
        frame = {"video_id": "v", "video_path": "tiny.avi", "centre_frame": 0,
                 "gt_boxes": [[10, 10, 30, 40]], "gt_chimp_ids": ["1"]}
        with self.assertRaisesRegex(ValueError, "project_root"):
            api.dataset_from_manifest([frame])
        dataset = api.dataset_from_manifest(pd.DataFrame([frame]), project_root=self.root,
                    per_object_annotations=[{"video_id": "v", "centre_frame": 0, "bbox_xyxy": [10, 10, 30, 40],
                                             "chimp_id": "1", "action_ids": [1, 2]}],
                    action_names={1: "eat", 2: "rest"})
        self.assertEqual(dataset.selection["v"], frozenset({0}))
        self.assertEqual(dataset.ground_truth.frames["v", 0][0].actions, ("eat", "rest"))
        self.assertIsNone(dataset.ground_truth.at("v", 10)[0])
        selected = api.prediction_source_from_records(self.records, frame_manifest=[frame])
        self.assertEqual(set(selected.frames), {("v", 0)})

    def test_empty_unavailable_sparse_and_held(self):
        viewer = self.viewer()
        self.assertEqual(viewer.sources["ground_truth"].at("v", 10)[1], "explicitly annotated empty")
        self.assertEqual(self.pred.at("v", 10)[1], "processed; no outputs")
        self.assertEqual(self.pred.at("v", 9)[1], "not processed")
        self.assertEqual(viewer.sources["ground_truth"].at("v", 9)[1], "ground truth unavailable")
        self.assertEqual(viewer.available_frames(), [0, 10, 20])
        viewer.seek(9)
        self.assertFalse(viewer.diagnostics()["available"])
        viewer.configure(hold_max=9)
        rows = viewer.box_table()
        self.assertTrue(rows and all(r["approximate"] and r["label_frame"] == 0 for r in rows))
        self.assertFalse(viewer.diagnostics()["available"])
        viewer.seek(10)
        self.assertEqual(viewer.box_table(), [])  # Exact empty clears held boxes.
        viewer.configure(hold_max=2)
        viewer.seek(9)
        self.assertEqual(viewer.box_table(), [])

    def test_detector_threshold_counts_filters_and_error_navigation(self):
        viewer = self.viewer()
        self.assertEqual(tuple(viewer.diagnostics()[k] for k in ("TP", "FP", "FN")), (1, 0, 0))
        viewer.configure(confidence=.1, classes=("object",), ids=("ground_truth:1",))
        self.assertEqual(tuple(viewer.diagnostics()[k] for k in ("TP", "FP", "FN")), (1, 1, 0))
        viewer.configure(ids=())
        self.assertEqual(viewer.jump_error("FN"), 20)
        self.assertEqual(viewer.jump_error("FP", -1), 0)
        viewer.configure(confidence=.95)
        self.assertEqual(tuple(viewer.diagnostics()[k] for k in ("TP", "FP", "FN")), (0, 0, 1))

    def test_gt_and_predicted_actions_and_ids_stay_separate(self):
        viewer = self.viewer()
        gt, pred = [r for r in viewer.box_table() if r["source"] == "ground_truth"][0], [
            r for r in viewer.box_table() if r["source"] == "Detector"][0]
        self.assertEqual(gt["track_id"], "1")
        self.assertEqual(gt["actions"], ("eat", "rest"))
        self.assertIsNone(pred["track_id"])
        self.assertEqual(pred["actions"], ())
        genuine = api.prediction_source_from_records([{"video_id": "v", "frame": 0, "track_boxes": [[10, 10, 30, 40]],
                    "track_ids": ["1"], "track_scores": [.1], "actions": [["eat", "rest"]], "action_scores": [[.7, .6]]}], kind="tracker")
        other = api.compare_video(dataset=self.dataset, sources={"Tracker": genuine}, right="Tracker")
        self.viewers.append(other)
        self.assertEqual(other.diagnostics()["TP"], 1)
        other.configure(tracker_score=.9)
        self.assertFalse(any(r["source"] == "Tracker" for r in other.box_table()))
        self.assertEqual(other.diagnostics()["TP"], 1)  # Display filtering cannot change matching/association.
        a, b = self.dataset.ground_truth.frames["v", 0][0], genuine.frames["v", 0][0]
        self.assertNotEqual(other._colour_key("ground_truth", a, other._settings()),
                            other._colour_key("Tracker", b, other._settings()))

    def test_track_csv_explicit_zero_output_coverage(self):
        path = self.root / "tracks.csv"
        path.write_text("video_id,frame,track_id,x1,y1,x2,y2,score,matched_ground_truth_chimp_id\n"
                        "v,0,17,10,10,30,40,0.1,do-not-copy\n", encoding="utf-8")
        unknown = api.load_track_csv(path)
        self.assertIn("coverage unknown", unknown.at("v", 10)[1])
        known = api.load_track_csv(path, processed_frames=self.pred)
        self.assertEqual(known.at("v", 10), ((), "processed; no outputs"))
        self.assertEqual(known.frames["v", 0][0].identity, "17")
        self.assertEqual(known.frames["v", 0][0].actions, ())

    def test_detector_cache_ignores_gt_and_keeps_identity(self):
        path = self.root / "cache.json"
        path.write_text(json.dumps({"metadata": {"checkpoint_sha256": "abc"}, "records": self.records}), encoding="utf-8")
        source = api.load_detector_cache(path)
        self.assertEqual(source.metadata["checkpoint_sha256"], "abc")
        self.assertEqual(source.frames["v", 0][0].actions, ())
        self.assertIsNone(source.frames["v", 0][0].identity)

    def test_multiclass_matching_uses_compatible_classes(self):
        dataset = api.dataset_from_manifest([{**self.rows[0], "gt_class_ids": [0]}], class_names={0: "A", 1: "B"})
        source = api.prediction_source_from_records([{"video_id": "v", "frame": 0, "boxes": [[10, 10, 30, 40]],
                                                      "class_ids": [1], "scores": [.9]}], class_names={0: "A", 1: "B"})
        viewer = api.compare_video(dataset=dataset, sources={"Model": source}, right="Model")
        self.viewers.append(viewer)
        self.assertEqual(tuple(viewer.diagnostics()[k] for k in ("TP", "FP", "FN")), (0, 1, 1))

    def test_unscored_predictions_and_incomplete_class_mapping_are_explicit(self):
        source = api.prediction_source_from_records([{"video_id": "v", "frame": 0, "boxes": [[10, 10, 30, 40]]}])
        viewer = api.compare_video(dataset=self.dataset, sources={"Unscored": source}, right="Unscored")
        self.viewers.append(viewer)
        self.assertIn("unscored boxes kept", viewer.status.value)
        dataset = api.dataset_from_manifest([{**self.rows[0], "gt_class_ids": [0]}])
        ambiguous = api.compare_video(dataset=dataset, sources={"Unknown": source}, right="Unknown")
        self.viewers.append(ambiguous)
        self.assertFalse(ambiguous.diagnostics()["available"])

    def test_decode_once_scaling_crop_and_handle_cleanup(self):
        viewer = self.viewer()
        with patch.object(viewer, "_decode", wraps=viewer._decode) as decode:
            viewer.refresh()
            self.assertEqual(decode.call_count, 1)
        rendered, _, _ = viewer._render(viewer._decode(0), 0, viewer._settings())
        self.assertEqual(rendered.shape[1], 192)  # Never upscale the tiny video.
        viewer.seek(7)
        self.assertAlmostEqual(float(viewer._decode(7)[:, :, 2].mean()), 42, delta=4)
        viewer.seek(0)
        crop, metadata = viewer.inspect_box("Detector", margin=0)
        self.assertEqual(crop.shape[:2], (30, 20))
        self.assertEqual(metadata["crop_xyxy"], (10, 10, 30, 40))
        viewer.set_colour("Detector", 0, "#ff00aa")
        cap = viewer._cap
        viewer.close()
        viewer.close()
        self.assertFalse(cap.isOpened())
        self.assertIsNone(viewer._play_task)

    def test_screenshot_and_reproducible_metadata(self):
        viewer = self.viewer(output_dir=self.root / "out")
        path = viewer.screenshot()
        data = json.loads(path.with_suffix(".png.json").read_text())
        self.assertEqual(data["panels"], ["ground_truth", "Detector"])
        self.assertEqual(data["frame_range_half_open"], [0, 1])
        self.assertFalse(data["approximate_overlays_used"])
        self.assertIn("confidence", data["settings"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            viewer.screenshot(path)
        viewer.configure(hold_max=9)
        viewer.seek(5)
        held = viewer.screenshot()
        metadata = json.loads(held.with_suffix(".png.json").read_text())
        self.assertTrue(metadata["approximate_overlays_used"])
        self.assertEqual(metadata["dataset"]["class_names"], {"0": "object"})
        explicit = viewer.screenshot(frame=8)
        self.assertIn("__f000008__", explicit.name)
        self.assertEqual(json.loads(explicit.with_suffix(".png.json").read_text())["frame_range_half_open"], [8, 9])

    def test_missing_source_not_substituted_and_state_is_instance_specific(self):
        absent = api.prediction_source_from_records([], name="No predictions")
        viewer = api.compare_video(dataset=self.dataset, sources={"Missing": absent}, right="Missing")
        self.viewers.append(viewer)
        self.assertEqual(viewer.controls["right"].value, "Missing")
        self.assertIn("not processed", viewer.status.value)
        self.assertFalse(viewer.diagnostics()["available"])
        a, b = self.viewer(), self.viewer()
        a.set_colour("Detector", 0, "#abcdef")
        a.configure(confidence=.2, hold_max=9)
        self.assertEqual(b.controls["confidence"].value, .5)
        self.assertFalse(b._colours)

    @unittest.skipUnless(importlib.util.find_spec("imageio_ffmpeg"), "Optional MP4 encoder")
    def test_sparse_export_requires_explicit_raw_gap_permission(self):
        dataset = api.dataset_from_manifest([self.rows[0], self.rows[10]], class_names={0: "object"})
        source = api.prediction_source_from_records(self.records, frame_manifest=[self.rows[0], self.rows[10]])
        viewer = api.compare_video(dataset=dataset, sources={"Model": source}, right="Model",
                                   output_dir=self.root / "sparse-out")
        self.viewers.append(viewer)
        with self.assertRaisesRegex(ValueError, "sparse"):
            viewer.export_clip(start_frame=0, end_frame=3)
        path = viewer.export_clip(start_frame=0, end_frame=3, include_unselected_frames=True)
        metadata = json.loads(path.with_suffix(".mp4.json").read_text())
        self.assertTrue(metadata["unselected_raw_frames_included"])
        self.assertFalse(metadata["approximate_overlays_used"])

    @unittest.skipUnless(importlib.util.find_spec("imageio_ffmpeg"), "Optional MP4 encoder")
    def test_tiny_export_source_timing_and_cancel(self):
        viewer = self.viewer(output_dir=self.root / "out")
        path = viewer.export_clip(start_frame=0, end_frame=3)
        cap = cv2.VideoCapture(str(path))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
        self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 10)
        cap.release()
        with self.assertRaises(InterruptedError):
            viewer.export_clip(self.root / "cancelled.mp4", start_frame=0, end_frame=3, cancel=lambda: True)
        self.assertFalse((self.root / "cancelled.mp4").exists())

    def test_chimpact_singleton_dimensions_actions_and_verified_empty(self):
        root = self.root / "chimp"
        (root / "videos_full").mkdir(parents=True, exist_ok=True)
        (root / "labels").mkdir(exist_ok=True)
        shutil.copyfile(self.video, root / "videos_full/v.avi")
        (root / "action_list.txt").write_text('item { id: 1 name: "eat" }\nitem { id: 2 name: "rest" }')
        payload = {"images": [{"id": i, "width": [96], "height": 64, "file_name": f"v/images/{i:06d}.jpg",
                               "box_cnt": 0 if i == 1 else 1} for i in range(3)],
                   "annotations": [{"image_id": 0, "bbox": [10, 10, 20, 30], "bbox_id": 9,
                                    "bbox_id_ori": "uuid", "behaviors": [0, 1]}]}
        label = root / "labels/v.json"
        label.write_text(json.dumps(payload))
        dataset = api.dataset_from_chimpact(root, video_ids=["v"])
        self.assertEqual(dataset.ground_truth.frames["v", 0][0].actions, ("eat", "rest"))
        self.assertEqual(dataset.ground_truth.frames["v", 0][0].identity, "uuid")
        self.assertEqual(dataset.ground_truth.frames["v", 10], ())
        self.assertIsNone(dataset.ground_truth.at("v", 20)[0])
        self.assertIsNone(dataset.selection["v"])
        self.assertTrue(dataset.metadata["notes"])
        payload["images"][0]["width"] = [100]
        label.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "disagree"):
            api.dataset_from_chimpact(root, video_ids=["v"])


class PlaybackTests(unittest.IsolatedAsyncioTestCase):
    async def test_slow_preview_yields_for_pause_and_settings_without_catchup_bursts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'slow.avi';tiny_video(path)
            dataset=api.dataset_from_manifest([],videos={'v':path})
            viewer=api.compare_video(dataset=dataset,left='raw',right='raw',speed=2.)
            original=viewer.seek;renders=[]
            def slow_seek(frame,**kwargs):
                renders.append(frame)
                time.sleep(.04)  # Simulate decoding/rendering three panels.
                return original(frame,**kwargs)
            try:
                with patch.object(viewer,'seek',side_effect=slow_seek):
                    viewer.play_button.click()
                    loop=asyncio.get_running_loop()
                    loop.call_later(.23,lambda:viewer.controls['confidence'].set_trait('value',.75))
                    loop.call_later(.42,viewer.play_button.click)
                    await asyncio.sleep(.65)
                    self.assertEqual(viewer.controls['confidence'].value,.75)
                    self.assertIsNone(viewer._play_task)
                    self.assertGreaterEqual(len(renders),1)
                    self.assertLessEqual(len(renders),3)
                    stopped=viewer.frame
                    await asyncio.sleep(.15)
                    self.assertEqual(viewer.frame,stopped)
            finally:viewer.close()

    async def test_source_timing_pause_video_change_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.avi"
            tiny_video(path)
            dataset = api.dataset_from_manifest([], videos={"a": path, "b": path})
            viewer = api.compare_video(dataset=dataset, left="raw", right="raw", play_step=10)
            try:
                viewer.play()
                await asyncio.sleep(.15)
                self.assertEqual(viewer.frame, 0)  # Ten frames at 10 FPS require one second.
                cap = viewer._cap
                viewer.select_video("b")
                self.assertFalse(cap.isOpened())
                self.assertIsNone(viewer._play_task)
                viewer.configure(play_step=1, speed=2.)
                viewer.play()
                await asyncio.sleep(.15)
                self.assertGreater(viewer.frame, 0)
                viewer.pause()
                stopped = viewer.frame
                await asyncio.sleep(.1)
                self.assertEqual(viewer.frame, stopped)
                viewer.close()
                self.assertIsNone(viewer._cap)
                self.assertIsNone(viewer._play_task)
            finally:
                viewer.close()


if __name__ == "__main__":
    unittest.main()
