"""Stage evidence must distinguish geometric coverage, unique matches and filtering."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from video_pipeline import detector_stage_diagnostic as diag


def trace(gt, before, after, selected):
    def stage(boxes):
        return dict(boxes=boxes, scores=[.8] * len(boxes))
    return dict(case_id="D1", sample_id="sample", video_id="source/video", centre_frame=10,
        is_focus=True, gt_boxes=gt, width=100, height=100, stages={
            "rpn_all": stage(before), "roi_decoded_all": stage(before),
            "roi_before_nms": stage(before), "roi_after_nms_uncapped": stage(after),
            "final_native_floor": stage(after), "final_conf_0.90": stage(selected)})


class DiagnosticTests(unittest.TestCase):
    def test_one_shared_box_does_not_count_as_two_detections(self):
        box = [[0, 0, 30, 20]]
        record = trace([[0, 0, 20, 20], [10, 0, 30, 20]], box, box, box)
        rows, _ = diag.score_trace(record)
        self.assertEqual(rows[-1]["covered_50"], 2)
        self.assertEqual(rows[-1]["matched_50"], 1)

    def test_NMS_loss_and_confidence_loss_are_distinct(self):
        gt = [[0, 0, 20, 20], [50, 50, 70, 70]]
        _, details = diag.score_trace(trace(gt, gt, gt[:1], []))
        self.assertFalse(details[0]["coverage_lost_at_final_NMS"])
        self.assertTrue(details[0]["coverage_lost_at_final_conf_0.90"])
        self.assertTrue(details[1]["coverage_lost_at_final_NMS"])
        self.assertFalse(details[1]["coverage_lost_at_final_conf_0.90"])

    def test_selection_uses_source_order_and_always_keeps_focus(self):
        rows = pd.DataFrame([dict(video_id="video", centre_frame=i, split="val", sample_id=str(i))
                             for i in range(10)])
        first = diag.select_frames(rows, {"D1": ("video", 4)}, 3)
        second = diag.select_frames(rows.sample(frac=1, random_state=7), {"D1": ("video", 4)}, 3)
        self.assertEqual(first.centre_frame.tolist(), [0, 4, 9])
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(diag.select_frames(rows, {"D1": ("video", 4)}, 0).centre_frame.tolist(), [4])
        with self.assertRaisesRegex(ValueError, "validation only"):
            diag.select_frames(rows.assign(split="test"), {"D1": ("video", 4)}, 3)

    def test_hooks_are_removed_if_the_forward_pass_fails(self):
        model = torch.nn.Module()
        model.transform = torch.nn.Identity()
        model.backbone = torch.nn.Identity()
        model.rpn = torch.nn.Identity()
        model.roi_heads = torch.nn.Module()
        model.roi_heads.box_predictor = torch.nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "failed forward"):
            with diag._capture(model):
                self.assertEqual(len(model.backbone._forward_hooks), 1)
                raise RuntimeError("failed forward")
        for module in (model.transform, model.backbone, model.rpn, model.roi_heads.box_predictor):
            self.assertEqual(len(module._forward_hooks), 0)

    def test_report_can_be_rebuilt_from_saved_traces_including_empty_GT(self):
        for gt in ([[0, 0, 20, 20]], []):
            with self.subTest(gt=gt), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                record = trace(gt, gt, gt, gt)
                record.update(source_id="source", component_uid="source/group", split="val",
                              native_output_parity_verified=True)
                identity = dict(frames=[dict(case_id="D1", sample_id="sample")],
                                checkpoint_sha256="selected-checkpoint")
                report_id = diag.bench.rf.digest(identity)
                record["report_id"] = report_id
                diag.bench.atomic_json(identity, directory / "identity.json")
                path = diag._frame_path(directory, record)
                diag.bench.atomic_json(record, path)
                before = path.read_bytes()
                result = diag.load_report(directory)
                with patch.object(diag.bench, "atomic_json", side_effect=AssertionError("Rewrote identical JSON")):
                    diag.load_report(directory)
                self.assertTrue(result["status"]["complete"])
                self.assertEqual(path.read_bytes(), before)
                self.assertTrue((directory / "gt_diagnostics.csv").is_file())
                exported = json.loads((directory / "roi_before_nms_predictions.json").read_text())
                self.assertEqual(exported["records"][0]["gt_boxes"], gt)


if __name__ == "__main__":
    unittest.main()
