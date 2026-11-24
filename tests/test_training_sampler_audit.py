"""Native selection, rejected-proposal accounting, state recovery and figure export."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_pipeline import training_sampler_audit as audit
from video_pipeline import mobilenet_boxquality as q, detector_benchmark as bench
from video_pipeline.pilot import rng_state
from test_mobilenet_boxquality import TinyAdapter, fixture


class SamplerAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_native_losses_indices_and_bn_rng_restored_for_both_objectives(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            data = q.VerifiedFrames(context["train"].iloc[:2], 32, ledger=context["ledger"])
            images, boxes, _ = bench.collate([data[0], data[1]])
            for arm in q.ARMS:
                adapter = q.build_adapter(context, arm=arm, training=True)
                before = q.state_fingerprint(adapter.model.state_dict())
                rng_before = torch.random.get_rng_state().clone()
                records = audit.trace_batch(adapter, images, boxes, seed=17)
                self.assertEqual(q.state_fingerprint(adapter.model.state_dict()), before)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
                self.assertTrue(adapter.model.training)
                self.assertNotIn("select_training_samples", adapter.model.roi_heads.__dict__)
                for record in records:
                    self.assertTrue(record["unobserved_forward_loss_parity_verified"])
                    self.assertEqual(sum(r["stage_reason"] == "roi_pool" for r in record["rpn_rows"]) + len(record["gt_boxes"]), len(record["roi_rows"]))
                    self.assertEqual(len(set(r["candidate_id"] for r in record["roi_rows"])), len(record["roi_rows"]))
                    for row in record["roi_rows"]:
                        if row["classification_loss_used"]:
                            self.assertIsNotNone(row["foreground_score"])
                            if row["label"] == 0: self.assertEqual(row["loss_target"], 0.)
                            if arm == "native_ce" and row["label"] == 1: self.assertEqual(row["loss_target"], 1.)
                        else:
                            self.assertIsNone(row["foreground_score"])
                            self.assertIsNone(row["refined_box"])

    def test_random_quota_and_foreground_background_are_separate_from_quality(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            data = q.VerifiedFrames(context["train"].iloc[:2], 32, ledger=context["ledger"])
            images, boxes, _ = bench.collate([data[0], data[1]])
            adapter = q.build_adapter(context, arm="quality_ce", training=True)
            adapter.model.roi_heads.fg_bg_sampler.batch_size_per_image = 2
            adapter.model.roi_heads.fg_bg_sampler.positive_fraction = .5
            records = audit.trace_batch(adapter, images, boxes, seed=42)
            for r in records:
                self.assertLessEqual(sum(x["classification_loss_used"] for x in r["roi_rows"]), 2)
                self.assertTrue(any(x["stage_reason"].startswith("not_sampled") for x in r["roi_rows"]))
                self.assertTrue(any(x["origin"] == "appended_gt" for x in r["roi_rows"]))

    def test_hooks_and_model_state_restore_after_a_forward_exception(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            adapter = q.build_adapter(context, arm="quality_ce", training=True)
            before = q.state_fingerprint(adapter.model.state_dict())
            original_nms = audit.box_ops.batched_nms
            with patch.object(adapter.model.roi_heads.box_predictor, "forward", side_effect=RuntimeError("deliberate")):
                with self.assertRaisesRegex(RuntimeError, "deliberate"):
                    audit.trace_batch(adapter, torch.zeros(2, 3, 32, 32), [torch.empty(0, 4)]*2, seed=0)
            self.assertEqual(q.state_fingerprint(adapter.model.state_dict()), before)
            self.assertIs(audit.box_ops.batched_nms, original_nms)
            self.assertNotIn("filter_proposals", adapter.model.rpn.__dict__)

    def test_geometry_is_only_a_multi_gt_flag_and_empty_gt_is_supported(self):
        boxes = torch.tensor([[0., 0., 20., 10.]])
        gt = torch.tensor([[0., 0., 10., 10.], [10., 0., 20., 10.]])
        record = audit.geometry(boxes, gt, .5)[0]
        self.assertTrue(record["potential_multi_gt"])
        self.assertEqual(record["covered_gt_indices"], [0, 1])
        self.assertFalse(audit.geometry(boxes, torch.empty(0, 4), .5)[0]["potential_multi_gt"])

    def test_resumable_artifacts_rendering_and_train_only_guard(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            q.train(context, "quality_ce", to_epoch=1)
            baseline_before = (context["source"] / "best.pt").read_bytes()
            selected_ids = context["train"].sample_id.tolist()
            plan = audit.prepare(context, epoch=1, settings=dict(frames_per_source=2, repeats=1), sample_ids=selected_ids)
            first = audit.run(plan, max_new_batches=1)
            self.assertFalse(first["status"]["complete"])
            path = next((plan["directory"] / "traces").glob("*.json"))
            original = path.read_bytes()
            final = audit.run(plan)
            self.assertTrue(final["status"]["complete"])
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(len(final["summary"]), 8)
            reopened = audit.load_latest(context["run_dir"])
            self.assertTrue(reopened["status"]["no_optimizer"])
            trace_id = final["summary"].iloc[0].trace_id
            record = audit.read_trace(final, trace_id)
            import matplotlib
            matplotlib.use("Agg")
            figure = audit.render_overview(final, trace_id, max_boxes=3)
            self.assertTrue(figure["png"].is_file() and figure["svg"].is_file())
            detail = audit.render_detail(final, trace_id, record["roi_rows"][0]["candidate_id"])
            self.assertTrue(detail["png"].is_file())
            rejected = next(r for r in record["rpn_rows"] if r["stage_reason"] != "roi_pool")
            self.assertTrue(audit.render_detail(final, trace_id, rejected["candidate_id"], scope="RPN")["svg"].is_file())
            self.assertEqual(set(audit.export_box_tables(final, trace_id)), {"rpn", "roi"})
            self.assertEqual((context["source"] / "best.pt").read_bytes(), baseline_before)
            with self.assertRaisesRegex(ValueError, "TRAIN"):
                audit.prepare(context, epoch=1, sample_ids=context["val"].sample_id.tolist())


if __name__ == "__main__":
    unittest.main()
