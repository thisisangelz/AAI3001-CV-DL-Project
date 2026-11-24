"""Loss semantics, unchanged inference, exact CPU recovery and cache provenance."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.ops import MultiScaleRoIAlign

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from video_pipeline import mobilenet_boxquality as q
from video_pipeline import mobilenet_boxquality_eval as ev
from video_pipeline import detector_benchmark as bench, detector_compat as compat
from video_pipeline.comparison import detection_counts


class TinyBackbone(nn.Module):
    out_channels = 8

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU())

    def forward(self, x):
        return {"0": self.body(x)}


class TinyAdapter(bench.Adapter):
    """Real Faster R-CNN operations with a tiny backbone for fast recovery tests."""
    def __init__(self, key, config, weight=None, *, pretrained=False, device="cpu"):
        self.config, self.device, self.family = config, torch.device(device), "fasterrcnn"
        self.spec = bench.MODELS[key]
        self.model = FasterRCNN(TinyBackbone(), num_classes=None,
            min_size=config["resolution"], max_size=config["resolution"],
            rpn_anchor_generator=AnchorGenerator(((8, 16, 32),), ((.5, 1., 2.),)),
            box_roi_pool=MultiScaleRoIAlign(["0"], 2, 2), box_head=TwoMLPHead(8*2*2, 16),
            box_predictor=FastRCNNPredictor(16, 2), rpn_pre_nms_top_n_train=30,
            rpn_pre_nms_top_n_test=30, rpn_post_nms_top_n_train=12, rpn_post_nms_top_n_test=12,
            box_batch_size_per_image=16, box_score_thresh=config["min_score"], box_detections_per_img=10).to(self.device)
        if pretrained:
            self.model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))


def fixture(root, *, control_method="native_ce", train_arms=None, epoch0=False):
    project = Path(root)
    suite = project / "notebooks/work/comparison"
    source = suite / "models/fasterrcnn_mobile"
    source.mkdir(parents=True)
    config = deepcopy(bench.DEFAULTS) | dict(resolution=32)
    if epoch0:
        config.update(max_epochs=4, effective_batch=4, draws_per_epoch=8, stop_after_epoch=1,
                      patience=2, lr_drop_epoch=1, val_batch=2)
    with torch.random.fork_rng():
        torch.manual_seed(123)
        model = TinyAdapter("fasterrcnn_mobile", config).model
    q.atomic_save(dict(model=model.state_dict(), epoch=20), source / "best.pt")
    pretrained = source / "pretrained.pt"
    with torch.random.fork_rng():
        torch.manual_seed(42)
        initial = TinyAdapter("fasterrcnn_mobile", config).model
    q.atomic_save(initial.state_dict(), pretrained)
    q.stage._write_json(dict(config=config, model=bench.MODELS["fasterrcnn_mobile"],
        helper_sha256=bench.rf.file_hash(bench.__file__),
        weight_sha256=bench.rf.file_hash(pretrained), protocol="controlled_square_resize_flip_native_loss_live_weights_no_ema_v1"),
        source / "run_config.json")
    rows, ledger = [], {}
    for split in ("train", "val"):
        for source_id in ("chimpact", "panaf500_chimp"):
            for i in range(2):
                sample = f"{source_id}_{split}_{i}"
                path = project / "images" / (sample + ".png")
                path.parent.mkdir(exist_ok=True)
                pixels = np.full((32, 32, 3), 35 + i*50, dtype=np.uint8)
                pixels[4:24, 4:24] += 80
                Image.fromarray(pixels).save(path)
                gt = [] if source_id == "panaf500_chimp" and i == 1 else [[4., 4., 24., 24.]]
                rows.append(dict(sample_id=sample, source_id=source_id, video_id=f"{source_id}/{split}",
                    image_path=str(path), video_path=str(project / (sample + ".mp4")), centre_frame=i, component_uid=f"{source_id}/{split}",
                    split=split, width=32, height=32, frame_count=2, gt_boxes=gt, gt_chimp_ids=["one"] if gt else [],
                    instance_uids=[sample + "_chimp"] if gt else []))
                ledger[sample] = bench.rf.file_hash(path)
    frames = pd.DataFrame(rows)
    for field in bench.data.ARRAY_COLUMNS:
        if field not in frames:
            frames[field] = [[] for _ in range(len(frames))]
    bench.data.save_manifest(frames, suite / "frame_manifest.csv")
    pin = dict(reference="reference", build="frozen-build", dataset={})
    q.stage._write_json(pin, suite / "dataset_pin.json")
    q.stage._write_json(ledger, project / "reference/data/image_index.json")
    audit = dict(best_sha256=bench.rf.file_hash(source / "best.pt"), best_epoch=20, signature="fixture")
    settings = q.DEFAULTS | dict(max_epochs=2, batch=2, effective_batch=4, draws_per_epoch=8,
        monitor_frames_per_source=2, evaluation_batch=2, evaluation_shard_frames=2, checkpoint_every_updates=1)
    if epoch0:
        settings = q.settings_from_control(source) | dict(monitor_frames_per_source=2,
            evaluation_shard_frames=2, checkpoint_every_updates=1)
    output = project / "notebooks/work/mobilenet_boxquality_artifacts/test"
    with patch.object(compat, "audit_model", return_value=audit):
        context = q.prepare(project, suite, source, output, device="cpu", settings=settings,
                            audit_reference=None, expected_parent_sha256=None,
                            control_method=control_method, train_arms=train_arms,
                            initialisation="pretrained_epoch0" if epoch0 else "checkpoint",
                            pretrained_weights=pretrained if epoch0 else None)
    return context


class LossTests(unittest.TestCase):
    def test_selection_matches_original_strict_best_and_min_delta_rules(self):
        settings = q.DEFAULTS | dict(max_epochs=10, stop_after_epoch=2, patience=2, min_delta=.001)
        progress = dict(best_macro=-1., selection_reference=-1., bad_epochs=0, finished=False)
        # Tiny strict improvements select a new best but need not reset patience.
        for epoch, ap in enumerate([.40, .41, .4105, .4106], 1):
            q.update_selection(progress, epoch, ap, settings)
        self.assertEqual(progress["best_macro"], .4106)
        self.assertEqual(progress["selection_reference"], .41)
        self.assertEqual(progress["bad_epochs"], 2)
        self.assertTrue(progress["finished"])
        self.assertEqual(progress["stop_reason"], "early_stopping")

    def test_soft_ce_hard_endpoints_equal_native_ce_and_target_has_no_gradient(self):
        logits = torch.tensor([[1., 2.], [3., -1.]], requires_grad=True)
        quality = torch.tensor([1., 0.], requires_grad=True)
        expected = nn.functional.cross_entropy(logits, torch.tensor([1, 0]))
        actual = q.quality_ce_loss(logits, quality)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertIsNone(quality.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_soft_ce_gradient_moves_score_toward_quality_not_always_one(self):
        logits = torch.tensor([[0., 4.], [0., -2.]], requires_grad=True)
        loss = q.quality_ce_loss(logits, torch.tensor([.55, .9]))
        loss.backward()
        self.assertGreater(float(logits.grad[0, 1]), 0.)  # decrease overconfident poor box
        self.assertLess(float(logits.grad[1, 1]), 0.)     # increase underconfident good box

    def test_empty_loss_is_differentiable_zero(self):
        logits = torch.empty(0, 2, requires_grad=True)
        loss = q.quality_ce_loss(logits, torch.empty(0))
        self.assertEqual(float(loss), 0.)
        loss.backward()
        self.assertEqual(logits.grad.shape, (0, 2))

    def test_aligned_iou_does_not_use_a_different_nearby_gt(self):
        a = torch.tensor([[0., 0., 10., 10.], [20., 0., 30., 10.]])
        b = torch.tensor([[20., 0., 30., 10.], [20., 0., 30., 10.]])
        torch.testing.assert_close(q.aligned_iou(a, b), torch.tensor([0., 1.]))

    def test_vector_confidence_sweep_matches_existing_counts_including_ties_and_empty_frames(self):
        records = [dict(source_id="a", gt_boxes=[[0, 0, 20, 20], [10, 0, 30, 20]],
            pred_boxes=[[0, 0, 30, 20], [0, 0, 20, 20], [40, 40, 50, 50]], scores=[.9, .9, .1]),
            dict(source_id="a", gt_boxes=[], pred_boxes=[[0, 0, 20, 20]], scores=[1.]),
            dict(source_id="a", gt_boxes=[[0, 0, 20, 20]], pred_boxes=[], scores=[])]
        thresholds = (.001, .1, .5, .9, .95, 1., 1.000001)
        actual = ev.confidence_counts(records, thresholds)
        for row in actual.to_dict("records"):
            expected = detection_counts(records, row["threshold"])
            for key in ("TP", "FP", "FN", "FP_per_frame"):
                self.assertEqual(row[key], expected[key])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        for module in (q, ev):
            patcher = patch.object(module, "tqdm", side_effect=lambda items, **kwargs: items)
            patcher.start()
            self.addCleanup(patcher.stop)

    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_smoke_preserves_native_inference_and_direct_regression_gradients(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            before = bench.rf.file_hash(context["source"] / "best.pt")
            table = q.smoke_test(context)
            self.assertTrue(table.eval_parity.all())
            self.assertEqual(table.parameters.nunique(), 1)
            loaded = bench.data.load_manifest(context["run_dir"] / "inputs/train_frames.csv")
            self.assertEqual(loaded.gt_boxes.tolist(), context["train"].gt_boxes.tolist())
            self.assertEqual(loaded.gt_chimp_ids.tolist(), context["train"].gt_chimp_ids.tolist())
            self.assertEqual(bench.rf.file_hash(context["source"] / "best.pt"), before)

    def test_resume_after_optimizer_boundary_is_bitwise_identical_on_cpu(self):
        for arm in q.ARMS:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, patch.object(bench, "Adapter", TinyAdapter):
                uninterrupted, interrupted = fixture(a), fixture(b)
                q.train(uninterrupted, arm, to_epoch=2)
                q.train(interrupted, arm, to_epoch=2, stop_after_updates=1)
                partial = q._recover(interrupted, arm)
                self.assertEqual(partial["completed_epochs"], 0)
                self.assertEqual(partial["next_draw"], 4)
                q.train(interrupted, arm, to_epoch=2)
                first = torch.load(q.checkpoint_path(uninterrupted, arm, 2), weights_only=False)
                second = torch.load(q.checkpoint_path(interrupted, arm, 2), weights_only=False)
                self.assertEqual(first["weights_sha256"], second["weights_sha256"])
                for name in first["model"]:
                    self.assertTrue(torch.equal(first["model"][name], second["model"][name]), name)
                self.assertEqual(first["history"][0]["draw_sequence_sha256"], second["history"][0]["draw_sequence_sha256"])

    def test_changed_prepared_settings_and_changed_jpeg_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            context["settings"]["learning_rate"] *= 2
            with self.assertRaisesRegex(ValueError, "settings changed"):
                q.check_context(context)
            context["settings"] = deepcopy(context["identity"]["settings"])
            dataset = q.VerifiedFrames(context["train"].iloc[:1], 32, ledger=context["ledger"])
            dataset[0]
            Path(context["train"].iloc[0].image_path).write_bytes(b"changed image")
            with self.assertRaisesRegex(ValueError, "JPEG changed"):
                dataset[0]

    def test_zero_sampled_rois_still_train_native_rpn_with_finite_losses(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            for arm in q.ARMS:
                adapter = q.build_adapter(context, arm=arm, training=True)
                adapter.model.rpn.score_thresh = 1.0
                targets = [dict(boxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.int64)) for _ in range(2)]
                losses = adapter.model([torch.zeros(3, 32, 32), torch.zeros(3, 32, 32)], targets)
                self.assertEqual(float(losses["loss_classifier"].detach()), 0.)
                self.assertEqual(float(losses["loss_box_reg"].detach()), 0.)
                self.assertTrue(torch.isfinite(sum(losses.values())))
                sum(losses.values()).backward()
                self.assertIsNotNone(adapter.model.rpn.head.cls_logits.weight.grad)

    def test_saved_baseline_control_needs_no_native_training_and_records_attribution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp, control_method="reference", train_arms=("quality_ce",))
            parent_before = (context["source"] / "best.pt").read_bytes()
            self.assertEqual(q.training_arms(context), ("quality_ce",))
            self.assertEqual(q.evaluation_methods(context), ("reference", "quality_ce"))
            self.assertEqual(q.training_status(context).arm.tolist(), ["quality_ce"])
            with self.assertRaisesRegex(ValueError, "not enabled"):
                q.train(context, "native_ce", to_epoch=1)
            # No target argument means the entire pinned budget, not a three-epoch pilot.
            q.train(context, "quality_ce")
            report = ev.evaluate(context, run=True)
            self.assertTrue(report["status"]["complete"])
            self.assertEqual(report["status"]["control_method"], "reference")
            self.assertEqual(report["status"]["comparison_design"], "fixed_saved_baseline")
            self.assertFalse(report["status"]["same_fixed_epoch"])
            self.assertFalse(report["status"]["loss_effect_isolated"])
            self.assertEqual(report["status"]["missing_methods"], [])
            comparison = report["comparison"]
            self.assertEqual(set(comparison.method), {"reference", "quality_ce"})
            self.assertTrue(comparison.loc[comparison.method.eq("reference"), "delta_vs_control_AP75"].eq(0).all())
            for source, group in comparison.groupby("source"):
                rows = group.set_index("method")
                self.assertAlmostEqual(rows.loc["quality_ce", "delta_vs_control_AP75"],
                    rows.loc["quality_ce", "AP75"] - rows.loc["reference", "AP75"])
                self.assertEqual(rows.loc["reference", "source_equivalent_epoch"], 20)
                self.assertEqual(rows.loc["quality_ce", "source_equivalent_epoch"], 22)
            self.assertFalse((context["run_dir"] / "models/native_ce").exists())
            self.assertEqual(ev.load_evaluation(context)["status"], report["status"])
            audit = ev.pipeline_audit(context, run=True)
            self.assertTrue(audit["status"]["complete"])
            self.assertEqual(set(audit["status"]["available_methods"]), {"reference", "quality_ce"})
            self.assertEqual(set(ev.export_weights(context)), {"quality_ce"})
            timings = ev.benchmark(context, frames_per_source=1, repetitions=1, warmup=1)
            self.assertEqual(set(timings["summary"].method), {"reference", "quality_ce"})
            self.assertEqual((context["source"] / "best.pt").read_bytes(), parent_before)

    def test_matched_control_requires_native_training_in_plan(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            with self.assertRaisesRegex(ValueError, "matched native control"):
                fixture(tmp, control_method="native_ce", train_arms=("quality_ce",))

    def test_epoch0_initialisation_and_native_training_match_original_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp, control_method="reference", train_arms=("native_ce",), epoch0=True)
            snapshot = torch.load(context["initial_snapshot"], weights_only=True)
            with torch.random.fork_rng():
                bench.seed_all(context["settings"]["seed"])
                direct = TinyAdapter("fasterrcnn_mobile", context["config"],
                                     weight=context["pretrained_weights"], pretrained=True).model
            self.assertEqual(q.state_fingerprint(direct.state_dict()), snapshot["model_state_sha256"])
            parent = torch.load(context["source"] / "best.pt", weights_only=False)
            self.assertNotEqual(q.state_fingerprint(parent["model"]), snapshot["model_state_sha256"])
            baseline_output = Path(tmp) / "original_recipe"
            # Exercise the original fit loop, including its global DataLoader RNG.
            with patch.object(bench, "model_identity", return_value={"fixture": "native_original"}), patch.object(
                bench, "tqdm", side_effect=lambda items, **kwargs: items):
                bench.fit(baseline_output, "fasterrcnn_mobile", context["frames"], context["pin"],
                    context["config"], context["pretrained_weights"], device="cpu", stop_after=1)
            q.train(context, "native_ce", to_epoch=1)
            original = torch.load(baseline_output / "models/fasterrcnn_mobile/last.pt", weights_only=False)
            observed = torch.load(q.checkpoint_path(context, "native_ce", 1), weights_only=False)
            self.assertEqual(q.state_fingerprint(original["model"]), observed["weights_sha256"])
            self.assertEqual(original["scheduler"], observed["scheduler"])
            self.assertEqual(observed["history"][0]["equivalent_source_epoch"], 1)
            self.assertEqual(observed["history"][0]["validation_scope"], "full_validation")

    def test_epoch0_resume_scheduler_early_stopping_and_best_evaluation(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, patch.object(bench, "Adapter", TinyAdapter):
            first = fixture(a, control_method="reference", train_arms=("quality_ce",), epoch0=True)
            second = fixture(b, control_method="reference", train_arms=("quality_ce",), epoch0=True)
            with self.assertRaises(FileNotFoundError):
                q.resolve_epoch(first, "best")
            q.train(first, "quality_ce")
            q.train(second, "quality_ce", stop_after_updates=1)
            partial = q._recover(second, "quality_ce")
            self.assertEqual(partial["completed_epochs"], 0)
            q.train(second, "quality_ce")
            status = q.training_status(first).iloc[0]
            self.assertTrue(status.finished)
            completed = int(status.completed_epochs)
            left = torch.load(q.checkpoint_path(first, "quality_ce", completed), weights_only=False)
            right = torch.load(q.checkpoint_path(second, "quality_ce", completed), weights_only=False)
            self.assertEqual(left["weights_sha256"], right["weights_sha256"])
            self.assertEqual(left["scheduler"], right["scheduler"])
            self.assertEqual(left["history"][0]["learning_rate"], .005)
            self.assertEqual(left["history"][1]["learning_rate"], .0005)
            best = q.resolve_epoch(first, "best")
            self.assertEqual(best, max(left["history"], key=lambda r: r["source_macro_AP50_95"])["epoch"])
            self.assertTrue((first["run_dir"] / "models/quality_ce/best.pt").is_file())
            report = ev.evaluate(first, epoch="best", run=True)
            self.assertTrue(report["status"]["complete"])
            self.assertEqual(report["status"]["comparison_design"], "matched_pretrained_training")
            self.assertTrue(report["status"]["training_recipe_matches_control"])
            self.assertTrue(report["status"]["uses_selected_best_checkpoint"])
            trained_rows = report["comparison"].loc[report["comparison"].method.eq("quality_ce")]
            self.assertTrue(trained_rows.selected_epoch.eq(best).all())
            self.assertTrue(trained_rows.source_equivalent_epoch.eq(best).all())
            self.assertEqual(set(ev.export_weights(first, epoch="best")), {"quality_ce"})

    def test_epoch0_refuses_changed_recipe_and_pretrained_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp, control_method="reference", train_arms=("quality_ce",), epoch0=True)
            identity = json.loads((context["source"] / "run_config.json").read_text())
            changed = context["settings"] | dict(learning_rate=.0005)
            with self.assertRaisesRegex(ValueError, "recipe differs"):
                q._epoch0_initialisation(identity, context["source"], changed, context["pretrained_weights"])
            context["pretrained_weights"].write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "weights differ"):
                q._epoch0_initialisation(identity, context["source"], context["settings"], context["pretrained_weights"])

    def test_validation_shards_resume_and_closed_kernel_report_export_and_stage_audit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "Adapter", TinyAdapter):
            context = fixture(tmp)
            for arm in q.ARMS:
                q.train(context, arm, to_epoch=1)
            partial = ev.predict(context, "full_validation", "quality_ce", epoch=1, run=True, max_new_shards=1)
            self.assertFalse(partial["complete"])
            shard = next((partial["directory"] / "shards").glob("*.json"))
            before = shard.read_bytes()
            complete = ev.predict(context, "full_validation", "quality_ce", epoch=1, run=True)
            self.assertTrue(complete["complete"])
            self.assertEqual(shard.read_bytes(), before)
            report = ev.evaluate(context, "full_validation", epoch=1, run=True)
            self.assertTrue(report["status"]["complete"])
            import matplotlib
            matplotlib.use("Agg")
            self.assertTrue(ev.training_plots(context).is_file())
            self.assertTrue(ev.comparison_plots(report).is_file())
            videos = ev.video_report(context, report)
            self.assertEqual(set(videos.split), {"val"})
            latency = ev.benchmark(context, epoch=1, frames_per_source=1, repetitions=2, warmup=1)
            self.assertEqual(len(latency["per_repetition"]), 6)
            self.assertTrue((latency["summary"].p50_ms > 0).all())
            with patch.object(q, "load_selected", side_effect=AssertionError("Unexpected model load")):
                reopened = ev.load_evaluation(context, epoch=1)
                self.assertTrue(reopened["status"]["complete"])
                pd.testing.assert_frame_equal(report["comparison"], reopened["comparison"], check_dtype=False)
            audit = ev.pipeline_audit(context, epoch=1, run=True)
            self.assertTrue(audit["status"]["complete"])
            self.assertTrue(ev.load_pipeline(context, epoch=1)["status"]["complete"])
            exports = ev.export_weights(context, epoch=1)
            loaded = ev.load_export(exports["quality_ce"], device="cpu")
            self.assertNotIsInstance(loaded.model.roi_heads, q.ObservedRoIHeads)
            prediction = ev.predict_rgb(loaded, np.zeros((48, 64, 3), dtype=np.uint8), confidence=0.)
            self.assertEqual(len(prediction["boxes"]), len(prediction["scores"]))
            for x1, y1, x2, y2 in prediction["boxes"]:
                self.assertTrue(0 <= x1 < x2 <= 64 and 0 <= y1 < y2 <= 48)


if __name__ == "__main__":
    unittest.main()
