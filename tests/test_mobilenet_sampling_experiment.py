"""Sampling probabilities, native preprocessing, AP and recovery contracts."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import mobilenet_sampling_experiment as experiment


def frame(sample, source, component, split="train"):
    return dict(sample_id=sample, source_id=source, component_uid=component, split=split,
        video_id=component, native_video_id=component, centre_frame=0, recording_group=component,
        width=64, height=48, gt_boxes=[[4., 5., 30., 35.]], gt_chimp_ids=["chimp"], instance_uids=[sample + "/chimp"],
        num_chimps=1, video_path="unused.mp4", image_path="unused.jpg")


class SamplingTests(unittest.TestCase):
    def test_component_weights_balance_each_source_without_dropping_frames(self):
        rows = pd.DataFrame([frame(f"a-{i}", "a", "a/large") for i in range(9)] +
                            [frame("a-small", "a", "a/small")] + [frame(f"b-{i}", "b", "b/one") for i in range(3)])
        original = experiment.weights(rows, "source_frame")
        balanced = experiment.weights(rows, "source_component")
        probability = balanced / balanced.sum()
        self.assertAlmostEqual(probability[rows.source_id.eq("a")].sum(), .5)
        self.assertAlmostEqual(probability[rows.source_id.eq("b")].sum(), .5)
        self.assertAlmostEqual(probability[rows.component_uid.eq("a/large")].sum(), .25)
        self.assertAlmostEqual(probability[rows.component_uid.eq("a/small")].sum(), .25)
        self.assertTrue((balanced > 0).all())
        self.assertAlmostEqual((original/original.sum())[rows.component_uid.eq("a/large")].sum(), .45)

    def test_baseline_draws_match_original_and_are_repeatable(self):
        rows = pd.DataFrame([frame(f"a-{i}", "a", "a/one") for i in range(7)] +
                            [frame(f"b-{i}", "b", "b/one") for i in range(3)])
        for epoch in (0, 1, 15):
            self.assertEqual(experiment.draw_indices(rows, "source_frame", 512, 42, epoch),
                             experiment.bench.draw_indices(rows, 512, 42, epoch))
        self.assertEqual(experiment.draw_indices(rows, "source_component", 512, 42, 2),
                         experiment.draw_indices(rows, "source_component", 512, 42, 2))
        rows["split"] = "val"
        with self.assertRaisesRegex(ValueError, "training rows only"):
            experiment.weights(rows, "source_component")

    def test_dataset_preserves_original_flip_recipe_and_rechecks_changed_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.jpg"
            Image.fromarray(np.arange(48*64*3, dtype=np.uint8).reshape(48,64,3)).save(path)
            row = frame("sample", "a", "a/one"); row["image_path"] = str(path)
            rows = pd.DataFrame([row]); ledger = {"sample": experiment.bench.rf.file_hash(path)}
            indices = [0, 0, 0]
            original = experiment.bench.Frames(rows, 128, indices=indices, seed=42, epoch=5, flip=.5)
            verified = experiment.VerifiedFrames(rows, 128, ledger, seed=42, flip=.5)
            for draw in range(3):
                image, boxes, _ = verified[(0, draw, 5)]
                expected_image, expected_boxes, _ = original[draw]
                self.assertTrue(torch.equal(image, expected_image))
                self.assertTrue(torch.equal(boxes, expected_boxes))
            Image.fromarray(np.zeros((48,64,3), dtype=np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError, "JPEG changed"):
                verified[0]

    def test_ap50_75_uses_all_six_iou_thresholds(self):
        record = dict(sample_id="sample", width=32, height=32, gt_boxes=[[0, 0, 10, 10]],
                      pred_boxes=[[0, 0, 14, 10]], scores=[.9])  # IoU 5/7: pass .50..70; fail .75..
        result = experiment.ap_metrics([record])
        self.assertAlmostEqual(result["AP50_75"], 100*5/6)
        self.assertAlmostEqual(result["AP50_95"], 50.)
        self.assertAlmostEqual(result["AP75"], 0.)

    def test_strict_best_and_patience_are_distinct(self):
        state = dict(best_macro=-1., best_epoch=None, selection_reference=-1., bad_epochs=0)
        config = {**experiment.bench.DEFAULTS, "stop_after_epoch": 1}
        experiment.selection(state, 1, .5, config)
        experiment.selection(state, 2, .5005, config)
        self.assertEqual(state["best_epoch"], 2)
        self.assertEqual(state["bad_epochs"], 1)
        experiment.selection(state, 3, .502, config)
        self.assertEqual(state["bad_epochs"], 0)


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.3))
        self.register_buffer("training_forwards", torch.tensor(0))

    def forward(self, images, targets):
        self.training_forwards.add_(1)
        x = torch.stack([im.mean() for im in images]).mean()
        return {"loss_classifier": (self.weight*x + torch.rand(())*.1 - .8).square()}


class ToyAdapter:
    def __init__(self, context, state=None):
        self.model, self.device = ToyModel(), torch.device("cpu")
        if state is not None: self.model.load_state_dict(state)

    def optimizer(self):
        return torch.optim.SGD(self.model.parameters(), lr=.005, momentum=.9, weight_decay=.0001)

    def predict(self, images):
        self.model.eval()
        return [([[4, 5, 30, 35]], [.9]) for _ in images]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        rows, ledger = [], {}
        for i in range(8):
            path = self.root / f"{i}.jpg"
            Image.fromarray(np.full((48,64,3), i*20, dtype=np.uint8)).save(path)
            row = frame(f"sample-{i}", "chimpact" if i < 4 else "panaf500_chimp", "component-" + str(i//2))
            row["image_path"] = str(path)
            rows.append(row); ledger[row["sample_id"]] = experiment.bench.rf.file_hash(path)
        train = pd.DataFrame(rows)
        val = train.iloc[[0, 4]].copy(); val["split"] = "val"
        self.context = dict(train=train, val=val, ledger=ledger, device="cpu",
            runtime={**experiment.RUNTIME, "pin_memory": False, "checkpoint_updates": 1,
                     "validation_batch": 2, "prediction_shard_frames": 2},
            config={**experiment.bench.DEFAULTS, "resolution": 128, "draws_per_epoch": 32, "max_epochs": 2},
            identity=dict(phase="confirmation", early_stopping=True))
        self.patches = [patch.object(experiment, "check_context"), patch.object(experiment, "build_adapter", side_effect=ToyAdapter)]
        for p in self.patches: p.start()

    def tearDown(self):
        for p in reversed(self.patches): p.stop()
        self.temp.cleanup()

    def run_context(self, name):
        context = deepcopy(self.context); context["run_dir"] = self.root / name
        return context

    def test_mid_epoch_resume_matches_uninterrupted_training(self):
        whole, resumed = self.run_context("whole"), self.run_context("resumed")
        experiment.train(whole, "source_component", to_epoch=2)
        first = experiment.train(resumed, "source_component", to_epoch=2, stop_after_updates=1)
        self.assertEqual(first["next_draw"], 16)
        self.assertEqual(first["completed_epochs"], 0)
        experiment.train(resumed, "source_component", to_epoch=2)
        a = torch.load(whole["run_dir"] / "models/source_component/last.pt", weights_only=False)
        b = torch.load(resumed["run_dir"] / "models/source_component/last.pt", weights_only=False)
        for k in a["model"]: self.assertTrue(torch.equal(a["model"][k], b["model"][k]))
        self.assertEqual([r["train_loss"] for r in a["progress"]["history"]], [r["train_loss"] for r in b["progress"]["history"]])
        self.assertEqual(a["scheduler"], b["scheduler"])
        self.assertEqual(b["model"]["training_forwards"].item(), 32)

    def test_pending_validation_resume_does_not_retrain_epoch(self):
        context = self.run_context("validation")
        partial = experiment.train(context, "source_frame", to_epoch=2, max_new_validation_shards=0)
        self.assertEqual(partial["pending_epoch"], 1)
        self.assertEqual(partial["next_draw"], 32)
        self.assertEqual(partial["completed_epochs"], 0)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            finished = experiment.train(context, "source_frame", to_epoch=2)
        self.assertFalse(any("lr_scheduler.step()" in str(w.message) for w in captured))
        self.assertTrue(finished["finished"])
        saved = torch.load(context["run_dir"] / "models/source_frame/last.pt", weights_only=False)
        self.assertEqual(saved["model"]["training_forwards"].item(), 32)
        report = experiment.report(context, arms=["source_frame"], through=2, run=True)
        self.assertEqual(set(report.source), {"chimpact", "panaf500_chimp", "source_macro"})

    def test_monitor_cannot_select_pilot_checkpoint(self):
        context = self.run_context("pilot"); context["identity"]["phase"] = "pilot"
        directory = context["run_dir"] / "models/source_frame"; directory.mkdir(parents=True)
        pd.DataFrame([dict(epoch=1, monitor_source_macro_AP50_95=99),
                      dict(epoch=3, val_source_macro_AP50_95=40),
                      dict(epoch=6, val_source_macro_AP50_95=45)]).to_csv(directory / "history.csv", index=False)
        experiment.atomic_json(dict(completed_epochs=6, finished=False), directory / "status.json")
        self.assertEqual(experiment.selected_epoch(context, "source_frame", 6), 6)
        self.assertEqual(experiment.selected_epoch(context, "source_frame", 3), 3)


if __name__ == "__main__": unittest.main()
