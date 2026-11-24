"""Sampling isolation and real interruption recovery contracts for budget runs."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import mobilenet_budget_experiment as experiment


def fixtures(root):
    rows, clusters, ledger = [], [], {}
    for i in range(64):
        source = "chimpact" if i < 32 else "panaf500_chimp"
        component = f"{source}/recording-{i//16}"
        sample = f"frame-{i}"
        path = root/f"{i}.jpg"
        Image.fromarray(np.full((48, 64, 3), i*3, np.uint8)).save(path)
        rows.append(dict(sample_id=sample, source_id=source, component_uid=component, split="train", video_id=component,
            native_video_id=component, centre_frame=i, timestamp_seconds=i*.4, width=64, height=48,
            gt_boxes=[[4., 5., 30., 35.]], gt_chimp_ids=["chimp"], instance_uids=[sample+"/chimp"],
            num_chimps=1, image_path=str(path), video_path="unused.mp4"))
        clusters.append(dict(sample_id=sample, source=source, component_uid=component, video_id=component,
            anchor_id=f"frame-{i//4*4}", retained_anchor=i % 4 == 0, group="single", size_bin=">=4%", any_edge=False))
        ledger[sample] = experiment.bench.rf.file_hash(path)
    return pd.DataFrame(rows), pd.DataFrame(clusters), ledger


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.3))
        self.register_buffer("training_forwards", torch.tensor(0))

    def forward(self, images, targets):
        self.training_forwards.add_(1)
        x = torch.stack([im.mean() for im in images]).mean()
        return {"loss_classifier": (self.weight*x+torch.rand(())*.1-.8).square()}


class ToyAdapter:
    fail_micro = None
    fail_prediction = None
    micro_calls = 0
    prediction_calls = 0

    def __init__(self, context, state=None):
        self.model, self.device = ToyModel(), torch.device("cpu")
        if state is not None: self.model.load_state_dict(state)
        original = self.model.forward

        def forward(images, targets):
            result = original(images, targets)
            type(self).micro_calls += 1
            if type(self).fail_micro == type(self).micro_calls: raise KeyboardInterrupt()
            return result
        self.model.forward = forward

    def optimizer(self):
        return torch.optim.SGD(self.model.parameters(), lr=.005, momentum=.9, weight_decay=.0001)

    def predict(self, images):
        self.model.eval()
        type(self).prediction_calls += 1
        if type(self).fail_prediction == type(self).prediction_calls: raise KeyboardInterrupt()
        return [([[4., 5., 30., 35.]], [.9]) for _ in images]


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.rows, self.clusters, self.ledger = fixtures(self.root)
        self.plan, self.quotas, self.table = experiment.make_plan(self.rows, self.clusters, 32)
        ToyAdapter.fail_micro = ToyAdapter.fail_prediction = None
        ToyAdapter.micro_calls = ToyAdapter.prediction_calls = 0

    def tearDown(self): self.temp.cleanup()

    def context(self, name):
        val = self.rows.iloc[[0, 1, 2, 3, 32, 33, 34, 35]].copy().reset_index(drop=True); val["split"] = "val"
        return dict(run_dir=self.root/name, train=self.rows, val=val, ledger=self.ledger, plan=self.plan, clusters=self.table,
            device="cpu", budget=deepcopy(experiment.DEFAULTS), identity=dict(verification_only=True, name=name),
            config={**experiment.bench.DEFAULTS, "resolution": 128, "draws_per_epoch": 32, "max_epochs": 2},
            runtime={**experiment.RUNTIME, "pin_memory": False, "checkpoint_updates": 1,
                     "prediction_shard_frames": 4, "validation_batch": 4})

    def patches(self):
        return patch.multiple(experiment, check_context=lambda c: None, build_adapter=ToyAdapter)

    def test_identical_quota_counts_without_repeats_and_epoch_refresh(self):
        for arm in experiment.ARMS:
            selected = experiment.select_indices(self.plan, arm, 42, 0)
            self.assertEqual(len(selected), 32); self.assertEqual(len(set(selected)), 32)
            self.assertEqual(selected, experiment.select_indices(self.plan, arm, 42, 0))
            self.assertNotEqual(selected, experiment.select_indices(self.plan, arm, 42, 1))
            chosen = self.table.iloc[selected]
            counts = chosen.groupby(["source", *experiment.inventory.STRATA]).size()
            for part in self.plan: self.assertEqual(counts.loc[(part["source"], *part["key"])], part["quota"])
            self.assertEqual(chosen.groupby("source").size().tolist(), [16, 16])

    def test_sampler_does_not_consume_model_rng(self):
        torch.manual_seed(999); expected = torch.rand(4)
        torch.manual_seed(999)
        experiment.select_indices(self.plan, "budget_informed", 42, 0)
        self.assertTrue(torch.equal(expected, torch.rand(4)))

    def test_reject_validation_or_incomplete_inventory(self):
        changed = self.rows.copy(); changed.loc[0, "split"] = "val"
        with self.assertRaisesRegex(ValueError, "TRAIN"): experiment.make_plan(changed, self.clusters, 32)
        with self.assertRaisesRegex(ValueError, "exactly"): experiment.make_plan(self.rows, self.clusters.iloc[1:], 32)

    def assert_equal_training(self, whole, recovered, arm):
        a = experiment._recovery(whole, arm); b = experiment._recovery(recovered, arm)
        self.assertEqual(a["weights_sha256"], b["weights_sha256"])
        self.assertEqual(a["scheduler"], b["scheduler"])
        self.assertEqual(a["optimizer"]["param_groups"], b["optimizer"]["param_groups"])
        for key in a["optimizer"]["state"]:
            for field in a["optimizer"]["state"][key]:
                self.assertTrue(torch.equal(a["optimizer"]["state"][key][field], b["optimizer"]["state"][key][field]))
        self.assertTrue(torch.equal(a["rng"]["torch"], b["rng"]["torch"]))
        for field in ("train_loss", "lr", "draw_sequence_sha256", "val_source_macro_AP50_95"):
            self.assertEqual([r[field] for r in a["progress"]["history"]], [r[field] for r in b["progress"]["history"]])
        self.assertEqual(b["model"]["training_forwards"].item(), 32)

    def test_graceful_mid_epoch_resume_matches_uninterrupted(self):
        with self.patches():
            for arm in experiment.ARMS:
                whole, partial = self.context("whole-"+arm), self.context("partial-"+arm)
                experiment.train(whole, arm)
                result = experiment.train(partial, arm, stop_after_updates=1)
                self.assertEqual(result["next_draw"], 16); self.assertFalse(result["finished"])
                experiment.train(partial, arm)
                self.assert_equal_training(whole, partial, arm)

    def test_keyboard_interrupt_discards_partial_gradients_bn_and_rng(self):
        with self.patches():
            whole, partial = self.context("whole-interrupt"), self.context("partial-interrupt")
            experiment.train(whole, "budget_informed")
            ToyAdapter.micro_calls = 0; ToyAdapter.fail_micro = 10
            result = experiment.train(partial, "budget_informed")
            self.assertEqual(result["next_draw"], 16)
            self.assertIn("keyboard_interrupt", result["stop_reason"])
            self.assertEqual(experiment._recovery(partial, "budget_informed")["model"]["training_forwards"].item(), 8)
            ToyAdapter.fail_micro = None
            experiment.train(partial, "budget_informed")
            self.assert_equal_training(whole, partial, "budget_informed")

    def test_pending_validation_resume_reuses_shard_without_retraining(self):
        with self.patches():
            context = self.context("validation")
            result = experiment.train(context, "budget_random", max_new_validation_shards=1)
            self.assertEqual(result["pending_epoch"], 1); self.assertEqual(result["next_draw"], 32)
            shard = context["run_dir"]/"predictions/budget_random/epoch_0001/val/shards/00000000.json"
            stamp = (shard.stat().st_mtime_ns, shard.read_bytes())
            experiment.train(context, "budget_random", to_epoch=1)
            self.assertEqual(experiment._recovery(context, "budget_random")["model"]["training_forwards"].item(), 16)
            self.assertEqual(stamp, (shard.stat().st_mtime_ns, shard.read_bytes()))

    def test_keyboard_interrupt_inside_validation_preserves_completed_shard(self):
        with self.patches():
            context = self.context("validation-interrupt")
            ToyAdapter.fail_prediction = 2
            result = experiment.train(context, "budget_random")
            self.assertEqual(result["pending_epoch"], 1)
            shard = context["run_dir"]/"predictions/budget_random/epoch_0001/val/shards/00000000.json"
            stamp = shard.stat().st_mtime_ns
            ToyAdapter.fail_prediction = None
            experiment.train(context, "budget_random", to_epoch=1)
            self.assertEqual(shard.stat().st_mtime_ns, stamp)
            self.assertEqual(experiment._recovery(context, "budget_random")["model"]["training_forwards"].item(), 16)

    def test_final_report_refuses_incomplete_arm(self):
        with self.patches():
            context = self.context("unfinished")
            experiment.train(context, "budget_random", to_epoch=1)
            with self.assertRaisesRegex(ValueError, "Both arms"):
                experiment.comparison(context, run=True)


if __name__ == "__main__": unittest.main()
