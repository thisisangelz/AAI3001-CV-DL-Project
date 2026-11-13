"""Freezing, replay, forecast and worker-isolation tests without GPU training."""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

from notebooks.video_pipeline import rfdetr_baseline as rf
from notebooks.video_pipeline import rfdetr_merged_data as data
from notebooks.video_pipeline import rfdetr_freeze_benchmark as bench


ROOT = Path(__file__).resolve().parents[1]


def toy_model():
    image_encoder = nn.Module()
    image_encoder.embeddings = nn.Linear(2, 2)
    image_encoder.encoder = nn.Module()
    image_encoder.encoder.layer = nn.ModuleList([nn.Linear(2, 2) for _ in range(12)])
    block = nn.Module(); block.encoder = nn.Module(); block.encoder.encoder = image_encoder
    block.projector = nn.Linear(2, 2)
    model = nn.Module(); model.backbone = nn.ModuleList([block])
    model.transformer = nn.Linear(2, 2); model.class_embed = nn.Linear(2, 2); model.bbox_embed = nn.Linear(2, 2)
    return model


class FreezeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        verify = ROOT / "notebooks/work/_freeze_benchmark_verification"
        verify.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=verify)
        self.run_dir = Path(self.temp.name)
        if not self.run_dir.resolve().is_relative_to(verify.resolve()): raise ValueError("Fixture escaped workspace")
        (self.run_dir / "models/rfdetr_small").mkdir(parents=True)
        (self.run_dir / "data/coco/train").mkdir(parents=True)
        (self.run_dir / "sampling").mkdir()
        real = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1"
        self.native = json.loads((real / "models/rfdetr_small/training_config.json").read_text())
        rows, index = [], {}
        for source in ["chimpact", "panaf500_chimp"]:
            for split in ["train", "val"]:
                for i in range(8):
                    sample = f"{source}_{split}_{i}"
                    image = self.run_dir / "data" / (sample + ".jpg")
                    Image.new("RGB", (64, 64), (50, 80, 90)).save(image)
                    rows.append(dict(sample_id=sample, source_id=source, split=split,
                                     component_uid=f"{source}/{split}", video_id=f"{source}/{split}",
                                     video_path="unused.mp4", image_path=str(image), centre_frame=i,
                                     gt_boxes=[[1., 2., 20., 25.]], gt_chimp_ids=["a"], instance_uids=[sample],
                                     num_chimps=1, width=64, height=64))
                    index[sample] = rf.file_hash(image)
        data.save_manifest(pd.DataFrame(rows), self.run_dir / "frame_manifest.csv")
        self.frames = data.load_manifest(self.run_dir / "frame_manifest.csv")
        config = dict(dataset="toy", dataset_identity=dict(schema_version=3,
                          selected_frames_sha256=rf.digest(self.frames.drop(columns=["image_path", "video_path"]).to_dict("records"))),
                      sampler=dict(epoch_draws=160), versions=rf.versions())
        rf.atomic_json(config, self.run_dir / "run_config.json")
        rf.atomic_json(dict(frames=rf.file_hash(self.run_dir / "frame_manifest.csv"), dataset="toy"), self.run_dir / "manifest_integrity.json")
        rf.atomic_json(self.native, self.run_dir / "models/rfdetr_small/training_config.json")
        rf.atomic_json(dict(progress=dict(best_epoch=12), best_file=dict(epoch=12), validation_weights="EMA"),
                       self.run_dir / "models/rfdetr_small/pilot_status.json")
        for name in ["checkpoint_best_total.pth", "last.ckpt"]:
            (self.run_dir / "models/rfdetr_small" / name).write_bytes(b"protected fake weights")
        pd.DataFrame([dict(epoch=i, train_seconds=120., val_seconds=80.) for i in [5, 6, 7]]).to_csv(
            self.run_dir / "models/rfdetr_small/pilot_history.csv", index=False)
        rf.atomic_json(index, self.run_dir / "data/image_index.json")
        train = self.frames.loc[self.frames.split.eq("train")]
        records = train.to_dict("records")
        for r in records: r["file_name"] = r["image_path"]
        rf.atomic_json(rf.coco_annotations(records), self.run_dir / "data/coco/train/_annotations.coco.json")
        indices = [i % len(train) for i in range(160)]
        rf.atomic_json(dict(train_indices=indices, sequence_sha256=rf.digest(indices)), self.run_dir / "sampling/epoch_0012.json")

    def tearDown(self): self.temp.cleanup()

    def plan(self):
        return bench.prepare(self.run_dir, warmup_updates=2, measured_updates=4, repeats=2)

    def result(self, trial):
        return dict(**trial, status="completed", optimizer_updates_completed=6,
                    initial_model_tensor_sha256="same", transformed_sample_fingerprints={"0": "same"},
                    mean_update_seconds=2. if trial["variant"] == "unfrozen" else 1.5,
                    peak_allocated_mib=100., trainable_parameters=100, frozen_parameters=0)

    def test_prefix_keeps_later_blocks_and_heads_learning(self):
        model = toy_model(); initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        info = bench.freeze_prefix(model, 2)
        self.assertEqual(info["frozen_parameters"], 18)
        enc = model.backbone[0].encoder.encoder
        x = enc.embeddings(torch.ones(2, 2))
        for layer in enc.encoder.layer[:2]: x = layer(x)
        self.assertFalse(x.requires_grad)
        for layer in enc.encoder.layer[2:]: x = layer(x)
        self.assertTrue(x.requires_grad)
        loss = model.class_embed(model.transformer(model.backbone[0].projector(x))).square().mean()
        loss.backward()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        optimizer.step()
        for n, p in model.named_parameters():
            if n in info["frozen_parameter_names"]:
                self.assertIsNone(p.grad); self.assertTrue(torch.equal(p, initial[n]))
        self.assertIsNotNone(enc.encoder.layer[2].weight.grad)
        self.assertIsNotNone(model.class_embed.weight.grad)

    def test_draw_replay_matches_augmentations_and_preserves_global_rng(self):
        class Dataset:
            def __getitem__(self, index):
                return torch.rand(2, 2) + random.random() + np.random.rand(), {"boxes": torch.tensor([[float(index), 0, 1, 1]])}
        a, b = bench.ReplayDraws(Dataset(), [0, 1, 0], 42), bench.ReplayDraws(Dataset(), [0, 1, 0], 42)
        random.seed(3); np.random.seed(3); torch.manual_seed(3)
        expected = (random.random(), np.random.rand(), torch.rand(1))
        random.seed(3); np.random.seed(3); torch.manual_seed(3)
        for i in range(3):
            x, _ = a[i]; y, _ = b[i]; self.assertTrue(torch.equal(x, y))
        observed = (random.random(), np.random.rand(), torch.rand(1))
        self.assertEqual(expected[:2], observed[:2]); self.assertTrue(torch.equal(expected[2], observed[2]))
        self.assertEqual(a.signatures, b.signatures)
        self.assertFalse(torch.equal(a[0][0], a[2][0]))

    def test_plan_is_source_balanced_pinned_and_cpu_only(self):
        plan = self.plan()
        self.assertEqual([t["variant"] for t in plan.trials], ["unfrozen", "frozen_prefix", "frozen_prefix", "unfrozen"])
        self.assertEqual(len(plan.settings["draw_indices"]), 96)
        self.assertEqual(plan.workload.draws.tolist(), [48, 48])
        self.assertTrue(all(rf.file_hash(p) == h for p, h in plan.protected.items()))
        self.assertIsNone(bench.run(plan, enabled=False))
        with self.assertRaisesRegex(ValueError, "freeze_blocks"):
            bench.prepare(self.run_dir, freeze_blocks=12)

    def test_forecast_preserves_validation_cost_and_checks_pair_identity(self):
        plan = self.plan(); results = [self.result(t) for t in plan.trials]
        report = dict(trials=results, status="completed")
        out = bench.summarise(plan, report, estimate_epochs=17)
        candidate = out["summary"].set_index("variant").loc["frozen_prefix"]
        self.assertAlmostEqual(candidate.training_time_reduction_percent, 25.)
        self.assertAlmostEqual(candidate.whole_epoch_time_reduction_percent, 15.)
        self.assertAlmostEqual(candidate.calibrated_total_minutes_per_epoch, 170 / 60)
        self.assertAlmostEqual(candidate.estimated_steady_hours, 170 * 17 / 3600)
        broken = deepcopy(report); broken["trials"][1]["transformed_sample_fingerprints"] = {"0": "different"}
        with self.assertRaisesRegex(ValueError, "different weights or transformed"):
            bench.summarise(plan, broken)

    def test_controller_uses_disposable_workers_and_reuses_completed_report(self):
        plan = self.plan()
        class Process:
            def __init__(self, command, **kwargs):
                label = command[-1]
                trial = next(t for t in plan.trials if t["label"] == label)
                result = self_outer.result(trial)
                rf.atomic_json(result, plan.directory / label / "result.json")
            def poll(self): return 0
        self_outer = self
        monitor = SimpleNamespace(ac_power=lambda: True, gpu_read=lambda: {"temperature_c": 40.}, COOLDOWN_START_C=60)
        with patch.object(bench, "_monitor_module", return_value=monitor), patch.object(bench.subprocess, "Popen", Process):
            report = bench.run(plan, enabled=True)
        self.assertEqual(report["status"], "completed")
        self.assertTrue(report["protected_files_unchanged"])
        self.assertFalse(report["trained_weights_saved"])
        with patch.object(bench.subprocess, "Popen", side_effect=AssertionError("Must reuse cache")):
            self.assertEqual(bench.run(plan, enabled=False), report)


if __name__ == "__main__": unittest.main()
