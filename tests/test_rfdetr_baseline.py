"""Lightweight full-baseline guards; no model training, real export or held-out evaluation."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import rfdetr_baseline as rf
from notebooks.video_pipeline.pilot import PilotProgress


ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "notebooks/work/chimp_rfdetr_tuning_artifacts/_verification"


def toy_rows(directory):
    return pd.DataFrame([dict(sample_id=f"{split}_{i}", video_id=split, video_path="unused.mp4",
        centre_frame=i*10, split=split, gt_boxes=[] if i else [[2., 2., 12., 12.]],
        gt_chimp_ids=[] if i else ["a"], num_chimps=0 if i else 1, width=20, height=16,
        recording_group=split, fps=25., image_path=str(directory / f"{split}_{i}.jpg"))
        for split in ["train", "val"] for i in range(2)])


class BaselineTests(unittest.TestCase):
    def setUp(self):
        VERIFY.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=VERIFY)
        self.directory = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def exported(self):
        rows = toy_rows(self.directory / "images")
        with patch.object(rf, "read_rgb", return_value=np.zeros((16, 20, 3), dtype=np.uint8)):
            rf.export_rf_data(rows, self.directory, self.directory, "data-a")
        return rows

    def test_export_retains_empty_and_alias_but_rejects_test(self):
        rows = self.exported()
        valid = json.loads((self.directory / "coco/valid/_annotations.coco.json").read_text())
        alias = json.loads((self.directory / "coco/test/_annotations.coco.json").read_text())
        self.assertEqual(valid, alias)
        self.assertEqual(len(valid["images"]), 2)
        self.assertEqual(len(valid["annotations"]), 1)
        with self.assertRaisesRegex(ValueError, "train and validation only"):
            rf.export_rf_data(rows.assign(split="test"), self.directory, self.directory, "bad")

    def test_changed_images_and_coco_cannot_be_silently_reused(self):
        rows = self.exported()
        Image.new("RGB", (20, 16), "red").save(rows.iloc[0].image_path)
        with self.assertRaisesRegex(ValueError, "Changed image"):
            rf.validate_export(rows, self.directory, "data-a")
        with self.assertRaisesRegex(ValueError, "JPEG changed"):
            rf.export_rf_data(rows, self.directory, self.directory, "data-a")
        with self.assertRaisesRegex(ValueError, "configuration"):
            rf.guard_config(self.directory / "export_identity.json", {"dataset": "changed"})

    def test_changed_alias_is_rejected(self):
        rows = self.exported()
        (self.directory / "coco/test/_annotations.coco.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "COCO content mismatch: test"):
            rf.validate_export(rows, self.directory, "data-a")

    def test_first_three_epoch_estimate_and_full_budget_stopping(self):
        history = [dict(train_seconds=90, val_seconds=30)] * 3
        self.assertIsNone(rf.epoch_estimate(history[:2], 30))
        self.assertAlmostEqual(rf.epoch_estimate(history, 30)["budget_hours"], 1.)
        self.assertAlmostEqual(rf.epoch_estimate(history, 30)["remaining_budget_hours"], .9)
        progress = PilotProgress(max_epochs=30, first_eligible_epoch=16, patience=5, min_delta=.001)
        for epoch in range(1, 21):
            progress.observe(epoch, .5)
        self.assertEqual(progress.reason, "early_stopping")
        self.assertEqual(progress.completed_epochs, 20)

    def test_singleton_dimension_typo_is_normalized_without_losing_verified_empty(self):
        self.assertEqual(rf.image_dimension([720]), 720)
        self.assertEqual(rf.image_dimension(576), 576)
        for value in [[], [1, 2], 0, float("nan"), 12.5]:
            with self.assertRaises((ValueError, TypeError)):
                rf.image_dimension(value)

    def test_latest_checkpoint_rejects_changed_configuration(self):
        stop = dict(max_epochs=30, first_eligible_epoch=16, patience=5, min_delta=.001)
        run = rf.make_run(self.directory, {"dataset": "a", "recipe": {"lr": 1e-4}}, stop)
        run.record(1, .5, {"train_loss": 1.})
        run.commit({"model": torch.ones(1), "optimizer_states": [], "lr_schedulers": []}, {"model": torch.ones(1)})
        changed = rf.make_run(self.directory, {"dataset": "a", "recipe": {"lr": 2e-4}}, stop)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            changed.inspect()

    def test_cache_provenance_rejects_changed_weights_pixels_and_data_without_inference(self):
        rows = self.exported().query("split == 'val'")
        checkpoint = self.directory / "best.pth"
        checkpoint.write_bytes(b"trusted toy")
        cache_dir = self.directory / "predictions"
        provenance = {"dataset": "a"}
        fake_package = SimpleNamespace(RFDETRSmall=SimpleNamespace(from_checkpoint=lambda *a, **k: object()))
        with patch.dict("sys.modules", {"rfdetr": fake_package}), patch.object(rf, "_predict", return_value=([], [])):
            records = rf.cached_validation("pilot", checkpoint, rows, cache_dir, provenance, device="cpu", run=True)
        self.assertEqual(len(records), 2)
        self.assertIsNotNone(rf.cached_validation("pilot", checkpoint, rows, cache_dir, provenance, device="cpu"))
        checkpoint.write_bytes(b"changed weights same path")
        self.assertIsNone(rf.cached_validation("pilot", checkpoint, rows, cache_dir, provenance, device="cpu"))
        checkpoint.write_bytes(b"trusted toy")
        self.assertIsNone(rf.cached_validation("pilot", checkpoint, rows, cache_dir, {"dataset": "changed"}, device="cpu"))
        Image.new("RGB", (20, 16), "red").save(rows.iloc[0].image_path)
        self.assertIsNone(rf.cached_validation("pilot", checkpoint, rows, cache_dir, provenance, device="cpu"))
        self.assertIsNone(rf.cached_validation("missing", self.directory / "missing", rows, cache_dir, provenance, device="cpu"))

    def test_visual_selector_uses_same_actual_frames(self):
        rows = toy_rows(self.directory).query("split == 'val'")
        selected = rf.select_visual_frames(rows, "val", [0, 10])
        self.assertEqual(selected.centre_frame.tolist(), [0, 10])
        with self.assertRaisesRegex(ValueError, "actual annotated"):
            rf.select_visual_frames(rows, "val", [1])

    def test_notebook_structure_metadata_and_disabled_expensive_defaults(self):
        nb = json.loads((ROOT / "notebooks/chimp_rfdetr_tuning.ipynb").read_text(encoding="utf-8"))
        self.assertEqual((nb["nbformat"], nb["nbformat_minor"]), (4, 5))
        self.assertEqual(nb["metadata"]["kernelspec"]["display_name"], "cvdl")
        self.assertEqual(len(set(c["id"] for c in nb["cells"])), len(nb["cells"]))
        config = {}
        for cell in nb["cells"]:
            self.assertTrue("".join(cell["source"]).strip())
            if cell["cell_type"] == "code":
                # This is now a user-executed notebook: preserve its saved results.
                self.assertIsInstance(cell["outputs"], list)
                self.assertTrue(cell["execution_count"] is None or isinstance(cell["execution_count"], int))
                tree = ast.parse("".join(cell["source"]))
                for node in tree.body:
                    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                config[target.id] = node.value.value
        for key in ["RUN_EXPORT", "RUN_SMOKE", "RUN_BASELINE_TRAIN", "RUN_BASELINE_VALIDATION", "RUN_PILOT_VALIDATION", "RUN_TRACKERS", "RUN_TEST"]:
            self.assertIs(config[key], False, key)


if __name__ == "__main__":
    unittest.main()
