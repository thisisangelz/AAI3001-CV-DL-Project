"""Geometry, native target transformation and crop-ledger recovery checks."""
from copy import deepcopy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import rfdetr_context_crop as crop
from notebooks.video_pipeline import rfdetr_merged as merged


class ContextCropTests(unittest.TestCase):
    def setUp(self): self.policy = deepcopy(crop.DEFAULT_POLICY)

    def test_geometry_reproducible_and_never_truncates_other_boxes(self):
        boxes = [[100, 100, 130, 150], [115, 110, 155, 155], [700, 400, 750, 460]]
        applied = 0
        for seed in range(100):
            d = crop.choose_crop(boxes, 1000, 600, self.policy, seed)
            self.assertEqual(d, crop.choose_crop(boxes, 1000, 600, self.policy, seed))
            if d["applied"]:
                applied += 1
                keep, partial = crop.crop_membership(boxes, d["roi"])
                self.assertFalse(partial); self.assertTrue(keep.any())
                self.assertEqual(bool(keep[0]), bool(keep[1]))
        self.assertGreater(applied, 5)
        keep, partial = crop.crop_membership(boxes, [110, 90, 200, 200])
        self.assertTrue(partial)
        self.assertEqual(crop.groups(boxes, .3), [[0, 1], [2]])
        self.assertEqual(crop.choose_crop([], 1000, 600, self.policy, 1, force=True)["reason"], "no_candidate")

    def test_crop_targets_keep_ids_and_convert_to_native_normalised_boxes(self):
        from rfdetr.datasets._torchvision import Compose, RandomSelect, Resize
        from torchvision.transforms.v2 import ToImage, ToDtype
        from rfdetr.datasets.transforms import Normalize
        native = Compose([RandomSelect(Resize((512, 512)), Resize((512, 512))), ToImage(),
                          ToDtype(torch.float32, scale=True), Normalize([0, 0, 0], [1, 1, 1])])
        image = Image.new("RGB", (1000, 600))
        target = dict(boxes=torch.tensor([[100., 100, 140, 160], [700., 400, 800, 500]]),
                      labels=torch.tensor([0, 0]), image_id=torch.tensor([8]),
                      orig_size=torch.tensor([600, 1000]), area=torch.tensor([2400., 10000.]))
        image2, target2 = crop.TargetTransform(native, [50, 50, 300, 180])(image, target)
        self.assertEqual(tuple(image2.shape), (3, 512, 512))
        self.assertTrue(torch.allclose(target2["boxes"], torch.tensor([[70/300, 80/180, 40/300, 60/180]]), atol=1e-6))
        self.assertEqual(target2["image_id"].item(), 8)
        self.assertTrue(torch.equal(target2["orig_size"], target["orig_size"]))
        self.assertEqual(len(target["boxes"]), 2)

    def test_random_stream_is_local_and_restored_on_failure(self):
        random.seed(3); np.random.seed(3); torch.manual_seed(3)
        expected = random.random(), np.random.rand(), torch.rand(1)
        random.seed(3); np.random.seed(3); torch.manual_seed(3)
        with self.assertRaises(RuntimeError):
            with crop.augmentation_rng(42):
                random.random(); np.random.rand(); torch.rand(1)
                raise RuntimeError("test")
        actual = random.random(), np.random.rand(), torch.rand(1)
        self.assertEqual(expected[:2], actual[:2]); self.assertTrue(torch.equal(expected[2], actual[2]))

    def test_dataset_preserves_native_state_and_decodes_crop_at_original_detail(self):
        from rfdetr.datasets._torchvision import Compose, RandomSelect, Resize
        from torchvision.transforms.v2 import ToImage, ToDtype
        from rfdetr.datasets.transforms import Normalize
        pipeline = Compose([RandomSelect(Resize((512, 512)), Resize((512, 512))),
                            ToImage(), ToDtype(torch.float32, scale=True), Normalize()])
        class Native:
            ids = [1]
            _transforms = pipeline
            _draft_size = (512, 512)
            def __getitem__(self, index):
                self.observed_draft = self._draft_size
                return self._transforms(Image.new("RGB", (1000, 600)), {
                    "boxes": torch.tensor([[100., 100, 130, 150]]), "labels": torch.tensor([0]),
                    "image_id": torch.tensor([1]), "orig_size": torch.tensor([600, 1000])})
        native = Native()
        rows = pd.DataFrame([dict(sample_id="a", width=1000, height=600, gt_boxes=[[100., 100, 130, 150]])])
        policy = {**self.policy, "probability": 1.}
        wrapper = crop.CropDataset(native, rows, policy, 42)
        image, target = wrapper[0, 0, 0]
        self.assertIsNone(native.observed_draft)
        self.assertIs(native._transforms, pipeline)
        self.assertEqual(native._draft_size, (512, 512))
        self.assertEqual(target["crop_trace"][4].item(), 1)
        self.assertTrue(torch.equal(image, wrapper[0, 0, 0][0]))

    def test_audit_state_survives_reload_and_reconstructs_missing_sidecars(self):
        root = Path(__file__).resolve().parents[1] / "notebooks/work/_context_crop_verification"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            directory = Path(tmp)
            self.assertTrue(directory.resolve().is_relative_to(root.resolve()))
            (directory / "crop_audit").mkdir()
            rows = pd.DataFrame([dict(sample_id=s, source_id=s, split="train", width=1000, height=600,
                gt_boxes=[[100., 100, 130, 150]], component_uid=s) for s in ["chimpact", "panaf500_chimp"]])
            config = dict(crop_policy=self.policy, sampler=dict(epoch_draws=16), seed=42)
            run = SimpleNamespace(directory=directory / "models/rfdetr_small", progress=SimpleNamespace(completed_epochs=0))
            audit = crop.crop_audit_callback(rows, run, config)
            trainer = SimpleNamespace(current_epoch=0)
            audit.on_train_epoch_start(trainer, None)
            indices = merged.epoch_sample_indices(merged.sampler_weights(rows), 16, 42, 0)
            targets = []
            for draw, index in enumerate(indices):
                row = rows.iloc[index]
                d = crop.choose_crop(row.gt_boxes, 1000, 600, self.policy, crop._seed(42, 0, draw, row.sample_id, "crop"))
                trace = [1, draw, index, int(d["selected"]), int(d["applied"]), d["retained"], crop.REASONS.index(d["reason"]), *(d["roi"] or [0,0,0,0])]
                targets.append({"crop_trace": torch.tensor(trace)})
            audit.on_train_batch_end(trainer, None, None, (None, targets), 0)
            audit.on_train_epoch_end(trainer, None)
            with self.assertRaisesRegex(ValueError, "uncommitted"): audit.write_sidecars()
            run.progress.completed_epochs = 1
            restored = crop.crop_audit_callback(rows, run, config)
            restored.load_state_dict(audit.state_dict())
            restored.on_train_start(trainer, None)
            saved = pd.read_csv(directory / "crop_audit/epoch_0001.csv")
            self.assertEqual(saved.train_index.tolist(), indices)
            self.assertEqual(len(saved), 16)


if __name__ == "__main__": unittest.main()
