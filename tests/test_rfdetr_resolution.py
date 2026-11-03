"""CPU-only checks for isolated resolution experiments; no RF model training or downloads."""
from copy import deepcopy
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import rfdetr_baseline as rf
from notebooks.video_pipeline import rfdetr_resolution as res


ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "notebooks/work/chimp_rfdetr_tuning_artifacts/_verification"


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        VERIFY.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=VERIFY)
        self.root = Path(self.temp.name)
        self.reference = self.root / "notebooks/work/chimp_rfdetr_tuning_artifacts/full_baseline_v1"
        self.reference.mkdir(parents=True)
        self.pretrained = self.root / "released.pth"
        self.pretrained.write_bytes(b"reference initialization")
        self.rows = pd.DataFrame([dict(sample_id=f"{s}_{i}", video_id=s, video_path="unused.mp4",
            centre_frame=i*10, split=s, gt_boxes=[] if i else [[2., 2., 12., 12.]],
            gt_chimp_ids=[] if i else ["a"], num_chimps=0 if i else 1, width=20, height=16,
            recording_group=s, fps=25., image_path=str(self.reference / f"data/images/{s}/{i}.jpg"))
            for s in ("train", "val") for i in range(2)])
        self.baseline = dict(experiment="full_baseline_v1", dataset="data-a", resolution=512, seed=42,
            counts={s: {"frames": 2, "boxes": 1} for s in ("train", "val")},
            recipe=dict(epochs=30, batch_size=2, grad_accum_steps=8, run_test=False),
            stopping=dict(max_epochs=30, first_eligible_epoch=16, patience=5, min_delta=.001),
            versions=rf.versions(), code=rf.code_identity(), initialization_sha256=rf.file_hash(self.pretrained))
        rf.atomic_json(self.baseline, self.reference / "run_config.json")
        rf.atomic_json(dict(min_score=.01, max_detections=100, operating_confidence=.5),
                       self.reference / "evaluation_settings.json")
        with patch.object(rf, "read_rgb", return_value=np.zeros((16, 20, 3), dtype=np.uint8)):
            rf.export_rf_data(self.rows, self.root, self.reference / "data", "data-a")

    def tearDown(self):
        self.temp.cleanup()

    def configure(self, name="resolution640_v1", resolution=640):
        return res.configure(self.root, self.reference, name, self.rows, "data-a", self.pretrained, resolution)

    def test_only_resolution_changes_and_reference_files_remain_unchanged(self):
        before = {p: rf.file_hash(p) for p in self.reference.rglob("*") if p.is_file()}
        directory, config = self.configure()
        for field in ("recipe", "stopping", "seed", "counts", "dataset", "initialization_sha256", "versions", "code"):
            self.assertEqual(config[field], self.baseline[field])
        chosen, signature = res.prepare_shared_data(self.rows, self.reference / "data", directory / "data", "data-a")
        self.assertEqual(signature, "data-a")
        self.assertEqual(chosen.image_path.tolist(), self.rows.image_path.tolist())
        rf.validate_export(chosen, directory / "data", signature)
        valid = json.loads((directory / "data/coco/valid/_annotations.coco.json").read_text())
        alias = json.loads((directory / "data/coco/test/_annotations.coco.json").read_text())
        self.assertEqual(valid, alias)
        self.assertEqual(len(valid["images"]), 2)
        self.assertEqual(len(valid["annotations"]), 1)
        self.assertEqual(before, {p: rf.file_hash(p) for p in self.reference.rglob("*") if p.is_file()})

    def test_destinations_resolution_changed_config_and_changed_pixels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "own artifact"):
            self.configure(name="full_baseline_v1")
        with self.assertRaisesRegex(ValueError, "multiple of 32"):
            self.configure(resolution=641)
        directory, _ = self.configure()
        with self.assertRaisesRegex(ValueError, "Incompatible configuration"):
            self.configure(resolution=576)
        with self.assertRaisesRegex(ValueError, "separate"):
            res.prepare_shared_data(self.rows, self.reference / "data", self.reference / "data", "data-a")
        Image.new("RGB", (20, 16), "red").save(self.rows.iloc[0].image_path)
        with self.assertRaisesRegex(ValueError, "Changed image"):
            res.prepare_shared_data(self.rows, self.reference / "data", directory / "data", "data-a")

    def test_changed_selected_boxes_cannot_drop_a_real_animal(self):
        directory, _ = self.configure()
        selected = self.rows.copy(deep=True)
        selected.at[0, "gt_boxes"] = []
        with self.assertRaisesRegex(ValueError, "content or image paths changed"):
            res.prepare_shared_data(self.rows, self.reference / "data", directory / "data", "data-a", selected)

    def test_resume_retains_timings_and_rejects_a_different_resolution(self):
        directory, config = self.configure()
        run = res.make_run(directory / "models/rfdetr_small", config)
        for epoch, seconds in enumerate((120, 120, 120, 240), 1):
            run.record(epoch, .5, {"train_seconds": seconds-20, "val_seconds": 20})
        run.commit({"optimizer_states": [{"test": 1}], "lr_schedulers": [{"epoch": 4}]}, {"model": torch.ones(1)})
        resumed = res.make_run(run.directory, config)
        action, state = resumed.inspect()
        self.assertEqual(action, "resume")
        self.assertEqual(state["optimizer_states"], [{"test": 1}])
        estimate = res.time_estimate(resumed.history, 30)
        self.assertAlmostEqual(estimate["first3_budget_hours"], 1.)
        self.assertAlmostEqual(estimate["seconds_per_epoch_recent3"], 160.)
        self.assertAlmostEqual(estimate["remaining_to_max_hours"], 26*160/3600)
        self.assertEqual(res.time_estimate(resumed.history, 30, finished=True)["remaining_active_hours"], 0)
        self.assertIsNone(res.time_estimate(resumed.history[:2], 30))
        changed = deepcopy(config)
        changed["resolution"] = 512
        with self.assertRaisesRegex(ValueError, "incompatible"):
            res.make_run(run.directory, changed).inspect()

    def test_native_adapter_receives_640_and_full_resume_path(self):
        directory, config = self.configure()
        res.prepare_shared_data(self.rows, self.reference / "data", directory / "data", "data-a")
        run = res.make_run(directory / "models/rfdetr_small", config)
        run.record(1, .5, {"train_seconds": 100, "val_seconds": 20})
        run.commit({"optimizer_states": [], "lr_schedulers": [], "callbacks": {}, "loops": {}}, {"model": torch.ones(1)})
        fake_model = SimpleNamespace(model_dump=lambda **kw: {"resolution": 640})
        fake_train = SimpleNamespace(model_dump=lambda **kw: {"epochs": 30, "resume": str(run.latest)})
        detector = SimpleNamespace(model_config=fake_model, _align_num_classes_from_dataset=MagicMock(),
                                   get_train_config=MagicMock(return_value=fake_train))
        trainer = SimpleNamespace(callbacks=[], fit=MagicMock())
        with patch("rfdetr.RFDETRSmall", return_value=detector) as constructor, \
             patch("rfdetr.training.RFDETRModelModule", return_value=object()), \
             patch("rfdetr.training.RFDETRDataModule", return_value=object()), \
             patch("rfdetr.training.build_trainer", return_value=trainer), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "empty_cache"), patch.object(torch.hub, "set_dir"):
            res.train_resolution(run, self.rows, directory / "data", self.pretrained)
        self.assertEqual(constructor.call_args.kwargs["resolution"], 640)
        self.assertEqual(constructor.call_args.kwargs["pretrain_weights"], str(self.pretrained))
        self.assertEqual(detector.get_train_config.call_args.kwargs["resume"], str(run.latest))
        self.assertEqual(trainer.fit.call_args.kwargs, {"ckpt_path": str(run.latest), "weights_only": False})
        self.assertEqual(len(trainer.callbacks), 1)

    def test_reference_cache_is_read_only_and_explicit_rerun_writes_only_new_folder(self):
        directory, config = self.configure()
        val = self.rows.query("split == 'val'").reset_index(drop=True)
        records = [dict(sample_id=r.sample_id, video_id=r.video_id, frame=r.centre_frame,
                        width=r.width, height=r.height, gt_boxes=r.gt_boxes, pred_boxes=r.gt_boxes,
                        scores=[.9]*len(r.gt_boxes), inference_seconds=.1) for r in val.itertuples()]
        def historical_only(name, *args, **kwargs):
            return records if name == "full_baseline" else None
        with patch.object(rf, "cached_validation", side_effect=historical_only) as cache:
            predictions, _, status = res.evaluate(config, val, directory, directory / "missing.pth", device="cpu")
        self.assertEqual(set(predictions), {"reference_512"})
        original = next(call for call in cache.call_args_list if call.args[0] == "full_baseline")
        self.assertFalse(original.kwargs["run"])
        self.assertEqual(original.args[3], self.reference / "predictions")
        self.assertEqual(status.set_index("model").loc["resolution_640", "status"], "pending")
        with patch.object(rf, "cached_validation", side_effect=lambda name, *a, **kw: records if name == "reference_512" else None) as cache:
            res.evaluate(config, val, directory, directory / "missing.pth", device="cpu", rerun_reference=True)
        reference_call = cache.call_args_list[0]
        self.assertTrue(reference_call.kwargs["run"])
        self.assertTrue(reference_call.kwargs["refresh"])
        self.assertEqual(reference_call.args[3], directory / "predictions")
        self.assertFalse(any(call.args[3] == self.reference / "predictions" for call in cache.call_args_list))

    def test_notebook_new_cells_are_safe_and_existing_results_are_preserved(self):
        notebook = json.loads((ROOT / "notebooks/chimp_rfdetr_tuning.ipynb").read_text(encoding="utf-8"))
        switches = {}
        saw_saved_result = False
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            saw_saved_result |= bool(cell["outputs"])
            if "R640_" in source:
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
            for node in tree.body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id.startswith("R640_"):
                            switches[target.id] = node.value.value
        self.assertTrue(saw_saved_result)
        self.assertEqual(switches["R640_RESOLUTION"], 640)
        for key in ("R640_PREPARE_DATA", "R640_RUN_SMOKE", "R640_RUN_TRAIN", "R640_RUN_VALIDATION",
                    "R640_RERUN_REFERENCE", "R640_RUN_FIGURES", "R640_REFRESH_PREDICTIONS"):
            self.assertIs(switches[key], False)


if __name__ == "__main__":
    unittest.main()
