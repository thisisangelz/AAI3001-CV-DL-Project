"""CPU orchestration checks; real checkpoint files and real detectors are untouched."""
import copy
import hashlib
import io
import json
from contextlib import redirect_stdout, ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
from video_pipeline import detector_training_benchmark as t


class ToyAdapter:
    updates = []

    def __init__(self, config):
        self.model = torch.nn.Linear(3, 1)
        self.config = config

    def optimizer(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=.01, momentum=.9)
        optimizer.register_step_post_hook(
            lambda *_: self.updates.append(self.model.weight.detach().clone()))
        return optimizer

    def epoch(self, epoch):
        pass

    def loss(self, images, boxes):
        target = torch.tensor([len(b) for b in boxes], dtype=torch.float32)
        return (self.model(images.mean((2, 3))).squeeze(-1) - target).square().mean()


class TrainingSpeedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cvdl-train-speed-")
        self.root = Path(self.temp.name)
        self.config = copy.deepcopy(t.bench.DEFAULTS)
        self.config.update(resolution=128, draws_per_epoch=32)
        records = []
        for i, (source, split) in enumerate([("chimpact", "train"), ("panaf500_chimp", "train"),
                                            ("chimpact", "val"), ("panaf500_chimp", "val")]):
            image = self.root / f"{i}.jpg"
            Image.fromarray(np.full((128, 128, 3), 30+i*20, dtype=np.uint8)).save(image)
            records.append(dict(sample_id=str(i), source_id=source, split=split,
                component_uid=f"{source}/{split}", video_id=f"{source}/{split}",
                centre_frame=0, width=128, height=128,
                gt_boxes=[[20., 20., 80., 100.]] if i % 2 == 0 else [],
                image_path=str(image), video_path="unused"))
        self.rows = pd.DataFrame(records)
        self.sources = {}
        for key in ["yolo26n", "fasterrcnn_mobile"]:
            source = self.root / "original" / key
            source.mkdir(parents=True)
            torch.manual_seed(123)
            torch.save(ToyAdapter(self.config).model.state_dict(), source / "best.pt")
            for name in ["last.pt", "history.csv", "run_config.json", "status.json"]:
                (source / name).write_text("read-only sentinel", encoding="utf-8")
            self.sources[key] = source
        self.load_order = []
        ToyAdapter.updates = []
        self.stack = ExitStack()
        self.stack.enter_context(patch.dict(t.PROFILES, {"short": 2, "long": 3}))
        self.stack.enter_context(patch.object(t.compat, "audit_sources", side_effect=self.audits))
        self.stack.enter_context(patch.object(t.compat, "load_selected", side_effect=self.load))
        self.stdout = self.stack.enter_context(redirect_stdout(io.StringIO()))

    def tearDown(self):
        self.stack.close()
        self.temp.cleanup()

    def audits(self, sources, *args):
        return {key: dict(model=key, source=str(path), signature="toy-"+key, best_epoch=1,
                    best_sha256=t.bench.rf.file_hash(Path(path)/"best.pt")) for key, path in sources.items()}

    def load(self, source, key, rows, pin, config, device):
        self.load_order.append(key)
        adapter = ToyAdapter(config)
        adapter.model.load_state_dict(torch.load(Path(source)/"best.pt", weights_only=True))
        return adapter, Path(source)/"best.pt", self.audits({key: source})[key]

    def prepare(self, **kwargs):
        return t.prepare(self.sources, self.rows, {}, self.config, self.root / "reports",
                         repeats=2, warmup=1, device="cpu", **kwargs)

    def snapshot(self):
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (self.root / "original").rglob("*") if p.is_file()}

    def test_profiles_paths_and_training_only_pool(self):
        short = self.prepare()
        long = self.prepare(profile="long")
        self.assertNotEqual(short["directory"], long["directory"])
        self.assertFalse(Path(short["directory"]).exists())
        changed = self.rows.copy()
        changed.loc[changed.split.eq("val"), "gt_boxes"] = changed.loc[changed.split.eq("val"), "gt_boxes"].map(lambda _: [])
        same = t.prepare(self.sources, changed, {}, self.config, self.root / "reports",
                         repeats=2, warmup=1, device="cpu")
        self.assertEqual(short["identity"]["train_pool_sha256"], same["identity"]["train_pool_sha256"])
        with self.assertRaises(ValueError):
            self.prepare(profile="unknown")
        with self.assertRaises(ValueError):
            t.prepare(self.sources, self.rows, {}, self.config, self.sources["yolo26n"] / "bad",
                      repeats=2, device="cpu")

    def test_real_updates_fair_draws_source_preservation_and_cached_reuse(self):
        plan = self.prepare()
        before = self.snapshot()
        rng = torch.get_rng_state().clone()
        frame = t.run(plan, self.rows, {}, self.config, progress=False)
        self.assertTrue(frame.status.eq("finished").all())
        self.assertTrue(frame.training_images_per_second.gt(0).all())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(before, self.snapshot())
        self.assertEqual(self.load_order, ["yolo26n", "fasterrcnn_mobile", "fasterrcnn_mobile", "yolo26n"])
        self.assertEqual(len(ToyAdapter.updates), 12)  # Four trials, each with 1 warm-up + 2 measured updates.
        original = torch.load(self.sources["yolo26n"] / "best.pt", weights_only=True)["weight"]
        self.assertFalse(torch.equal(original, ToyAdapter.updates[0]))
        records = t._records(plan)
        for repeat in [1, 2]:
            trial = [r for r in records if r["repeat"] == repeat]
            self.assertEqual(len({r["draw_sequence_sha256"] for r in trial}), 1)
            self.assertTrue(all(r["measured_images"] == 32 for r in trial))
        with patch.object(t, "_trial", side_effect=AssertionError("Completed trials must be reused")):
            t.run(plan, self.rows, {}, self.config, progress=False)
        self.assertEqual(len(self.load_order), 4)
        self.assertTrue((Path(plan["directory"]) / "summary.csv").is_file())
        self.assertTrue((Path(plan["directory"]) / "trials.csv").is_file())
        self.assertIsNotNone(t.plot(plan))

    def test_partial_failure_resumes_only_unfinished_trial(self):
        plan = self.prepare()
        real = t._trial
        def fail_once(plan, key, repeat, *args, **kwargs):
            if key == "yolo26n" and repeat == 0:
                raise RuntimeError("Synthetic interruption")
            return real(plan, key, repeat, *args, **kwargs)
        with patch.object(t, "_trial", side_effect=fail_once):
            frame = t.run(plan, self.rows, {}, self.config, progress=False)
        self.assertEqual(frame.set_index("model").loc["yolo26n", "status"], "error")
        loaded_before = len(self.load_order)
        frame = t.run(plan, self.rows, {}, self.config, progress=False)
        self.assertEqual(len(self.load_order), loaded_before + 1)
        self.assertTrue(frame.status.eq("finished").all())
        self.assertTrue(list((Path(plan["directory"]) / "yolo26n").glob("error_*.json")))

    def test_stale_inputs_and_nonfinite_loss_are_rejected(self):
        plan = self.prepare()
        changed = self.rows.copy()
        changed.loc[0, "width"] = 129
        with self.assertRaises(ValueError):
            t.run(plan, changed, {}, self.config, progress=False)
        with patch.object(ToyAdapter, "loss", return_value=torch.tensor(float("nan"), requires_grad=True)):
            frame = t.run(plan, self.rows, {}, self.config, progress=False)
        self.assertTrue(frame.status.eq("error").all())
        checkpoint = self.sources["yolo26n"] / "best.pt"
        checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            t.run(plan, self.rows, {}, self.config, progress=False)


if __name__ == "__main__":
    unittest.main()
