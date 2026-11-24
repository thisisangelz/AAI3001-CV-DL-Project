"""Scope, endpoint deduplication, resume guards and no-update loss behaviour."""
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

from notebooks.video_pipeline import mobilenet_external_evaluation as ext
from notebooks.video_pipeline.chimpbehave_review import FRIEND1, FRIEND2
from notebooks.video_pipeline.viewer import Box, Source


class ExternalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        with sqlite3.connect(self.root / "manifest.sqlite") as db:
            db.execute("CREATE TABLE videos(video_uid,video_sha256,source_group,source_id)")
            db.execute("CREATE TABLE split_assignments(source_group,component_uid)")
            db.execute("INSERT INTO split_assignments VALUES('chimpbehave/parent','component')")
            db.executemany("INSERT INTO videos VALUES(?,?,?,?)", [
                ("chimpbehave/a", "hash-a", "chimpbehave/parent", "chimpbehave"),
                ("chimpbehave/b", "hash-b", "chimpbehave/parent", "chimpbehave")])
        db.close()

    def tearDown(self):
        self.temp.cleanup()

    def catalog(self, both=False, invalid=False):
        videos = {name: dict(video_uid="chimpbehave/" + name, frame_count=3,
            width=96, height=64, fps_num=25, fps_den=1, source_group="chimpbehave/parent",
            extra_json=json.dumps(dict(parent_first=0 if name == "a" else 2))) for name in ("a", "b")}

        def load(vid):
            boxes = (Box((10, 10, 200 if invalid else 30, 30)),)
            source = Source("review", "annotation", {(vid, f): boxes for f in range(3)})
            details = dict(patch_frames={0, 2}, approved_frames={0}, stored_per_frame={f: 1 for f in range(3)})
            return SimpleNamespace(videos={vid: self.root / (vid + ".mp4")}), {FRIEND1: source, FRIEND2: source}, details

        return SimpleNamespace(build=self.root, videos=videos, video_ids=["a", "b"] if both else ["a"],
                               tasks={"b": {}} if both else {}, load_video=load)

    def test_friend1_scope_does_not_expand_to_untouched_frames(self):
        rows, excluded = ext.annotation_rows(self.catalog(), self.root)
        self.assertEqual(rows.centre_frame.tolist(), [0, 2])
        self.assertTrue(excluded.empty)
        rows, _ = ext.annotation_rows(self.catalog(), self.root, "export_approved_frames")
        self.assertEqual(rows.centre_frame.tolist(), [0])
        rows, _ = ext.annotation_rows(self.catalog(), self.root, "all_clip_frames")
        self.assertEqual(rows.centre_frame.tolist(), [0, 1, 2])

    def test_shared_parent_endpoint_excludes_both_annotations(self):
        rows, excluded = ext.annotation_rows(self.catalog(both=True), self.root)
        self.assertEqual(len(excluded), 2)
        self.assertEqual(set(excluded.parent_frame), {2})
        self.assertEqual(set(rows.parent_frame), {0, 3, 4})
        self.assertFalse(rows.duplicated(["recording_group", "parent_frame"]).any())

    def test_invalid_annotation_and_changed_frozen_build_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid reviewed box"):
            ext.annotation_rows(self.catalog(invalid=True), self.root)
        with self.assertRaisesRegex(ValueError, "CURRENT differs"):
            ext.annotation_rows(self.catalog(), self.root / "other")

    def test_percentage_interpolation_boundary_roundoff_is_canonicalised(self):
        catalog = self.catalog()
        original = catalog.load_video

        def load(vid):
            dataset, sources, details = original(vid)
            sources[FRIEND1].frames[vid, 0] = (Box((10, 10, 96 + 1e-12, 64 + 1e-12)),)
            return dataset, sources, details

        catalog.load_video = load
        rows, _ = ext.annotation_rows(catalog, self.root)
        self.assertEqual(rows.iloc[0].gt_boxes, [[10, 10, 96, 64]])

    def frame_rows(self, count=3):
        rows = []
        for i in range(count):
            image = self.root / f"image_{i}.jpg"
            Image.fromarray(np.zeros((64, 96, 3), dtype=np.uint8)).save(image)
            rows.append(dict(sample_id=f"sample-{i}", source_id="chimpbehave", video_id="chimpbehave/a",
                centre_frame=i, component_uid="component", width=96, height=64, gt_boxes=[[10, 10, 30, 30]],
                image_path=str(image), recording_group="chimpbehave/parent", reviewer="Friend 1"))
        return pd.DataFrame(rows)

    def test_prediction_resume_retains_empty_outputs_and_rejects_partial_final_report(self):
        rows = self.frame_rows()
        context = dict(run_dir=self.root, external=rows, config=ext.bench.DEFAULTS.copy(),
            identity=dict(shard_frames=2, inference_batch=1), device="cpu")
        calls = []

        class Adapter:
            device = "cpu"

            def predict(self, images):
                calls.extend(range(len(images)))
                return [([], []) for _ in images]

        with patch.object(ext, "check_context"), patch.object(ext, "_verify_images"), patch.object(ext, "load_control", return_value=Adapter()):
            first = ext.predict(context, run=True, max_new_shards=1)
            self.assertFalse(first["status"]["complete"])
            self.assertEqual(len(calls), 2)
            with self.assertRaisesRegex(ValueError, "Complete external inference"):
                ext.report(context, run=True)
            second = ext.predict(context, run=True)
            self.assertTrue(second["status"]["complete"])
            self.assertEqual(len(calls), 3)
            self.assertEqual([r["scores"] for r in second["records"]], [[], [], []])
            # A changed GT cannot accidentally reuse old prediction shards.
            context["external"].at[0, "gt_boxes"] = [[0, 0, 20, 20]]
            with self.assertRaisesRegex(ValueError, "Stale prediction shard"):
                ext.predict(context)

    def test_changed_image_hash_is_rejected(self):
        rows = self.frame_rows(1)
        rows["source_id"] = "chimpact"
        reference = self.root / "reference"
        (reference / "data").mkdir(parents=True)
        (reference / "data/image_index.json").write_text(json.dumps({"sample-0": "wrong"}))
        with self.assertRaisesRegex(ValueError, "Image hash mismatch"):
            ext._verify_images(dict(reference=reference), rows)

    def test_final_report_keeps_empty_frames_and_percent_units(self):
        rows = self.frame_rows(2).to_dict("records")
        external_records = []
        for i, row in enumerate(rows):
            record = {k: row[k] for k in ("sample_id", "source_id", "video_id", "centre_frame",
                "component_uid", "width", "height", "gt_boxes", "reviewer", "recording_group")}
            record.update(pred_boxes=[[10, 10, 30, 30]], scores=[.9])
            if i == 1:
                record["gt_boxes"] = []
            external_records.append(record)
        validation = [{**external_records[0], "source_id": source, "sample_id": source} for source in ("chimpact", "panaf500_chimp")]
        cache = self.root / "validation.json"
        cache.write_text("{}")
        context = dict(run_dir=self.root, identity=dict(threshold=.5))

        def predictions(context, scope):
            return dict(status=dict(complete=scope == "external"), records=external_records if scope == "external" else [])

        with patch.object(ext, "predict", side_effect=predictions), patch.object(ext, "validation_records", return_value=(validation, cache)):
            result = ext.report(context, run=True)
        pooled = result["comparison"].loc[lambda x: x.group.eq("all_reviewed_frames")].iloc[0]
        self.assertEqual(pooled.frames, 2)
        self.assertEqual(pooled.GT, 1)
        self.assertEqual(pooled.precision50, 50)
        self.assertEqual(pooled.recall50, 100)
        self.assertEqual(pooled.FP_per_frame, .5)
        self.assertEqual(len(result["external_by_recording"]), 1)

    def test_loss_batches_resume_without_publishing_partial_means(self):
        rows = self.frame_rows(2)
        context = dict(run_dir=self.root, config=ext.bench.DEFAULTS.copy(), identity=dict(loss_repeats=2),
            train_diagnostic=rows, val_diagnostic=rows, external_diagnostic=rows, device="cpu")
        calls = []

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rpn = torch.nn.Identity()
                self.roi_heads = torch.nn.Identity()

            def forward(self, images, targets):
                calls.append(len(images))
                return dict(loss_classifier=torch.tensor(1.), loss_box_reg=torch.tensor(2.))

        adapter = SimpleNamespace(model=Model(), device=torch.device("cpu"))
        with patch.object(ext, "check_context"), patch.object(ext, "_verify_images"), patch.object(ext, "load_control", return_value=adapter):
            first = ext.loss_diagnostics(context, run=True, max_new_batches=1)
            self.assertFalse(first["status"]["complete"])
            self.assertTrue(first["summary"].empty)
            final = ext.loss_diagnostics(context, run=True)
            self.assertTrue(final["status"]["complete"])
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(final["summary"]), 3)
            self.assertEqual(final["summary"].total_loss.tolist(), [3., 3., 3.])
            self.assertEqual(final["summary"].frames.tolist(), [2, 2, 2])

    def test_loss_mode_freezes_batchnorm_and_restores_modes_buffers_and_rng_on_error(self):
        model = torch.nn.Module()
        model.rpn, model.roi_heads = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        model.backbone = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(.5))
        model.train()
        modes = [m.training for m in model.modules()]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            with ext.loss_mode(model):
                self.assertTrue(model.training and model.rpn.training and model.roi_heads.training)
                self.assertFalse(model.backbone[0].training)
                self.assertFalse(model.backbone[1].training)
                self.assertFalse(torch.is_grad_enabled())
                model.backbone(torch.rand(4, 2))
                # Even an unexpected buffer mutation is restored on failure.
                model.backbone[0].running_mean.add_(1)
                raise RuntimeError("injected failure")
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(state[k], v) for k, v in model.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
