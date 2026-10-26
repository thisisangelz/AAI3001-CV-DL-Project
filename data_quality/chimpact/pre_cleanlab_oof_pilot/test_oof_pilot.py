"""Targeted isolated tests; never touch real datasets/caches or fit a head."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
import io

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import build_oof_pilot as pilot


class LabelTests(unittest.TestCase):
    def test_native_order(self):
        names = pilot.class_order(pilot.ACTION_LIST)
        self.assertEqual(len(names), 23)
        self.assertEqual(names[0], "moving")
        self.assertEqual(names[1], "climbing")
        self.assertEqual(names[2], "resting")
        self.assertEqual(names[22], "displaying")

    def test_zero_is_moving(self):
        self.assertEqual(np.flatnonzero(pilot.encode_raw([0])).tolist(), [0])

    def test_one_is_climbing(self):
        self.assertEqual(np.flatnonzero(pilot.encode_raw([1])).tolist(), [1])

    def test_last_is_displaying(self):
        self.assertEqual(np.flatnonzero(pilot.encode_raw([22])).tolist(), [22])

    def test_multilabel_with_zero(self):
        target = pilot.encode_raw([0, 19])
        self.assertEqual(np.flatnonzero(target).tolist(), [0, 19])
        self.assertEqual(float(target.sum()), 2)

    def test_four_not_sleeping(self):
        self.assertEqual(np.flatnonzero(pilot.encode_raw([4])).tolist(), [4])
        self.assertEqual(pilot.CLASSES[4], "solitary object playing")

    def test_empty_is_valid(self):
        self.assertEqual(pilot.encode_raw([]).sum(), 0)

    def test_invalid_ids_raise(self):
        for invalid in (-1, 23, 1000, True, False, 1.0, "0", None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Invalid raw"):
                pilot.encode_raw([invalid])

    def test_missing_not_silently_empty(self):
        with self.assertRaisesRegex(ValueError, "must be a list"):
            pilot.encode_raw(None)

    def test_session_rule(self):
        self.assertEqual(pilot.session_id("ParentSession_clip_1000_2000"), "ParentSession")
        with self.assertRaises(ValueError):
            pilot.session_id("malformed_video")

    def test_frame_zero_identity(self):
        self.assertEqual(pilot.sample_identity("Parent_clip_0_1000__f000000__chimpabc"),
                         ("Parent_clip_0_1000", 0, "abc"))


class IntegrityTests(unittest.TestCase):
    def test_matching_ids(self):
        pilot.verify_alignment(["a", "b"], ["a", "b"])

    def test_reordered_targets_fail(self):
        with self.assertRaisesRegex(ValueError, "order differ"):
            pilot.verify_alignment(["a", "b"], ["b", "a"])

    def test_duplicate_ids_fail(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pilot.verify_alignment(["a", "a"], ["a", "a"])

    def test_cache_targets_never_read(self):
        class PoisonTargets(dict):
            def __getitem__(self, key):
                if key not in ("features", "sample_ids"):
                    raise AssertionError("Unsafe cached metadata accessed")
                return super().__getitem__(key)
        cache = PoisonTargets(features=torch.zeros((2, 1024)), sample_ids=["a", "b"])
        features, ids = pilot.extract_features_and_ids(cache)
        self.assertEqual(ids, ["a", "b"])
        features[0, 0] = 1
        self.assertEqual(cache["features"][0, 0].item(), 0)

    def test_nonfinite_features_fail(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            pilot.extract_features_and_ids(dict(features=torch.full((1, 1024), float("nan")), sample_ids=["a"]))

    def test_group_isolation_and_exact_coverage(self):
        groups = np.array(["a", "a", "b", "b", "c", "d", "e", "f"])
        folds = list(GroupKFold(3).split(np.zeros(len(groups)), groups=groups))
        self.assertTrue(np.all(pilot.validate_folds(groups, folds) == 1))
        for train, held in folds:
            self.assertFalse(set(groups[train]) & set(groups[held]))

    def test_session_leakage_fails(self):
        groups = np.array(["a", "a", "b", "c"])
        with self.assertRaisesRegex(ValueError, "Session leakage"):
            pilot.validate_folds(groups, [(np.array([0, 2]), np.array([1, 3]))])

    def test_repeated_heldout_coverage_fails(self):
        groups = np.array(["a", "b", "c"])
        one = (np.array([0, 1]), np.array([2]))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            pilot.validate_folds(groups, [one, one])

    def test_probabilities_valid(self):
        pilot.validate_probabilities(np.full((7, 23), 0.3), 7)

    def test_probability_shape_fails(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            pilot.validate_probabilities(np.zeros((7, 22)), 7)

    def test_probability_range_and_finiteness_fail(self):
        for invalid in (-0.01, 1.01, float("nan"), float("inf")):
            value = np.zeros((2, 23))
            value[0, 0] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                pilot.validate_probabilities(value, 2)

    def test_unsupported_columns_retained(self):
        targets = np.zeros((6, 23), dtype=np.float32)
        targets[0, 0] = 1
        groups = np.array(list("abcdef"))
        folds = list(GroupKFold(3).split(targets, groups=groups))
        support, mask = pilot.fold_support(targets, groups, folds, pilot.CLASSES)
        self.assertEqual(mask.shape, (6, 23))
        self.assertEqual(len(support), 3 * 2 * 23)
        self.assertFalse(mask[:, 1:].any())

    def test_fold_weight_formula_and_cap(self):
        targets = torch.zeros((101, 23))
        targets[0, 0] = 1
        targets[:25, 1] = 1
        weights = pilot.positive_weights(targets)
        self.assertEqual(weights[0].item(), 50)
        self.assertAlmostEqual(weights[1].item(), 76/25, places=6)
        self.assertEqual(weights[2].item(), 1)

    def test_exact_lightweight_architecture(self):
        head = pilot.LinearHead()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 25623)
        self.assertIsInstance(head.net[0], torch.nn.LayerNorm)
        self.assertIsInstance(head.net[1], torch.nn.Linear)

    def test_session_metadata_restricted_checkpoint_loading(self):
        groups = np.array(["a", "b", "a"])
        config = dict(train_sessions=sorted(set(map(str, groups[:2]))),
                      held_out_sessions=sorted(set(map(str, groups[2:]))))
        stream = io.BytesIO()
        torch.save(dict(model_state=pilot.LinearHead().state_dict(), config=config), stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=True)
        self.assertEqual(restored["config"], config)


class SourceSafetyTests(unittest.TestCase):
    def test_cannot_escape_output_directory(self):
        for outside in ("../labels.json", "../../old_cache.pt", str(pilot.ARTIFACTS / "linear_head.pt"),
                        str(pilot.RAW / "source.json"), str(pilot.PROJECT / "data_audit/report.md")):
            with self.subTest(outside=outside), self.assertRaises(ValueError):
                pilot.destination(pilot.OUTPUT, outside)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=pilot.OUTPUT) as temporary:
            existing = Path(temporary) / "old.pt"
            existing.write_bytes(b"unchanged fixture")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                pilot.destination(temporary, "old.pt")
            self.assertEqual(existing.read_bytes(), b"unchanged fixture")

    def test_source_hash_detects_change(self):
        with tempfile.TemporaryDirectory(dir=pilot.OUTPUT) as temporary:
            source = Path(temporary) / "fixture.json"
            source.write_text("[]")
            snapshot = pilot.snapshot_sources([source])
            pilot.verify_sources(snapshot)
            source.write_text("[0]")
            with self.assertRaisesRegex(ValueError, "source changed"):
                pilot.verify_sources(snapshot)

    def test_raw_frame_geometry_and_ambiguous_matches(self):
        with tempfile.TemporaryDirectory(dir=pilot.OUTPUT) as temporary:
            path = Path(temporary) / "fixture.json"
            payload = dict(images=[dict(id=7, file_name="images/000000.jpg", width=100, height=80)],
                           annotations=[dict(id=0, image_id=7, bbox_id_ori="chimp", bbox=[2, 3, 10, 20], behaviors=[0, 19])])
            path.write_text(json.dumps(payload))
            index = pilot.raw_index(path)
            position, annotation, image, frame_id = pilot.unique_raw_match(index, 0, "chimp", "fixture")
            self.assertEqual(frame_id, 0)
            self.assertEqual(pilot.raw_box(annotation, image), [2, 3, 12, 23])
            with self.assertRaisesRegex(ValueError, "Missing raw"):
                pilot.unique_raw_match(index, 10, "chimp", "fixture")
            payload["annotations"].append(payload["annotations"][0].copy())
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                pilot.unique_raw_match(pilot.raw_index(path), 0, "chimp", "fixture")

    def test_no_backbone_or_cleanlab_imports(self):
        tree = ast.parse(Path(pilot.__file__).read_text(encoding="utf-8"))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        self.assertFalse(any("privi" in name or "cleanlab" in name or "transformers" in name for name in imports))


if __name__ == "__main__":
    unittest.main(verbosity=2)
