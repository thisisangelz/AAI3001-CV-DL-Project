"""Full-pipeline unit tests. Fixtures confined to the new full-run directory."""
import ast
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import full_oof as full


class FullOOFTests(unittest.TestCase):
    def test_native_raw_mapping(self):
        for raw, expected in (([0], [0]), ([1], [1]), ([22], [22]), ([0, 19], [0, 19]), ([4], [4]), ([], [])):
            with self.subTest(raw=raw):
                self.assertEqual(np.flatnonzero(full.pilot.encode_raw(raw)).tolist(), expected)
        self.assertEqual(full.pilot.CLASSES[0], "moving")
        self.assertEqual(full.pilot.CLASSES[22], "displaying")

    def test_invalid_ids(self):
        for bad in (-1, 23, True, "0", None, 1.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                full.pilot.encode_raw([bad])

    def test_alignment(self):
        full.pilot.verify_alignment(["a", "b"], ["a", "b"])
        for ids in (["b", "a"], ["a"], ["a", "a"]):
            with self.assertRaises(ValueError):
                full.pilot.verify_alignment(["a", "b"], ids)

    def test_same_recording_group(self):
        a = full.pilot.session_id("ParentSession_clip_0_1000")
        b = full.pilot.session_id("ParentSession_clip_1000_2000")
        self.assertEqual(a, b)

    def test_all_candidate_folds(self):
        groups = np.repeat(np.array(list("abcdefg")), 3)
        for count in (3, 4, 5):
            folds = list(GroupKFold(count).split(np.zeros(len(groups)), groups=groups))
            self.assertTrue(np.all(full.pilot.validate_folds(groups, folds) == 1))
            for train, held in folds:
                self.assertFalse(set(groups[train]) & set(groups[held]))

    def test_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError, "Session leakage"):
            full.pilot.validate_folds(np.array(["a", "a", "b", "c"]), [(np.array([0, 2]), np.array([1, 3]))])

    def test_duplicate_heldout_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly once"):
            full.pilot.validate_folds(np.array(["a", "b", "c"]), [(np.array([0, 1]), np.array([2]))]*2)

    def test_support_states(self):
        self.assertEqual(full.support_status(0, 20, 0), "NO_POSITIVE_TRAINING_SUPPORT")
        self.assertEqual(full.support_status(2, 20, 1), "ONE_POSITIVE_SESSION")
        self.assertEqual(full.support_status(3, 20, 2), "TWO_POSITIVE_SESSIONS")
        self.assertEqual(full.support_status(4, 20, 3), "SUPPORTED")
        self.assertEqual(full.support_status(20, 0, 3), "NO_NEGATIVE_TRAINING_SUPPORT")

    def test_probability_shape_range(self):
        full.pilot.validate_probabilities(np.full((4, 23), .5), 4)
        for array in (np.zeros((4, 22)), np.full((4, 23), np.nan), np.full((4, 23), -1), np.full((4, 23), 1.01)):
            with self.assertRaises(ValueError):
                full.pilot.validate_probabilities(array, 4)

    def test_source_protection(self):
        for outside in ("../pre_cleanlab_oof_pilot/corrected_targets_v1.pt", str(full.pilot.RAW / "old.json"),
                        str(full.PROJECT / "data_audit/report.md"), str(full.pilot.ARTIFACTS / "linear_head.pt"),
                        str(full.PROJECT / "data/ChimpACT_release_v1/videos_full/source.mp4")):
            with self.subTest(outside=outside), self.assertRaises(ValueError):
                full.path(outside)

    def test_immutable_output_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory(dir=full.ROOT) as temporary:
            with patch.object(full, "ROOT", Path(temporary)):
                full.bytes_file("fixture.bin", b"source")
                full.bytes_file("fixture.bin", b"source")
                with self.assertRaisesRegex(ValueError, "differs"):
                    full.bytes_file("fixture.bin", b"different")
                self.assertEqual((Path(temporary)/"fixture.bin").read_bytes(), b"source")

    def test_progress_replacement_is_scoped(self):
        with tempfile.TemporaryDirectory(dir=full.ROOT) as temporary:
            with patch.object(full, "ROOT", Path(temporary)):
                full.update_progress(dict(committed=2))
                full.update_progress(dict(committed=4))
                self.assertEqual(full.read_json("features/extraction_progress.json")["committed"], 4)

    def test_old_cache_target_access_forbidden(self):
        class Guard(dict):
            def __getitem__(self, key):
                if key not in ("features", "sample_ids"):
                    raise AssertionError(key)
                return super().__getitem__(key)
        feature, ids = full.pilot.extract_features_and_ids(Guard(features=torch.zeros((2, 1024)), sample_ids=["a", "b"]))
        self.assertEqual(feature.shape, (2, 1024))
        self.assertEqual(ids, ["a", "b"])

    def test_numpy_metadata_normalization(self):
        config = full.jsonable(dict(sessions=[np.str_("a")], fold=np.int64(1)))
        self.assertIs(type(config["sessions"][0]), str)
        stream = io.BytesIO()
        torch.save(dict(config=config, weights=full.pilot.LinearHead().state_dict()), stream)
        stream.seek(0)
        self.assertEqual(torch.load(stream, weights_only=True)["config"], config)

    def test_committed_shards_resume_and_validate_ids(self):
        with tempfile.TemporaryDirectory(dir=full.ROOT) as temporary:
            with patch.object(full, "ROOT", Path(temporary)):
                full.json_file("features/extraction_config.json", {"test": True})
                full.save_shard(["new"], [torch.zeros((1, 1024))])
                result = full.committed_features([dict(sample_id="old"), dict(sample_id="new")], {"old": 0})
                self.assertEqual(set(result), {"new"})
                full.save_shard(["new"], [torch.zeros((1, 1024))])
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    full.committed_features([dict(sample_id="old"), dict(sample_id="new")], {"old": 0})

    def test_shards_reject_wrong_extraction_config(self):
        with tempfile.TemporaryDirectory(dir=full.ROOT) as temporary:
            with patch.object(full, "ROOT", Path(temporary)):
                full.json_file("features/extraction_config.json", {"test": True})
                full.pt_file("features/shards/shard_fixture.pt", dict(sample_ids=["a"], features=torch.zeros((1, 1024)), extraction_config_sha256="incorrect"))
                with self.assertRaisesRegex(ValueError, "config mismatch"):
                    full.committed_features([dict(sample_id="a")], {})

    def test_no_pilot_writes_or_head_initialization(self):
        tree = ast.parse(Path(full.__file__).read_text())
        forbidden = {"main", "train_folds", "write_pt", "write_csv", "write_json", "write_text", "destination"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "pilot":
                    self.assertNotIn(node.func.attr, forbidden)
        self.assertEqual(sum(p.numel() for p in full.pilot.LinearHead().parameters()), 25623)


if __name__ == "__main__":
    unittest.main(verbosity=2)
