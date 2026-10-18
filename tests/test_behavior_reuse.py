from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
import torch

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(root_dir)

from notebooks.video_pipeline.chimpact import (
    audit_manifest_splits,
    load_per_chimp_manifest,
    save_per_chimp_manifest,
    summarize_action_support,
    validate_per_chimp_manifest,
)
from notebooks.video_pipeline.datasets import (
    PerChimpRGBDataset,
    collate_per_chimp_samples,
    encode_multilabel_target,
)
from notebooks.video_pipeline.evaluation import (
    calibrated_multilabel_metrics,
    multilabel_metrics,
    no_skill_macro_ap,
    per_class_average_precision,
    select_global_threshold,
    select_per_class_thresholds,
    threshold_diagnostics,
)
from notebooks.video_pipeline.features import (
    PriViFeatureConfig,
    checkpoint_file_id,
    extract_privi_features,
    feature_cache_mismatches,
    load_compatible_feature_cache,
    load_frozen_privi,
    pool_privi_tokens,
    save_feature_cache,
)
from notebooks.video_pipeline.inference import (
    ActionThresholdConfig,
    decode_action_probabilities,
)


def _manifest(video_path: str = "video.mp4") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sample_id": "train-sample",
                "video_id": "session_clip_0_1000",
                "video_path": video_path,
                "centre_frame": 1,
                "chimp_id": "chimp-a",
                "bbox_xyxy": [0.0, 0.0, 8.0, 6.0],
                "action_ids": [1],
                "actions": ["moving"],
                "split": "train",
            },
            {
                "sample_id": "val-sample",
                "video_id": "session_clip_1000_2000",
                "video_path": video_path,
                "centre_frame": 1,
                "chimp_id": "chimp-b",
                "bbox_xyxy": [0.0, 0.0, 8.0, 6.0],
                "action_ids": [2],
                "actions": ["grooming"],
                "split": "val",
            },
            {
                "sample_id": "test-sample",
                "video_id": "other_clip_0_1000",
                "video_path": video_path,
                "centre_frame": 1,
                "chimp_id": "chimp-c",
                "bbox_xyxy": [0.0, 0.0, 8.0, 6.0],
                "action_ids": [1],
                "actions": ["moving"],
                "split": "test",
            },
        ]
    )


class ManifestReuseTests(unittest.TestCase):
    def test_per_chimp_manifest_validation_is_direct_and_strict(self) -> None:
        validated = validate_per_chimp_manifest(_manifest(), valid_action_ids={1, 2})
        self.assertEqual(validated["centre_frame"].tolist(), [1, 1, 1])

        duplicate = pd.concat([_manifest(), _manifest().iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
            validate_per_chimp_manifest(duplicate, valid_action_ids={1, 2})

        split_leakage = _manifest()
        split_leakage.loc[1, "video_id"] = split_leakage.loc[0, "video_id"]
        with self.assertRaisesRegex(ValueError, "same video"):
            validate_per_chimp_manifest(split_leakage, valid_action_ids={1, 2})

    def test_manifest_round_trip_audit_and_support(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "manifest.csv"
            original = _manifest()
            save_per_chimp_manifest(original, path, valid_action_ids={1, 2})
            loaded = load_per_chimp_manifest(path, valid_action_ids={1, 2})
            self.assertEqual(loaded.loc[0, "bbox_xyxy"], [0.0, 0.0, 8.0, 6.0])
            self.assertEqual(loaded.loc[0, "action_ids"], [1])
            self.assertEqual(loaded.loc[1, "actions"], ["grooming"])

            audit = audit_manifest_splits(loaded)
            recording_overlap = audit.query(
                "split_pair == 'train vs val' and unit == 'recording group'"
            ).iloc[0]
            self.assertEqual(recording_overlap.overlap_count, 1)
            self.assertEqual(recording_overlap.examples, "session")

            action_info = pd.DataFrame(
                [{"action_id": 1, "action": "moving"}, {"action_id": 2, "action": "grooming"}]
            )
            support = summarize_action_support(
                loaded, action_info, min_train_positives=2
            ).set_index("action_id")
            self.assertEqual(support.loc[1, "support_status"], "low train support")
            self.assertEqual(support.loc[2, "support_status"], "no train positives")

    def test_multilabel_encoding_supports_primary_action_subsets(self) -> None:
        target = encode_multilabel_target(
            [1, 3], {1: 0, 2: 1}, num_classes=2, unknown_action="ignore"
        )
        torch.testing.assert_close(target, torch.tensor([1.0, 0.0]))
        with self.assertRaises(KeyError):
            encode_multilabel_target([3], {1: 0, 2: 1}, num_classes=2)

    def test_per_chimp_collation_stacks_tensors_and_preserves_metadata(self) -> None:
        first = (
            torch.zeros(3, 2, 4, 4),
            torch.tensor([1.0, 0.0]),
            {"sample_id": "a", "centre_frame": 1},
        )
        second = (
            torch.ones(3, 2, 4, 4),
            torch.tensor([0.0, 1.0]),
            {"sample_id": "b", "centre_frame": 2},
        )
        videos, targets, metadata = collate_per_chimp_samples([first, second])

        self.assertEqual(tuple(videos.shape), (2, 3, 2, 4, 4))
        self.assertEqual(tuple(targets.shape), (2, 2))
        self.assertEqual([item["sample_id"] for item in metadata], ["a", "b"])
        with self.assertRaises(ValueError):
            collate_per_chimp_samples([])

    def test_per_chimp_dataset_returns_expected_shapes_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "video.avi"
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (8, 6)
            )
            if not writer.isOpened():
                self.skipTest("OpenCV video writer codec unavailable in this environment")
            for value in (20, 80, 140):
                writer.write(np.full((6, 8, 3), value, dtype=np.uint8))
            writer.release()

            dataset = PerChimpRGBDataset(
                _manifest(video_path.name).iloc[[0]],
                action_id_to_index={1: 0, 2: 1},
                project_root=root,
                num_classes=2,
                num_frames=2,
                temporal_window_frames=3,
                image_size=4,
                context_scale=1.0,
            )
            video, target, metadata = dataset[0]
            self.assertEqual(tuple(video.shape), (3, 2, 4, 4))
            torch.testing.assert_close(target, torch.tensor([1.0, 0.0]))
            self.assertEqual(metadata["sample_id"], "train-sample")
            self.assertEqual(metadata["centre_frame"], 1)


class EvaluationReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = np.array([[1, 0], [0, 1], [1, 0], [0, 0]], dtype=np.int64)
        self.probabilities = np.array(
            [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.1, 0.1]], dtype=np.float64
        )

    def test_metrics_and_no_skill_are_consistent(self) -> None:
        metrics = multilabel_metrics(self.targets, self.probabilities, threshold=0.5)
        self.assertAlmostEqual(metrics["macro_ap"], 1.0)
        self.assertAlmostEqual(metrics["micro_f1"], 1.0)
        self.assertAlmostEqual(no_skill_macro_ap(self.targets), 0.375)
        table = per_class_average_precision(
            self.targets,
            self.probabilities,
            class_names=["moving", "grooming"],
            action_ids=[1, 2],
        )
        self.assertEqual(table["support"].tolist(), [2, 1])
        self.assertEqual(table["action_id"].tolist(), [1, 2])

    def test_global_threshold_selection_uses_requested_candidates(self) -> None:
        diagnostics = threshold_diagnostics(
            self.targets, self.probabilities, thresholds=[0.3, 0.5, 0.7]
        )
        self.assertEqual(diagnostics["threshold"].tolist(), [0.3, 0.5, 0.7])
        self.assertTrue((diagnostics["micro_f1"] == 1.0).all())

        threshold, diagnostics = select_global_threshold(
            self.targets, self.probabilities, thresholds=[0.3, 0.5, 0.7]
        )
        self.assertEqual(threshold, 0.7)
        self.assertEqual(diagnostics["threshold"].tolist(), [0.3, 0.5, 0.7])

    def test_per_class_thresholds_optimize_supported_classes_and_fallback(self) -> None:
        targets = np.array(
            [[1, 1], [1, 0], [0, 0], [0, 0]], dtype=np.int64
        )
        probabilities = np.array(
            [[0.45, 0.8], [0.4, 0.5], [0.3, 0.4], [0.2, 0.1]], dtype=np.float64
        )
        selected, table = select_per_class_thresholds(
            targets,
            probabilities,
            thresholds=[0.3, 0.4, 0.5, 0.8],
            class_names=["moving", "grooming"],
            action_ids=[1, 2],
            min_support=2,
            fallback_threshold=0.6,
        )

        np.testing.assert_allclose(selected, [0.4, 0.6])
        self.assertEqual(
            table["selection_status"].tolist(),
            ["optimized on validation", "global fallback: support < 2"],
        )
        self.assertEqual(table["action_id"].tolist(), [1, 2])

        metrics = calibrated_multilabel_metrics(targets, probabilities, selected)
        self.assertAlmostEqual(metrics["micro_precision"], 1.0)
        self.assertAlmostEqual(metrics["micro_recall"], 1.0)
        self.assertAlmostEqual(metrics["micro_f1"], 1.0)

    def test_calibrated_metrics_reject_wrong_threshold_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "one value per class"):
            calibrated_multilabel_metrics(
                self.targets, self.probabilities, thresholds=[0.5, 0.5, 0.5]
            )

    def test_inference_decoder_applies_one_threshold_per_action(self) -> None:
        config = ActionThresholdConfig(
            head="mlp",
            method="per_class_validation",
            action_ids=(1, 2),
            action_names=("moving", "climbing"),
            thresholds=(0.8, 0.35),
        )
        labels = decode_action_probabilities(
            np.array([[0.79, 0.36], [0.81, 0.20]], dtype=np.float64), config
        )
        self.assertEqual(labels, [("climbing",), ("moving",)])

        with self.assertRaisesRegex(ValueError, "class count"):
            decode_action_probabilities(np.array([[0.9, 0.8, 0.7]]), config)


class FeatureReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PriViFeatureConfig(
            num_frames=16,
            temporal_window_frames=64,
            image_size=224,
            context_scale=1.4,
            feature_layer=23,
            pooling="mean",
            checkpoint_id="test-checkpoint",
        )

    def test_pooling_methods_preserve_expected_information_shapes(self) -> None:
        tokens = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        torch.testing.assert_close(pool_privi_tokens(tokens, "mean"), torch.tensor([[2.0, 3.0]]))
        torch.testing.assert_close(pool_privi_tokens(tokens, "max"), torch.tensor([[3.0, 4.0]]))
        self.assertEqual(tuple(pool_privi_tokens(tokens, "mean_max").shape), (1, 4))
        self.assertIs(pool_privi_tokens(tokens, "none"), tokens)

    def test_checkpoint_identifier_and_injected_frozen_privi_loading(self) -> None:
        class DummyPriVi(torch.nn.Module):
            def __init__(self, cfg, device):
                super().__init__()
                self.cfg = cfg
                self.requested_device = device
                self.weight = torch.nn.Parameter(torch.tensor([1.0]))

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "original.pth"
            patched = root / "patched.pth"
            torch.save({"weights": torch.tensor([1.0])}, source)

            identifier = checkpoint_file_id(source)
            self.assertEqual(identifier, f"{source.name}:{source.stat().st_size}")

            model = load_frozen_privi(
                privi_root=root,
                checkpoint_path=source,
                patched_checkpoint_path=patched,
                device="cpu",
                feature_layers=(7, 23),
                model_config={"custom_flag": True},
                model_class=DummyPriVi,
            )
            self.assertEqual(model.cfg["out_layers"], [7, 23])
            self.assertEqual(model.cfg["training_mode"], "frozen")
            self.assertTrue(model.cfg["custom_flag"])
            self.assertEqual(model.requested_device, "cpu")
            self.assertFalse(model.training)
            self.assertFalse(model.weight.requires_grad)
            self.assertTrue(patched.is_file())

    def test_cache_rejects_changed_feature_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "features.pt"
            save_feature_cache(
                path,
                features=torch.ones(3, 4),
                targets=torch.zeros(3, 2),
                sample_ids=["a", "b", "c"],
                class_names=["moving", "grooming"],
                config=self.config,
            )
            loaded = load_compatible_feature_cache(
                path,
                expected_sample_ids=["a", "b", "c"],
                expected_class_names=["moving", "grooming"],
                expected_config=self.config,
                verbose=False,
            )
            self.assertIsNotNone(loaded)
            mismatches = feature_cache_mismatches(
                loaded,
                expected_sample_ids=["c", "b", "a"],
                expected_class_names=["moving", "grooming"],
                expected_config=self.config,
            )
            self.assertIn("ordered sample IDs differ", mismatches)

            changed = PriViFeatureConfig(
                num_frames=16,
                temporal_window_frames=32,
                image_size=224,
                context_scale=1.4,
                feature_layer=23,
                pooling="mean",
                checkpoint_id="test-checkpoint",
            )
            self.assertIsNone(
                load_compatible_feature_cache(
                    path,
                    expected_sample_ids=["a", "b", "c"],
                    expected_class_names=["moving", "grooming"],
                    expected_config=changed,
                    verbose=False,
                )
            )

    def test_feature_extraction_uses_configured_layer_and_pooling(self) -> None:
        class DummyBackbone(torch.nn.Module):
            def forward(self, videos):
                batch = len(videos)
                tokens = torch.arange(batch * 6, dtype=torch.float32).reshape(batch, 2, 3)
                return {23: tokens.to(videos.device)}

        videos = torch.zeros(2, 3, 2, 4, 4)
        targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        metadata = [{"sample_id": "a"}, {"sample_id": "b"}]
        bundle = extract_privi_features(
            DummyBackbone(),
            [(videos, targets, metadata)],
            config=self.config,
            device="cpu",
            class_names=["moving", "grooming"],
            show_progress=False,
        )
        self.assertEqual(tuple(bundle["features"].shape), (2, 3))
        self.assertEqual(bundle["sample_ids"], ["a", "b"])
        self.assertEqual(bundle["feature_config"], self.config.to_dict())


if __name__ == "__main__":
    unittest.main()
