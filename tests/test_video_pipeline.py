from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
import torch
import os, sys

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(root_dir)

from notebooks.video_pipeline.chimpact import (
    ChimpACTAnnotationError,
    ManifestValidationError,
    build_chimpact_manifest,
    build_per_chimp_manifest,
    chimpact_behavior_index_to_action_id,
    extract_chimpact_actions,
    parse_chimpact_action_list,
    recording_group_from_video_id,
    validate_video_manifest,
)
from notebooks.video_pipeline.checkpoint import prepare_privi_checkpoint
from notebooks.video_pipeline.video import (
    VideoDecodeError,
    VideoPreprocessingError,
    crop_rgb_frames,
    expand_and_clip_bbox_xyxy,
    prepare_video_for_privi,
    preprocess_frames_for_privi,
    read_video_centered,
    read_video_uniform,
    sample_centered_frame_indices,
    sample_frame_indices,
)


class VideoPipelineTests(unittest.TestCase):
    def test_checkpoint_copy_adds_epoch_without_changing_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "original.pth"
            destination = root / "patched.pth"
            torch.save({"weights": torch.tensor([1.0])}, source)

            result = prepare_privi_checkpoint(source, destination, epoch_value="baseline")
            original = torch.load(source, map_location="cpu", weights_only=False)
            patched = torch.load(result, map_location="cpu", weights_only=False)

            self.assertEqual(result, destination)
            self.assertNotIn("epoch", original)
            self.assertEqual(patched["epoch"], "baseline")
            torch.testing.assert_close(patched["weights"], original["weights"])
            with self.assertRaises(ValueError):
                prepare_privi_checkpoint(source, source)

    def test_existing_patched_checkpoint_does_not_require_original(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            missing_source = root / "missing_original.pth"
            patched = root / "privi_original_with_epoch.pth"
            torch.save({"epoch": "unknown", "weights": torch.tensor([1.0])}, patched)

            result = prepare_privi_checkpoint(missing_source, patched)

            self.assertEqual(result, patched)

    def test_centered_indices_are_symmetric_and_clamped(self) -> None:
        self.assertEqual(sample_centered_frame_indices(100, 50, 5, 21), [40, 45, 50, 55, 60])
        self.assertEqual(sample_centered_frame_indices(10, 0, 5, 9), [0, 0, 0, 2, 4])
        self.assertEqual(sample_centered_frame_indices(10, 9, 5, 9), [5, 7, 9, 9, 9])
        with self.assertRaises(VideoPreprocessingError):
            sample_centered_frame_indices(10, 10, 5, 9)

    def test_bbox_expansion_clipping_and_fixed_crop(self) -> None:
        self.assertEqual(expand_and_clip_bbox_xyxy((2, 1, 6, 5), 8, 6, 1.5), (1, 0, 7, 6))
        frames = np.arange(2 * 6 * 8 * 3, dtype=np.uint8).reshape(2, 6, 8, 3)
        cropped = crop_rgb_frames(frames, (2, 1, 6, 5), context_scale=1.5)
        self.assertEqual(cropped.shape, (2, 6, 6, 3))
        np.testing.assert_array_equal(cropped, frames[:, 0:6, 1:7, :])
        with self.assertRaises(VideoPreprocessingError):
            expand_and_clip_bbox_xyxy((2, 2, 2, 4), 8, 6)

    def test_uniform_indices_repeat_real_short_video_positions(self) -> None:
        self.assertEqual(sample_frame_indices(3, 6), [0, 0, 0, 1, 1, 2])
        self.assertEqual(sample_frame_indices(5, 3), [0, 2, 4])
        with self.assertRaises(VideoPreprocessingError):
            sample_frame_indices(0, 16)

    def test_frame_preprocessing_matches_notebook_valid_video_math(self) -> None:
        frames = np.array(
            [
                [[[0, 64, 255], [10, 80, 240]], [[20, 90, 230], [30, 100, 220]]],
                [[[40, 110, 210], [50, 120, 200]], [[60, 130, 190], [70, 140, 180]]],
            ],
            dtype=np.uint8,
        )
        actual = preprocess_frames_for_privi(frames, image_size=2)

        resized = np.stack(
            [cv2.resize(frame, (2, 2), interpolation=cv2.INTER_AREA) for frame in frames]
        ).astype(np.float32)
        expected = torch.from_numpy(resized).permute(3, 0, 1, 2) / 255.0
        mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1, 1)
        expected = (expected - mean) / std

        self.assertEqual(actual.shape, (3, 2, 2, 2))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device.type, "cpu")
        torch.testing.assert_close(actual, expected)

    def test_invalid_frames_and_missing_video_fail_clearly(self) -> None:
        with self.assertRaises(VideoPreprocessingError):
            preprocess_frames_for_privi(np.zeros((2, 3, 3), dtype=np.uint8))
        with self.assertRaises(VideoPreprocessingError):
            preprocess_frames_for_privi(np.zeros((2, 3, 3, 3), dtype=np.float32))
        with self.assertRaises(FileNotFoundError):
            read_video_uniform("does-not-exist.mp4")

    def test_tiny_synthetic_video_has_rgb_uint8_and_privi_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "tiny.avi"
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (8, 6)
            )
            if not writer.isOpened():
                self.skipTest("OpenCV video writer codec unavailable in this environment")
            for bgr in ((0, 0, 255), (0, 255, 0), (255, 0, 0)):
                writer.write(np.full((6, 8, 3), bgr, dtype=np.uint8))
            writer.release()

            frames = read_video_uniform(video_path, num_frames=5)
            tensor = prepare_video_for_privi(video_path, num_frames=5, image_size=4)

            self.assertEqual(frames.shape, (5, 6, 8, 3))
            self.assertEqual(frames.dtype, np.uint8)
            self.assertGreaterEqual(int(frames[0, 0, 0, 0]), 250)
            self.assertLessEqual(int(frames[0, 0, 0, 1]), 5)
            self.assertLessEqual(int(frames[0, 0, 0, 2]), 5)
            self.assertEqual(tensor.shape, (3, 5, 4, 4))
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, "cpu")

            centred = read_video_centered(
                video_path, centre_frame=0, num_frames=5, temporal_window_frames=5
            )
            self.assertEqual(centred.shape, (5, 6, 8, 3))
            self.assertGreaterEqual(int(centred[0, 0, 0, 0]), 250)
            self.assertGreaterEqual(int(centred[2, 0, 0, 0]), 250)

    def test_empty_file_is_not_treated_as_a_black_video(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            bad_video = Path(temp_dir) / "empty.mp4"
            bad_video.touch()
            with self.assertRaises(VideoDecodeError):
                read_video_uniform(bad_video)


class ChimpACTAdapterTests(unittest.TestCase):
    def _write_action_list(self, directory: Path) -> Path:
        path = directory / "action_list.txt"
        path.write_text(
            'item { id: 1 name: "moving" label_type: Locomotion }\n'
            'item { id: 2 name: "grooming" label_type: Social Interaction }\n',
            encoding="utf-8",
        )
        return path

    def test_raw_behavior_indices_are_converted_to_action_list_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            action_map = parse_chimpact_action_list(self._write_action_list(root))
            self.assertEqual(chimpact_behavior_index_to_action_id(0, action_map), 1)
            self.assertEqual(chimpact_behavior_index_to_action_id(1, action_map), 2)
            label_path = root / "clip.json"
            label_path.write_text(
                json.dumps(
                    {
                        "annotations": [
                            {"category_id": 999, "behaviors": [0, 1, 8]},
                            {"category_id": 123, "behaviors": [1]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            actions, unknown_ids = extract_chimpact_actions(label_path, action_map)
            self.assertEqual(actions, ["grooming", "moving"])
            self.assertEqual(dict(unknown_ids), {8: 1})

    def test_manifest_uses_exact_stems_and_recording_groups(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            videos = root / "videos"
            labels = root / "labels"
            videos.mkdir()
            labels.mkdir()
            action_list = self._write_action_list(root)
            matched_stem = "Azibo_ObsChimp_2018_06_26_a_clip_6000_7000"
            (videos / f"{matched_stem}.mp4").touch()
            (videos / "unmatched_video.mp4").touch()
            (labels / f"{matched_stem}.json").write_text(
                json.dumps({"annotations": [{"behaviors": [0]}]}), encoding="utf-8"
            )
            (labels / "unmatched_label.json").write_text(
                json.dumps({"annotations": []}), encoding="utf-8"
            )

            result = build_chimpact_manifest(videos, labels, action_list)
            self.assertEqual(result.manifest["video_id"].tolist(), [matched_stem])
            self.assertEqual(
                result.manifest.loc[0, "recording_group"], "Azibo_ObsChimp_2018_06_26_a"
            )
            self.assertEqual(result.manifest.loc[0, "actions"], ["moving"])
            self.assertEqual([path.name for path in result.unmatched_video_files], ["unmatched_video.mp4"])
            self.assertEqual([path.name for path in result.unmatched_label_files], ["unmatched_label.json"])
            self.assertEqual(dict(result.unknown_behavior_ids), {})

    def test_recording_group_parser_handles_clips_and_plain_ids(self) -> None:
        self.assertEqual(
            recording_group_from_video_id("Azibo_ObsChimp_2018_06_26_a_clip_6000_7000"),
            "Azibo_ObsChimp_2018_06_26_a",
        )
        self.assertEqual(recording_group_from_video_id("already-a-group"), "already-a-group")

    def test_per_chimp_manifest_uses_provided_split_and_merges_actions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            videos, labels, splits = root / "videos", root / "labels", root / "splits"
            videos.mkdir()
            labels.mkdir()
            splits.mkdir()
            action_list = self._write_action_list(root)
            video_id = "group_clip_0_1000"
            (videos / f"{video_id}.mp4").touch()
            (labels / f"{video_id}.json").write_text(
                json.dumps(
                    {
                        "images": [
                            {
                                "id": 5,
                                "width": 100,
                                "height": 80,
                                "file_name": f"{video_id}/images/000003.jpg",
                            }
                        ],
                        "annotations": [
                            {
                                "image_id": 5,
                                "bbox_id": 7,
                                "bbox_id_ori": "track-a",
                                "bbox": [10, 20, 30, 40],
                                "behaviors": [0],
                            },
                            {
                                "image_id": 5,
                                "bbox_id": 7,
                                "bbox_id_ori": "track-a",
                                "bbox": [10, 20, 30, 40],
                                "behaviors": [1],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            split_paths = {}
            for split in ("train", "val", "test"):
                path = splits / f"{split}.csv"
                path.write_text(
                    f"{video_id}.mp4,30,0,0,1,1,1,7\n" if split == "train" else "",
                    encoding="utf-8",
                )
                split_paths[split] = path

            result = build_per_chimp_manifest(
                videos,
                labels,
                action_list,
                split_csv_paths=split_paths,
                path_root=root,
            )
            self.assertEqual(result.split_source, "provided recording-group-safe video mapping")
            self.assertIsNone(result.split_warning)
            self.assertEqual(len(result.manifest), 1)
            row = result.manifest.iloc[0]
            self.assertEqual(row["centre_frame"], 30)
            self.assertEqual(row["chimp_id"], "track-a")
            self.assertEqual(row["bbox_xyxy"], [10.0, 20.0, 40.0, 60.0])
            self.assertEqual(row["action_ids"], [1, 2])
            self.assertEqual(row["actions"], ["moving", "grooming"])
            self.assertEqual(row["split"], "train")

    def test_split_files_reject_recording_group_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            videos, labels, splits = root / "videos", root / "labels", root / "splits"
            videos.mkdir()
            labels.mkdir()
            splits.mkdir()
            action_list = self._write_action_list(root)
            video_ids = ["session_clip_0_1000", "session_clip_1000_2000"]
            for index, video_id in enumerate(video_ids):
                (videos / f"{video_id}.mp4").touch()
                (labels / f"{video_id}.json").write_text(
                    json.dumps(
                        {
                            "images": [
                                {
                                    "id": index,
                                    "width": 100,
                                    "height": 80,
                                    "file_name": f"{video_id}/images/000001.jpg",
                                }
                            ],
                            "annotations": [
                                {
                                    "image_id": index,
                                    "bbox_id": index,
                                    "bbox_id_ori": f"track-{index}",
                                    "bbox": [10, 20, 30, 40],
                                    "behaviors": [0],
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
            split_paths = {
                "train": splits / "train.csv",
                "val": splits / "val.csv",
                "test": splits / "test.csv",
            }
            split_paths["train"].write_text(f"{video_ids[0]}\n", encoding="utf-8")
            split_paths["val"].write_text(f"{video_ids[1]}\n", encoding="utf-8")
            split_paths["test"].write_text("", encoding="utf-8")

            with self.assertRaisesRegex(ManifestValidationError, "Recording groups"):
                build_per_chimp_manifest(
                    videos,
                    labels,
                    action_list,
                    split_csv_paths=split_paths,
                    path_root=root,
                )

            allowed = build_per_chimp_manifest(
                videos,
                labels,
                action_list,
                split_csv_paths=split_paths,
                path_root=root,
                allow_recording_group_overlap=True,
            )
            self.assertEqual(set(allowed.manifest["split"]), {"train", "val"})
            self.assertIn("clip-level", allowed.split_source)
            self.assertIsNotNone(allowed.split_warning)

    def test_manifest_validation_rejects_missing_paths_and_required_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.touch()
            manifest = pd.DataFrame(
                [
                    {
                        "video_id": "unlabeled",
                        "video_path": str(video_path),
                        "recording_group": "recording",
                        "actions": None,
                    }
                ]
            )
            self.assertEqual(len(validate_video_manifest(manifest)), 1)
            with self.assertRaises(ManifestValidationError):
                validate_video_manifest(manifest, require_labels=True)
            manifest.loc[0, "video_path"] = str(Path(temp_dir) / "missing.mp4")
            with self.assertRaises(ManifestValidationError):
                validate_video_manifest(manifest)

    def test_malformed_annotations_raise(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            action_map = parse_chimpact_action_list(self._write_action_list(root))
            bad = root / "bad.json"
            bad.write_text(json.dumps({"annotations": {}}), encoding="utf-8")
            with self.assertRaises(ChimpACTAnnotationError):
                extract_chimpact_actions(bad, action_map)


if __name__ == "__main__":
    unittest.main()
