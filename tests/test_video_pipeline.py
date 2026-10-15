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
    extract_chimpact_actions,
    parse_chimpact_action_list,
    validate_video_manifest,
)
from notebooks.video_pipeline.video import (
    VideoDecodeError,
    VideoPreprocessingError,
    prepare_video_for_privi,
    preprocess_frames_for_privi,
    read_video_uniform,
    sample_frame_indices,
)


class VideoPipelineTests(unittest.TestCase):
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

    def test_parse_and_extract_behaviors_ignoring_background_and_category(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            action_map = parse_chimpact_action_list(self._write_action_list(root))
            label_path = root / "clip.json"
            label_path.write_text(
                json.dumps(
                    {
                        "annotations": [
                            {"category_id": 999, "behaviors": [0, 1, 8]},
                            {"category_id": 123, "behaviors": [2, 1]},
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
                json.dumps({"annotations": [{"behaviors": [1]}]}), encoding="utf-8"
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
