"""Fine-tune a 16-keypoint Keypoint R-CNN detector on ChimpACT.

The dataset reads annotated frames directly from the original MP4 files, so no
JPEG extraction step is required.  Run this in the Python 3.12 end-to-end
environment described in docs/END_TO_END_VIDEO.md.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

try:
    from .fusion_baseline import KEYFRAME_STRIDE, split_of
except ImportError:  # Allows direct execution from notebooks/exploration.
    from fusion_baseline import KEYFRAME_STRIDE, split_of


KEYPOINT_NAMES = (
    "hip", "r_knee", "r_ankle", "l_knee", "l_ankle", "neck",
    "upper_lip", "lower_lip", "r_eye", "l_eye", "r_shoulder",
    "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
)
FLIP_JOINT = (0, 3, 4, 1, 2, 5, 6, 7, 9, 8, 13, 14, 15, 10, 11, 12)
AUGMENTATION_PROFILES = ("none", "flip", "robust")


def _horizontal_flip(rgb: Any, boxes: Any, keypoints: Any) -> tuple[Any, Any, Any]:
    """Flip an image and its ChimpACT box/keypoint targets."""

    import torch

    width = rgb.shape[1]
    rgb = rgb[:, ::-1].copy()
    old_boxes = boxes.clone()
    boxes[:, 0] = width - old_boxes[:, 2]
    boxes[:, 2] = width - old_boxes[:, 0]
    flipped = keypoints[:, list(FLIP_JOINT), :].clone()
    visible = flipped[:, :, 2] > 0
    flipped[:, :, 0] = torch.where(visible, width - flipped[:, :, 0], flipped[:, :, 0])
    return rgb, boxes, flipped


def _scale_translate(rgb: Any, boxes: Any, keypoints: Any) -> tuple[Any, Any, Any]:
    """Apply mild scale/translation jitter while keeping targets aligned."""

    import cv2
    import numpy as np
    import torch

    height, width = rgb.shape[:2]
    scale = random.uniform(0.90, 1.10)
    translate_x = random.uniform(-0.04, 0.04) * width
    translate_y = random.uniform(-0.04, 0.04) * height
    matrix = np.asarray(
        [
            [scale, 0.0, (1.0 - scale) * width / 2.0 + translate_x],
            [0.0, scale, (1.0 - scale) * height / 2.0 + translate_y],
        ],
        dtype=np.float32,
    )
    rgb = cv2.warpAffine(
        rgb, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    boxes = boxes.clone()
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + float(matrix[0, 2])
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + float(matrix[1, 2])
    boxes[:, 0] = boxes[:, 0].clamp(0.0, float(width - 1))
    boxes[:, 1] = boxes[:, 1].clamp(0.0, float(height - 1))
    boxes[:, 2] = boxes[:, 2].clamp(0.0, float(width))
    boxes[:, 3] = boxes[:, 3].clamp(0.0, float(height))
    boxes[:, 2] = torch.maximum(boxes[:, 2], boxes[:, 0] + 1.0).clamp(max=float(width))
    boxes[:, 3] = torch.maximum(boxes[:, 3], boxes[:, 1] + 1.0).clamp(max=float(height))

    keypoints = keypoints.clone()
    visible = keypoints[:, :, 2] > 0
    keypoints[:, :, 0] = torch.where(
        visible, keypoints[:, :, 0] * scale + float(matrix[0, 2]), keypoints[:, :, 0]
    )
    keypoints[:, :, 1] = torch.where(
        visible, keypoints[:, :, 1] * scale + float(matrix[1, 2]), keypoints[:, :, 1]
    )
    inside = (
        visible
        & (keypoints[:, :, 0] >= 0.0)
        & (keypoints[:, :, 0] < width)
        & (keypoints[:, :, 1] >= 0.0)
        & (keypoints[:, :, 1] < height)
    )
    keypoints[:, :, 0] = torch.where(inside, keypoints[:, :, 0], 0.0)
    keypoints[:, :, 1] = torch.where(inside, keypoints[:, :, 1], 0.0)
    keypoints[:, :, 2] = torch.where(inside, keypoints[:, :, 2], 0.0)
    return rgb, boxes, keypoints


def _photometric_jitter(rgb: Any) -> Any:
    """Apply mild enclosure-realistic colour, blur, and sensor variation."""

    import cv2
    import numpy as np

    image = rgb.astype(np.float32) / 255.0
    contrast = random.uniform(0.82, 1.18)
    brightness = random.uniform(-0.10, 0.10)
    image = np.clip(image * contrast + brightness, 0.0, 1.0)
    rgb = np.rint(image * 255.0).astype(np.uint8)

    if random.random() < 0.60:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-5.0, 5.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.80, 1.20), 0.0, 255.0)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.15:
        rgb = cv2.GaussianBlur(rgb, (3, 3), sigmaX=random.uniform(0.2, 1.0))
    if random.random() < 0.20:
        noise = np.random.normal(0.0, random.uniform(2.0, 7.0), rgb.shape)
        rgb = np.clip(rgb.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return rgb


def apply_pose_augmentation(
    rgb: Any,
    boxes: Any,
    keypoints: Any,
    profile: str,
) -> tuple[Any, Any, Any]:
    """Apply a named augmentation profile to an image and aligned targets."""

    if profile not in AUGMENTATION_PROFILES:
        raise ValueError(f"unknown augmentation profile: {profile}")
    if profile == "none":
        return rgb, boxes, keypoints
    if profile == "robust" and random.random() < 0.80:
        rgb, boxes, keypoints = _scale_translate(rgb, boxes, keypoints)
    if random.random() < 0.50:
        rgb, boxes, keypoints = _horizontal_flip(rgb, boxes, keypoints)
    if profile == "robust":
        rgb = _photometric_jitter(rgb)
    return rgb, boxes, keypoints


def build_pose_model(pretrained: bool = True) -> Any:
    """Create Keypoint R-CNN with chimp-specific box and keypoint heads."""

    try:
        from torchvision.models.detection import keypointrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.keypoint_rcnn import KeypointRCNNPredictor
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pose training requires torch and torchvision") from exc

    if pretrained:
        model = keypointrcnn_resnet50_fpn(weights="DEFAULT")
        box_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(box_features, 2)
        keypoint_features = model.roi_heads.keypoint_predictor.kps_score_lowres.in_channels
        model.roi_heads.keypoint_predictor = KeypointRCNNPredictor(
            keypoint_features, len(KEYPOINT_NAMES)
        )
        return model
    return keypointrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=2,
        num_keypoints=len(KEYPOINT_NAMES),
    )


class ChimpACTPoseDataset:
    """Torch dataset backed by ChimpACT JSON labels and MP4 frames."""

    def __init__(
        self,
        labels_dir: str | Path,
        videos_dir: str | Path,
        split: str,
        augment: bool = False,
        augmentation_profile: str | None = None,
        max_samples: int | None = None,
    ):
        try:
            import cv2  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pose dataset requires opencv-python and torch") from exc

        self.labels_dir = Path(labels_dir)
        self.videos_dir = Path(videos_dir)
        self.split = split
        self.augmentation_profile = augmentation_profile or ("flip" if augment else "none")
        if self.augmentation_profile not in AUGMENTATION_PROFILES:
            raise ValueError(f"unknown augmentation profile: {self.augmentation_profile}")
        self.samples: list[dict[str, Any]] = []
        self._captures: dict[str, Any] = {}
        self.missing_videos: list[str] = []

        for label_path in sorted(self.labels_dir.glob("*.json")):
            if split_of(label_path.stem) != split:
                continue
            video_path = self.videos_dir / f"{label_path.stem}.mp4"
            if not video_path.exists():
                self.missing_videos.append(video_path.name)
                continue
            with label_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            annotations_by_image: dict[int, list[dict[str, Any]]] = {}
            for annotation in payload.get("annotations", []):
                annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)
            for image in payload.get("images", []):
                annotations = annotations_by_image.get(int(image["id"]), [])
                if not annotations:
                    continue
                self.samples.append(
                    {
                        "video_path": str(video_path),
                        "frame": int(Path(image["file_name"]).stem) * KEYFRAME_STRIDE,
                        "image_id": int(image["id"]),
                        "annotations": annotations,
                    }
                )
        if max_samples is not None and len(self.samples) > max_samples:
            rng = random.Random(7)
            self.samples = rng.sample(self.samples, max_samples)

    def __len__(self) -> int:
        return len(self.samples)

    def _capture(self, path: str) -> Any:
        import cv2

        capture = self._captures.get(path)
        if capture is None:
            capture = cv2.VideoCapture(path)
            if not capture.isOpened():
                raise RuntimeError(f"could not open video: {path}")
            self._captures[path] = capture
        return capture

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        import cv2
        import torch

        sample = self.samples[index]
        capture = self._capture(sample["video_path"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, sample["frame"])
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"could not read frame {sample['frame']} from {sample['video_path']}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]

        boxes, keypoints = [], []
        for annotation in sample["annotations"]:
            x, y, box_width, box_height = (float(value) for value in annotation["bbox"])
            boxes.append([x, y, x + box_width, y + box_height])
            flat = list(annotation.get("keypoints", []))
            joints = []
            for joint in range(len(KEYPOINT_NAMES)):
                offset = joint * 3
                if offset + 2 < len(flat):
                    joints.append([float(flat[offset]), float(flat[offset + 1]), float(flat[offset + 2])])
                else:
                    joints.append([0.0, 0.0, 0.0])
            keypoints.append(joints)

        boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        keypoints_tensor = torch.as_tensor(keypoints, dtype=torch.float32)
        rgb, boxes_tensor, keypoints_tensor = apply_pose_augmentation(
            rgb, boxes_tensor, keypoints_tensor, self.augmentation_profile
        )

        augmented_areas = (
            (boxes_tensor[:, 2] - boxes_tensor[:, 0])
            * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
        )

        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        target = {
            "boxes": boxes_tensor,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "keypoints": keypoints_tensor,
            "image_id": torch.tensor([sample["image_id"]], dtype=torch.int64),
            "area": augmented_areas.to(dtype=torch.float32),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return image_tensor, target

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()


def _collate(batch: Sequence[Any]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    return tuple(zip(*batch))


def train_pose(
    labels_dir: str | Path,
    videos_dir: str | Path,
    output: str | Path,
    epochs: int = 10,
    batch_size: int = 2,
    learning_rate: float = 0.0025,
    workers: int = 0,
    device_name: str = "auto",
    freeze_backbone: bool = False,
    max_samples: int | None = None,
    resume: str | Path | None = None,
    augmentation_profile: str = "flip",
) -> dict[str, Any]:
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pose training requires torch") from exc

    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available() else
        "cpu" if device_name == "auto" else device_name
    )
    dataset = ChimpACTPoseDataset(
        labels_dir, videos_dir, "train", augmentation_profile=augmentation_profile,
        max_samples=max_samples,
    )
    if not dataset.samples:
        raise ValueError("no training samples found; check --labels-dir and --videos-dir")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=_collate,
        pin_memory=device.type == "cuda",
    )
    resume_checkpoint = None
    if resume is not None:
        resume_checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if int(resume_checkpoint.get("num_keypoints", 0)) != len(KEYPOINT_NAMES):
            raise ValueError("resume checkpoint does not contain the expected 16 ChimpACT keypoints")
        model = build_pose_model(pretrained=False)
        model.load_state_dict(resume_checkpoint["model_state"])
    else:
        model = build_pose_model(pretrained=True)
    model = model.to(device)
    if freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 1), gamma=0.2)

    history = list(resume_checkpoint.get("history", [])) if resume_checkpoint else []
    start_epoch = int(resume_checkpoint.get("epoch", 0)) + 1 if resume_checkpoint else 1
    final_epoch = start_epoch + epochs - 1
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for epoch in range(start_epoch, final_epoch + 1):
            model.train()
            total_loss, batches = 0.0, 0
            for images, targets in loader:
                images = [image.to(device) for image in images]
                targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
                losses = model(images, targets)
                loss = sum(losses.values())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0)
                optimizer.step()
                total_loss += float(loss.detach().cpu())
                batches += 1
            scheduler.step()
            mean_loss = total_loss / max(batches, 1)
            history.append({"epoch": epoch, "train_loss": mean_loss})
            print(f"epoch {epoch:02d}/{final_epoch}: loss={mean_loss:.4f}", flush=True)
            torch.save(
                {
                    "format_version": 1,
                    "model_state": model.state_dict(),
                    "num_keypoints": len(KEYPOINT_NAMES),
                    "keypoint_names": KEYPOINT_NAMES,
                    "epoch": epoch,
                    "train_loss": mean_loss,
                    "history": history,
                    "augmentation_profile": augmentation_profile,
                },
                output,
            )
    finally:
        dataset.close()

    result = {
        "checkpoint": str(output),
        "device": str(device),
        "training_frames": len(dataset),
        "missing_training_videos": dataset.missing_videos,
        "epochs_this_run": epochs,
        "start_epoch": start_epoch,
        "final_epoch": final_epoch,
        "resumed_from": str(resume) if resume is not None else None,
        "augmentation_profile": augmentation_profile,
        "history": history,
    }
    output.with_suffix(".training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--videos-dir", required=True)
    parser.add_argument("--output", default="data/chimpact_pose_keypointrcnn.pth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0025)
    parser.add_argument("--workers", type=int, default=0, help="0 is safest for MP4 random access on Windows")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--max-samples", type=int, help="limit randomly selected frames for a smoke test")
    parser.add_argument("--resume", help="continue from a checkpoint; optimizer restarts with the requested LR")
    parser.add_argument(
        "--augmentation-profile", choices=AUGMENTATION_PROFILES, default="flip",
        help="none disables augmentation, flip reproduces the baseline, robust adds mild geometric and colour jitter",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = train_pose(
        args.labels_dir,
        args.videos_dir,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        workers=args.workers,
        device_name=args.device,
        freeze_backbone=args.freeze_backbone,
        max_samples=args.max_samples,
        resume=args.resume,
        augmentation_profile=args.augmentation_profile,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
