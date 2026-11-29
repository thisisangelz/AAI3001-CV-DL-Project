"""Fine-tune a 16-keypoint Keypoint R-CNN detector on ChimpACT.

The dataset reads annotated frames directly from the original MP4 files, so no
JPEG extraction step is required. This is a historical trainer; the former
raw-video guide was retired. See README.md and docs/REPRODUCIBILITY.md for the
current environment and verification boundaries.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

from privi.fusion_baseline import KEYFRAME_STRIDE, split_of


KEYPOINT_NAMES = (
    "hip", "r_knee", "r_ankle", "l_knee", "l_ankle", "neck",
    "upper_lip", "lower_lip", "r_eye", "l_eye", "r_shoulder",
    "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
)
FLIP_JOINT = (0, 3, 4, 1, 2, 5, 6, 7, 9, 8, 13, 14, 15, 10, 11, 12)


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
        self.augment = augment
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

        boxes, keypoints, areas = [], [], []
        for annotation in sample["annotations"]:
            x, y, box_width, box_height = (float(value) for value in annotation["bbox"])
            boxes.append([x, y, x + box_width, y + box_height])
            areas.append(box_width * box_height)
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
        if self.augment and random.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            old_boxes = boxes_tensor.clone()
            boxes_tensor[:, 0] = width - old_boxes[:, 2]
            boxes_tensor[:, 2] = width - old_boxes[:, 0]
            flipped = keypoints_tensor[:, list(FLIP_JOINT), :].clone()
            visible = flipped[:, :, 2] > 0
            flipped[:, :, 0] = torch.where(visible, width - flipped[:, :, 0], flipped[:, :, 0])
            keypoints_tensor = flipped

        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
        target = {
            "boxes": boxes_tensor,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "keypoints": keypoints_tensor,
            "image_id": torch.tensor([sample["image_id"]], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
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
        labels_dir, videos_dir, "train", augment=True, max_samples=max_samples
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
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
