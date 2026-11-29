"""Inference adapters for the three trained one-class detector checkpoints."""

COMPARISON_DETECTORS = ("fasterrcnn_mobile", "yolo26n", "rfdetr_small")


def load_fast_fasterrcnn(checkpoint, device):
    """Restore the fast ResNet-50 FPN checkpoint at its original input sizes."""
    import torch
    from notebooks.video_pipeline import build_fasterrcnn_detector

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("fast_mode") is not True or "model_state" not in saved:
        raise ValueError("Expected the fast Faster R-CNN training checkpoint")
    model = build_fasterrcnn_detector(
        pretrained=False, trainable_backbone_layers=1, min_size=480, max_size=800,
    )
    model.load_state_dict(saved["model_state"], strict=True)
    return model.to(device).eval()


def load_comparison_detector(kind, checkpoint, device, score_threshold):
    """Return a detector compatible with the existing frame-to-tracks pipeline."""
    import torch

    if kind == "rfdetr_small":
        predict_rgb = _load_rfdetr(checkpoint, device, score_threshold)
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = saved["config"]
        if saved["key"] != kind or config["resolution"] != 512:
            raise ValueError(f"Expected a 512-pixel {kind} benchmark checkpoint")
        model = _load_benchmark_model(kind, saved, device)
        predict_rgb = _benchmark_predict(kind, model, config["resolution"], device)

    def predict(images):
        predictions = []
        for tensor in images:
            image = tensor.permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
            height, width = image.shape[:2]
            boxes, scores = predict_rgb(image)
            boxes = boxes.detach().float().cpu().reshape(-1, 4)
            scores = scores.detach().float().cpu().reshape(-1)
            finite = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores)
            boxes[:, 0::2].clamp_(0, width)
            boxes[:, 1::2].clamp_(0, height)
            valid = finite & (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
            valid &= (scores >= score_threshold) & (scores <= 1)
            predictions.append({"boxes": boxes[valid], "scores": scores[valid]})
        return predictions

    return predict


def _load_benchmark_model(kind, saved, device):
    config = saved["config"]
    if kind == "fasterrcnn_mobile":
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None, weights_backbone=None, num_classes=2,
            min_size=config["resolution"], max_size=config["resolution"],
            box_score_thresh=config["min_score"], box_detections_per_img=config["max_detections"],
        )
    elif kind == "yolo26n":
        from ultralytics.nn.tasks import DetectionModel

        model = DetectionModel("yolo26n.yaml", nc=1, verbose=False)
        if not model.end2end:
            raise ValueError("Expected a YOLO26n model with one-to-one inference")
        model.model[-1].max_det = config["max_detections"]
    else:
        raise ValueError(f"Unknown comparison detector: {kind}")

    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def _benchmark_predict(kind, model, size, device):
    import numpy as np
    from PIL import Image
    import torch

    def predict(rgb):
        height, width = rgb.shape[:2]
        resized = Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)
        image = torch.from_numpy(np.array(resized)).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255
        if kind == "fasterrcnn_mobile":
            output = model([image])[0]
            chimp = output["labels"] == 1
            boxes, scores = output["boxes"][chimp], output["scores"][chimp]
        else:
            output = model(image.unsqueeze(0))
            detections = output[0] if isinstance(output, tuple) else output
            if detections.ndim != 3 or detections.shape[-1] != 6:
                raise ValueError("Unexpected YOLO26n output shape")
            rows = detections[0, detections[0, :, 5] == 0]
            boxes, scores = rows[:, :4], rows[:, 4]

        scale = boxes.new_tensor((width, height, width, height)) / size
        return boxes * scale, scores

    return predict


def _load_rfdetr(checkpoint, device, score_threshold):
    from PIL import Image
    from rfdetr import RFDETRSmall
    import torch

    model = RFDETRSmall.from_checkpoint(str(checkpoint), device=str(device))
    if model.model_config.resolution != 512 or model.model_config.num_classes != 1:
        raise ValueError("Expected the one-class RF-DETR Small checkpoint at 512 pixels")

    def predict(rgb):
        detections = model.predict(Image.fromarray(rgb), threshold=score_threshold)
        chimp = detections.class_id == 0
        return torch.as_tensor(detections.xyxy[chimp]), torch.as_tensor(detections.confidence[chimp])

    return predict
