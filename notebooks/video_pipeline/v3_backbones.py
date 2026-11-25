"""Frozen backbones compared in phase A on chimp_merge_v3 windows.

Every backbone takes the same input, a batch of v3 windows as uint8 frames
(B, 16, 224, 224, 3) already cropped and resized with INTER_AREA (``V3WindowClips(uint8=True)``),
and applies its own resizing and normalisation on the device. So one decode of the videos
feeds all of them.

Each backbone returns the same named summaries of its last feature map, so the classifier
heads can be compared like for like:

- ``mean``: average over all space-time positions (D,)
- ``max``: maximum over all space-time positions (D,)
- ``time_mean``: average over space for each time step (T, D); T depends on the backbone

The MViT also returns ``cls``, its class token, which is what its own classifier reads.

| name | family | pretrained on | input | D | T |
|---|---|---|---|---|---|
| mobilenet_v3_large | 2D CNN, each frame separately | ImageNet | 16 x 224 | 960 | 8 (pairs of frames) |
| r2plus1d_18 | 3D CNN | Kinetics-400 | 16 x 112 | 512 | 2 |
| mvit_v2_s | video transformer | Kinetics-400 | 16 x 224 | 768 | 8 |
| privi | video transformer (ViT-L) | primate video | 16 x 224 | 1024 | 8 |
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

BACKBONE_NAMES = ("mobilenet_v3_large", "r2plus1d_18", "mvit_v2_s", "privi")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class FrozenBackbone(nn.Module):
    """Base class: ``forward(uint8 clips) -> {summary name: float32 tensor}`` without gradients."""

    name: str
    config: dict

    def __init__(self, input_size: int, mean, std) -> None:
        super().__init__()
        self.input_size = input_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1, 1), persistent=False)

    def prepare(self, clips: torch.Tensor) -> torch.Tensor:
        """uint8 (B, T, H, W, 3) -> normalised float (B, 3, T, size, size)."""

        if clips.dtype != torch.uint8 or clips.ndim != 5 or clips.shape[-1] != 3:
            raise ValueError(f"expected uint8 clips (B, T, H, W, 3), got {tuple(clips.shape)} {clips.dtype}")
        x = clips.permute(0, 4, 1, 2, 3).float().div_(255.0)
        b, c, t, h, w = x.shape
        if (h, w) != (self.input_size, self.input_size):
            frames = x.transpose(1, 2).reshape(b * t, c, h, w)
            frames = F.interpolate(frames, size=(self.input_size, self.input_size), mode="bilinear",
                                   antialias=True, align_corners=False)
            x = frames.reshape(b, t, c, self.input_size, self.input_size).transpose(1, 2)
        return (x - self.mean) / self.std

    def autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.mean.is_cuda)

    @staticmethod
    def summarise(feature_map: torch.Tensor) -> dict[str, torch.Tensor]:
        """(B, D, T, H, W) -> mean, max and per-time-step mean, all float32."""

        f = feature_map.float()
        return {"mean": f.mean(dim=(2, 3, 4)), "max": f.amax(dim=(2, 3, 4)),
                "time_mean": f.mean(dim=(3, 4)).transpose(1, 2).contiguous()}


class MobileNetV3Frames(FrozenBackbone):
    name = "mobilenet_v3_large"

    def __init__(self) -> None:
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        super().__init__(224, weights.transforms().mean, weights.transforms().std)
        self.features = mobilenet_v3_large(weights=weights).features
        self.config = {"backbone": self.name, "weights": str(weights), "input": "16 x 224 x 224, each frame separately",
                       "feature": "features (last conv, 960 channels, 7 x 7)", "time_steps": 8}

    @torch.no_grad()
    def forward(self, clips):
        x = self.prepare(clips)
        b, c, t, h, w = x.shape
        with self.autocast():
            maps = self.features(x.transpose(1, 2).reshape(b * t, c, h, w))      # (B*T, 960, 7, 7)
        maps = maps.float().reshape(b, t, *maps.shape[1:]).transpose(1, 2)      # (B, 960, T, 7, 7)
        out = self.summarise(maps)
        out["time_mean"] = out["time_mean"].reshape(b, t // 2, 2, -1).mean(dim=2)   # 16 frames -> 8 steps, like PriVi
        return out


class R2Plus1D(FrozenBackbone):
    name = "r2plus1d_18"

    def __init__(self) -> None:
        from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18
        weights = R2Plus1D_18_Weights.KINETICS400_V1
        super().__init__(112, weights.transforms().mean, weights.transforms().std)
        model = r2plus1d_18(weights=weights)
        self.body = nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3, model.layer4)
        self.config = {"backbone": self.name, "weights": str(weights), "input": "16 x 112 x 112 (antialiased resize of the 224 crop)",
                       "feature": "layer4 (512 channels, 2 x 7 x 7); 'mean' is the input of the Kinetics classifier",
                       "time_steps": 2}

    @torch.no_grad()
    def forward(self, clips):
        with self.autocast():
            maps = self.body(self.prepare(clips))                                  # (B, 512, 2, 7, 7)
        return self.summarise(maps)


class MViTv2S(FrozenBackbone):
    name = "mvit_v2_s"

    def __init__(self) -> None:
        from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s
        weights = MViT_V2_S_Weights.KINETICS400_V1
        super().__init__(224, weights.transforms().mean, weights.transforms().std)
        self.model = mvit_v2_s(weights=weights)
        self.model.head = nn.Identity()
        self.config = {"backbone": self.name, "weights": str(weights), "input": "16 x 224 x 224",
                       "feature": "final normalised tokens (768); 'cls' is the class token its classifier reads",
                       "time_steps": 8}

    @torch.no_grad()
    def forward(self, clips):
        m = self.model
        with self.autocast():
            x = m.conv_proj(self.prepare(clips))                                   # same steps as MViT.forward
            x = m.pos_encoding(x.flatten(2).transpose(1, 2))
            thw = (m.pos_encoding.temporal_size,) + m.pos_encoding.spatial_size
            for block in m.blocks:
                x, thw = block(x, thw)
            x = m.norm(x).float()
        t, h, w = thw
        patches = x[:, 1:].reshape(x.shape[0], t, h, w, x.shape[-1]).permute(0, 4, 1, 2, 3)   # (B, 768, T, H, W)
        return {"cls": x[:, 0].contiguous(), **self.summarise(patches)}


class PriViBackbone(FrozenBackbone):
    name = "privi"

    def __init__(self, *, privi_root, checkpoint_path, patched_checkpoint_path, device, feature_layer: int = 23) -> None:
        from .features import load_frozen_privi
        super().__init__(224, IMAGENET_MEAN, IMAGENET_STD)
        device = torch.device(device)
        self.feature_layer = feature_layer
        self.model = load_frozen_privi(
            privi_root=privi_root, checkpoint_path=checkpoint_path, patched_checkpoint_path=patched_checkpoint_path,
            device=device, feature_layers=[feature_layer],
            model_config={"frames_per_clip": 16, "dtype": "float16" if device.type == "cuda" else "float32"})
        self.config = {"backbone": self.name, "weights": f"PriVi original ({Path(checkpoint_path).stat().st_size} bytes)",
                       "input": "16 x 224 x 224, INTER_AREA + ImageNet normalisation (same as earlier notebooks)",
                       "feature": f"layer {feature_layer} tokens (1568 = 8 x 14 x 14, 1024)", "time_steps": 8}

    @torch.no_grad()
    def forward(self, clips):
        tokens = self.model(self.prepare(clips))[self.feature_layer].float()      # (B, 1568, 1024), order (t h w)
        b, n, d = tokens.shape
        assert n == 8 * 14 * 14, f"unexpected PriVi token count {n}"
        return self.summarise(tokens.reshape(b, 8, 14, 14, d).permute(0, 4, 1, 2, 3))


def build_backbone(name: str, device: str | torch.device, **privi_kwargs) -> FrozenBackbone:
    """Build one frozen backbone in eval mode on ``device``. ``privi_kwargs`` are only used for "privi"."""

    if name == "privi":
        backbone = PriViBackbone(device=device, **privi_kwargs)
    else:
        backbone = {"mobilenet_v3_large": MobileNetV3Frames, "r2plus1d_18": R2Plus1D, "mvit_v2_s": MViTv2S}[name]()
    backbone = backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    backbone.config["parameters"] = sum(p.numel() for p in backbone.parameters())
    return backbone
