"""Extract PriVi features from a video on CPU.

Usage:
    python demo_backbone.py path/to/video.mp4

The video is split into consecutive 3-second clips. Each clip is sampled to
16 frames at 224x224 and passed through the frozen PriVi backbone. Features
are saved to features/<video_name>.pt.
"""
import sys
import time
from pathlib import Path

import decord
import torch
import torch.nn.functional as F

from privi.backbones.vjepa import VJEPA

FRAMES_PER_CLIP = 16
CLIP_SECONDS = 3.0  # PriVi was pretrained on 3 s snippets
RESOLUTION = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


def load_clips(path):
    """Return (n_clips, 3, 16, 224, 224) tensor and each clip's start time."""
    vr = decord.VideoReader(str(path))
    fps = vr.get_avg_fps()
    clip_len = int(round(CLIP_SECONDS * fps))
    starts = list(range(0, len(vr) - clip_len + 1, clip_len))
    clips = []
    for s in starts:
        idx = torch.linspace(s, s + clip_len - 1, FRAMES_PER_CLIP).long().tolist()
        frames = torch.from_numpy(vr.get_batch(idx).asnumpy())  # (T, H, W, C) uint8
        x = frames.permute(3, 0, 1, 2).float() / 255.0  # (C, T, H, W)
        # resize short side to 224, then center crop 224x224
        _, _, h, w = x.shape
        scale = RESOLUTION / min(h, w)
        x = F.interpolate(x, size=(round(h * scale), round(w * scale)), mode="bilinear", antialias=True)
        _, _, h, w = x.shape
        top, left = (h - RESOLUTION) // 2, (w - RESOLUTION) // 2
        x = x[:, :, top:top + RESOLUTION, left:left + RESOLUTION]
        clips.append((x - MEAN) / STD)
    return torch.stack(clips), [s / fps for s in starts]


def main(video_path):
    video_path = Path(video_path)
    clips, start_times = load_clips(video_path)
    print(f"{video_path.name}: {len(clips)} clips of {CLIP_SECONDS:.0f}s")

    backbone = VJEPA(cfg=dict(
        pretrained_path="data/privi_original.pth",
        training_mode="frozen",
        out_layers=[23]), device="cpu")

    tokens = []
    for i, clip in enumerate(clips):
        t = time.time()
        with torch.no_grad():
            tokens.append(backbone(clip.unsqueeze(0))[23][0])  # (1568, 1024)
        print(f"  clip {i} @ {start_times[i]:5.1f}s -> {tuple(tokens[-1].shape)} ({time.time() - t:.1f}s)")
    tokens = torch.stack(tokens)  # (n_clips, 1568, 1024)
    pooled = tokens.mean(dim=1)   # (n_clips, 1024): one vector per clip

    out = Path("features") / f"{video_path.stem}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"video": str(video_path), "start_times": start_times,
                "tokens": tokens, "pooled": pooled}, out)
    print(f"\nSaved features to {out}")
    print(f"  tokens: {tuple(tokens.shape)}  (clips, patches, dims)")
    print(f"  pooled: {tuple(pooled.shape)}  (clips, dims)")

    # How similar is each clip to the others? Similar actions -> higher values.
    sim = F.cosine_similarity(pooled.unsqueeze(1), pooled.unsqueeze(0), dim=-1)
    print("\nClip-to-clip cosine similarity:")
    print("       " + " ".join(f"{i:>5}" for i in range(len(sim))))
    for i, row in enumerate(sim):
        print(f"  {i:>3}  " + " ".join(f"{v:5.2f}" for v in row))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
