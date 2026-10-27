import argparse
import csv
import io
import sys
import time
import zipfile
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]
PRIVI_ROOT = REPO_ROOT / "notebooks" / "privi-main"
sys.path.insert(0, str(PRIVI_ROOT))

from privi.jepa.src.models.vision_transformer import vit_large


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if "target_encoder" in checkpoint:
        weights = checkpoint["target_encoder"]
    elif "encoder" in checkpoint:
        weights = checkpoint["encoder"]
    else:
        raise ValueError("Checkpoint has no recognized encoder weights.")

    weights = {
        name.replace("module.", "").replace("backbone.", ""): value
        for name, value in weights.items()
    }

    # Match the checkpoint's original temporal position embeddings.
    positions = weights["pos_embed"].shape[1]
    spatial_positions = (224 // 16) ** 2

    if positions % spatial_positions != 0:
        raise ValueError(
            f"Unexpected position embedding size: {positions}"
        )

    model_frames = 2 * (positions // spatial_positions)

    model = vit_large(
        img_size=224,
        patch_size=16,
        num_frames=model_frames,
        tubelet_size=2,
        uniform_power=True,
        use_sdpa=True,
        use_SiLU=False,
        tight_SiLU=False,
        out_layers=[23],
    )

    # Stop if weights do not match; don't silently use random weights.
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    model.eval()

    return model.to(device)


def read_clip(archive, member):
    with av.open(io.BytesIO(archive.read(member))) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"Expected one video stream: {member}")

        frames = [
            frame.to_ndarray(format="rgb24")
            for frame in container.decode(video=0)
        ]

    if len(frames) != 20:
        raise ValueError(
            f"Expected 20 frames, found {len(frames)}: {member}"
        )

    # Sample 16 frames across the existing clip, without extending it.
    indices = np.linspace(0, len(frames) - 1, 16).round().astype(int)
    selected = np.stack([frames[index] for index in indices])

    video = torch.from_numpy(selected).permute(0, 3, 1, 2).float()
    video = video / 255.0

    if video.shape[-2:] != (224, 224):
        video = F.interpolate(
            video,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    video = (video - mean) / std

    # PriVi expects batch, channels, frames, height, width.
    return video.permute(1, 0, 2, 3).unsqueeze(0).contiguous()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PRIVI_ROOT / "data" / "privi_original.pth",
    )
    args = parser.parse_args()

    manifest = (
        REPO_ROOT / "reports" / "chimpbehave" / "clip_manifest.csv"
    )

    for path in (args.zip, args.checkpoint, manifest):
        if not path.is_file():
            raise FileNotFoundError(path)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable in this environment.")

    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    examples = {}
    for row in rows:
        examples.setdefault(int(row["label_id"]), row)

    if set(examples) != set(range(7)):
        raise ValueError("The manifest does not contain all seven classes.")

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Loading checkpoint: {args.checkpoint}", flush=True)

    model = load_model(args.checkpoint, device)
    print("Checkpoint weights matched successfully.", flush=True)

    torch.cuda.reset_peak_memory_stats()

    with zipfile.ZipFile(args.zip, "r") as archive:
        for label_id, row in sorted(examples.items()):
            start = time.perf_counter()
            video = read_clip(archive, row["zip_member"]).to(device)

            with torch.inference_mode():
                with torch.autocast("cuda", dtype=torch.float16):
                    tokens = model(video)[0]
                features = tokens.float().mean(dim=1)

            if features.shape != (1, 1024):
                raise ValueError(
                    f"Unexpected feature shape: {features.shape}"
                )

            if not torch.isfinite(features).all().item():
                raise ValueError("Features contain invalid numbers.")

            torch.cuda.synchronize()
            seconds = time.perf_counter() - start

            print(
                f"PASS | {row['label']:14s} | "
                f"features={tuple(features.shape)} | "
                f"{seconds:.2f}s | {row['clip_name']}",
                flush=True,
            )

            del video, tokens, features

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\nPeak GPU memory allocated: {peak_gb:.2f} GiB")
    print("All seven examples passed. No dataset files were changed.")


if __name__ == "__main__":
    main()