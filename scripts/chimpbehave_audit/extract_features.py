import argparse
import csv
import hashlib
import json
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from feature_smoke_test import (
    PRIVI_ROOT,
    REPO_ROOT,
    load_model,
    read_clip,
)


CHUNK_SIZE = 100


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hash():
    paths = [
        Path(__file__).resolve(),
        Path(__file__).with_name("feature_smoke_test.py").resolve(),
    ]
    paths.extend(sorted((PRIVI_ROOT / "privi" / "jepa" / "src").rglob("*.py")))

    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(REPO_ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_chunk(path, features, clip_names):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            features=features,
            clip_names=np.asarray(clip_names, dtype=str),
        )
    temporary.replace(path)


def read_chunk(path, expected_names):
    with np.load(path, allow_pickle=False) as saved:
        names = saved["clip_names"].tolist()
        features = saved["features"]

    if names != expected_names:
        raise ValueError(f"Cached clip order does not match: {path}")

    if features.shape != (len(expected_names), 1024):
        raise ValueError(f"Unexpected cached feature shape: {path}")

    if features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError(f"Invalid cached feature values: {path}")

    return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PRIVI_ROOT / "data" / "privi_original.pth",
    )
    args = parser.parse_args()

    manifest = REPO_ROOT / "reports/chimpbehave/clip_manifest.csv"
    output_dir = REPO_ROOT / "audit_work/chimpbehave/features"
    metadata_path = output_dir / "extraction_metadata.json"

    for path in (args.zip, args.checkpoint, manifest):
        if not path.is_file():
            raise FileNotFoundError(path)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable.")

    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError("The manifest is empty.")

    clip_names = [row["clip_name"] for row in rows]
    members = [row["zip_member"] for row in rows]

    if len(set(clip_names)) != len(rows) or len(set(members)) != len(rows):
        raise ValueError("The manifest contains duplicate clips.")

    print("Checking input fingerprints. This reads the ZIP once.", flush=True)

    signature = {
        "manifest_sha256": file_hash(manifest),
        "archive_sha256": file_hash(args.zip),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "code_sha256": code_hash(),
        "versions": {
            name: version(name)
            for name in ("torch", "numpy", "av")
        },
        "clip_count": len(rows),
        "sampled_frames": 16,
        "feature_dimensions": 1024,
        "pooling": "mean",
        "precision": "float16_inference_float32_pooling",
        "chunk_size": CHUNK_SIZE,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous != signature:
            raise ValueError(
                "Inputs, code or package versions changed since the previous "
                "run. Stop here and review before reusing the feature cache."
            )
    else:
        if any(output_dir.glob("chunk_*.npz")):
            raise ValueError("Feature chunks exist without their metadata.")

        metadata_path.write_text(
            json.dumps(signature, indent=2),
            encoding="utf-8",
        )

    device = torch.device("cuda")
    model = None
    chunks = []

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Processing {len(rows):,} clips.", flush=True)

    with zipfile.ZipFile(args.zip, "r") as archive:
        with tqdm(total=len(rows), desc="PriVi features", unit="clip") as bar:
            for start in range(0, len(rows), CHUNK_SIZE):
                batch_rows = rows[start:start + CHUNK_SIZE]
                expected_names = [row["clip_name"] for row in batch_rows]
                chunk_path = output_dir / f"chunk_{start:06d}.npz"

                if chunk_path.exists():
                    features = read_chunk(chunk_path, expected_names)
                    chunks.append(features)
                    bar.update(len(batch_rows))
                    continue

                if model is None:
                    tqdm.write("Loading the frozen PriVi model...")
                    model = load_model(args.checkpoint, device)

                features = np.empty(
                    (len(batch_rows), 1024), dtype=np.float32
                )

                for index, row in enumerate(batch_rows):
                    video = read_clip(archive, row["zip_member"]).to(device)

                    with torch.inference_mode():
                        with torch.autocast("cuda", dtype=torch.float16):
                            tokens = model(video)[0]
                        pooled = tokens.float().mean(dim=1)

                    values = pooled.cpu().numpy()

                    if values.shape != (1, 1024):
                        raise ValueError(
                            f"Unexpected feature shape: {row['clip_name']}"
                        )
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"Invalid feature values: {row['clip_name']}"
                        )

                    features[index] = values[0]
                    del video, tokens, pooled
                    bar.update(1)

                save_chunk(chunk_path, features, expected_names)
                chunks.append(features)

    all_features = np.concatenate(chunks, axis=0)
    output_path = output_dir / "features.npz"
    temporary = output_path.with_suffix(".tmp")

    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            features=all_features,
            clip_names=np.asarray(clip_names, dtype=str),
            label_ids=np.asarray(
                [int(row["label_id"]) for row in rows],
                dtype=np.int64,
            ),
            source_recordings=np.asarray(
                [row["source_recording"] for row in rows],
                dtype=str,
            ),
            manifest_sha256=np.asarray(signature["manifest_sha256"]),
        )

    temporary.replace(output_path)

    print(f"\nFinished: {len(rows):,} clips")
    print(f"Feature shape: {all_features.shape}")
    print(f"Saved to: {output_path}")
    print("No videos or labels were modified.")
    print("Classifier training and Cleanlab checks have not run yet.")


if __name__ == "__main__":
    main()