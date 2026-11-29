"""Create a verified, resumable upload bundle without changing source datasets."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import io
import json
from pathlib import Path
import sqlite3
import tarfile

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = Path("notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_v1")
REFERENCE = Path("notebooks/work/chimp_rfdetr_tuning_artifacts/resolution640_v1")
PRETRAINED = Path("notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/library_cache/rfdetr/rf-detr-small.pth")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--project-only", action="store_true", help="Refresh metadata/code without rewriting existing video shards")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / ARTIFACT / "run_config.json").read_text())
    build = ROOT / cfg["merged_build"]
    checksums = json.loads((build / "checksums.json").read_text())
    entries = {}

    def include(path, expected=None):
        path = path.resolve()
        relative = path.relative_to(ROOT).as_posix()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular project file: {path}")
        checksum = digest(path)
        if expected is not None and checksum != expected:
            raise ValueError(f"Source differs from frozen identity: {relative}")
        entries[relative] = {"path": relative, "bytes": path.stat().st_size, "sha256": checksum}

    for relative, checksum in sorted(checksums.items()):
        include(build / relative, checksum)
    include(build / "checksums.json")
    include(ROOT / "data/chimp_merge_v3/CURRENT.json")
    include(ROOT / "requirements.txt")
    for path in sorted((ROOT / "notebooks/video_pipeline").glob("*.py")):
        include(path, cfg["code"].get(path.stem))
    include(ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb")
    include(ROOT / PRETRAINED, cfg["initialization_sha256"])
    for relative in ["run_config.json", "frame_manifest.csv", "models/rfdetr_small/checkpoint_best_total.pth"]:
        include(ROOT / REFERENCE / relative)
    for path in sorted((ROOT / "tools/runpod").iterdir()):
        if path.is_file() and path.suffix in {".py", ".sh", ".txt", ".md", ".ps1"} and path.name != "resolved-linux.txt":
            include(path)
    media = []
    with sqlite3.connect((build / "manifest.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        videos = db.execute("""SELECT DISTINCT v.relative_path,v.video_sha256 FROM videos v
            JOIN frames f USING(video_uid) WHERE v.source_id IN ('chimpact','panaf500_chimp')
            AND v.split IN ('train','validation') AND f.detector_eligible=1 ORDER BY v.relative_path""").fetchall()
    for relative, checksum in videos:
        path = ROOT / "data" / relative
        include(path, checksum)
        media.append(path.relative_to(ROOT).as_posix())
    bundle = {"format": 1, "merged_build": cfg["merged_build"],
        "sources": cfg["dataset_identity"]["sources"],
        "expected_dataset_signature": cfg["dataset"],
        "expected_training_versions": cfg["versions"], "expected_recipe": cfg["recipe"],
        "expected_stopping": cfg["stopping"], "pretrained": PRETRAINED.as_posix(),
        "historical_reference": REFERENCE.as_posix(), "files": list(entries.values()),
        "media_files": len(media), "test_holdout_media_included": False,
        "persistent_storage": False, "training_authorized_in_setup": False}
    manifest_bytes = (json.dumps(bundle, indent=2) + "\n").encode()
    (output / "bundle_manifest.json").write_bytes(manifest_bytes)
    archives = []

    def archive(name, paths, compressed=False, manifest=False):
        dest = output / name
        print(f"Packing {name}: {len(paths)} files", flush=True)
        kwargs = {"compresslevel": 1} if compressed else {}
        with tarfile.open(dest, "w:gz" if compressed else "w", **kwargs) as tar:
            for relative in paths:
                tar.add(ROOT / relative, arcname=relative, recursive=False)
            if manifest:
                info = tarfile.TarInfo("bundle_manifest.json")
                info.size = len(manifest_bytes)
                tar.addfile(info, io.BytesIO(manifest_bytes))
        archives.append({"name": name, "bytes": dest.stat().st_size, "sha256": digest(dest)})

    archive("project.tar.gz", [p for p in entries if p not in set(media)], True, True)
    if args.project_only:
        previous = json.loads((output / "archives.json").read_text())
        archives += [a for a in previous if a["name"].startswith("videos-")]
        (output / "archives.json").write_text(json.dumps(archives, indent=2) + "\n", encoding="utf-8")
        print("PROJECT_REFRESH_COMPLETE: existing video shards unchanged", flush=True)
        return
    shard, shard_size, shard_number = [], 0, 1
    for relative in media:
        size = entries[relative]["bytes"]
        if shard and shard_size + size > 512 * 1024 * 1024:
            archive(f"videos-{shard_number:03d}.tar", shard)
            shard, shard_size, shard_number = [], 0, shard_number + 1
        shard.append(relative)
        shard_size += size
    if shard:
        archive(f"videos-{shard_number:03d}.tar", shard)
    (output / "archives.json").write_text(json.dumps(archives, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archives": len(archives), "upload_bytes": sum(a["bytes"] for a in archives),
        "video_files": len(media), "files": len(entries), "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
