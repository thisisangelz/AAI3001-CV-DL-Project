"""Capture application files and the Linux training environment for safe Pod stop."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import stat
import tarfile
import time

ROOTS = ["/workspace", "/opt/chimp-training-venv", "/root/.cache",
         "/usr/local/share/jupyter/kernels/chimp-v3"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scan(output):
    entries = []
    def visit(path):
        before = path.lstat()
        entry = {"path": str(path), "mode": stat.S_IMODE(before.st_mode),
                 "mtime_ns": before.st_mtime_ns, "uid": before.st_uid, "gid": before.st_gid}
        if stat.S_ISLNK(before.st_mode):
            entry.update(type="symlink", target=os.readlink(path))
        elif stat.S_ISDIR(before.st_mode):
            entry["type"] = "directory"
        elif stat.S_ISREG(before.st_mode):
            checksum = digest(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"File changed during snapshot: {path}")
            entry.update(type="file", bytes=before.st_size, sha256=checksum)
        else:
            raise RuntimeError(f"Unsupported live special file; do not stop yet: {path}")
        entries.append(entry)
        if entry["type"] == "directory":
            for child in sorted(path.iterdir()):
                visit(child)
    for root in ROOTS:
        if not Path(root).exists():
            raise FileNotFoundError(root)
        visit(Path(root))
    files = [e for e in entries if e["type"] == "file"]
    manifest = {"format": "chimp-pod-snapshot-v1", "pod_id": "vg43c9e1iv03nq",
        "created_unix": time.time(), "image": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
        "roots": ROOTS, "platform": platform.platform(),
        "os_release": Path("/etc/os-release").read_text(),
        "base_python_sha256": digest(Path("/usr/bin/python3.12")),
        "scope": "All regular files, directories and symlinks under the listed application/environment/cache roots. Base OS, driver, live process memory and runtime SSH host keys are recreated by the pinned container image.",
        "entries": entries, "file_count": len(files),
        "file_bytes": sum(e["bytes"] for e in files),
        "unique_content_bytes": sum({e["sha256"]:e["bytes"] for e in files}.values())}
    output.mkdir(parents=True, exist_ok=True)
    (output / "inventory.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k:manifest[k] for k in ["file_count", "file_bytes", "unique_content_bytes"]}), flush=True)


def pack(output):
    manifest = json.loads((output / "inventory.json").read_text())
    request = json.loads((output / "missing.json").read_text())
    objects = {e["sha256"]: e for e in manifest["entries"] if e["type"] == "file"}
    missing = request["missing"]
    if len(missing) != len(set(missing)) or not set(missing) <= objects.keys():
        raise ValueError("Invalid missing-object request")
    groups, current, size = [], [], 0
    for checksum in sorted(missing):
        entry = objects[checksum]
        if current and size + entry["bytes"] > 512*1024*1024:
            groups.append(current)
            current, size = [], 0
        current.append(checksum)
        size += entry["bytes"]
    if current:
        groups.append(current)

    def one(item):
        number, members = item
        path = output / f"objects-{number:03d}.tar.gz"
        with tarfile.open(path, "w:gz", compresslevel=1) as archive:
            for checksum in members:
                entry = objects[checksum]
                source = Path(entry["path"])
                before = source.stat()
                if (before.st_size, before.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"]):
                    raise RuntimeError(f"Snapshot input changed: {source}")
                h = hashlib.sha256()
                with source.open("rb") as stream:
                    class Reader:
                        def read(self, count=-1):
                            block = stream.read(count)
                            h.update(block)
                            return block
                    info = tarfile.TarInfo(checksum[:2] + "/" + checksum)
                    info.size = entry["bytes"]
                    archive.addfile(info, Reader())
                if h.hexdigest() != checksum:
                    raise RuntimeError(f"Snapshot content changed: {source}")
        result = {"name":path.name, "bytes":path.stat().st_size,
                  "sha256":digest(path), "objects":members}
        print(f"Packed {number}/{len(groups)}: {path.name} ({result['bytes']/2**20:.1f} MiB)", flush=True)
        return result
    with ThreadPoolExecutor(max_workers=3) as executor:
        archives = list(executor.map(one, enumerate(groups, 1)))
    (output / "archives.json").write_text(json.dumps(archives, indent=2) + "\n")
    print("PACK_COMPLETE", json.dumps({"archives":len(archives),
          "download_bytes":sum(a["bytes"] for a in archives)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["scan", "pack"])
    parser.add_argument("--output", default="/tmp/chimp-pod-backup", type=Path)
    args = parser.parse_args()
    {"scan":scan, "pack":pack}[args.action](args.output)
