"""Verify and optionally restore a verified Pod snapshot on a matching Linux image.

Default: print backup status. Restoration needs --restore --target-root / on Linux.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--target-root", type=Path)
    args = parser.parse_args()
    backup = args.backup.resolve()
    manifest = json.loads((backup/"inventory.json").read_text())
    verified = json.loads((backup/"verification.json").read_text())
    assert verified["verified"] and verified["safe_to_stop"]
    for name, key in [("inventory.json","inventory_sha256"),
                      ("local_objects.json","local_objects_manifest_sha256"),
                      ("archives.json","archives_manifest_sha256")]:
        if digest(backup/name) != verified[key]:
            raise RuntimeError(f"Backup metadata changed: {name}")
    print(f"Backup contains {manifest['file_count']} files ({manifest['file_bytes']/2**30:.2f} GiB before deduplication).")
    print("Image:",manifest["image"])
    if not args.restore:
        print("Metadata verified. To restore, upload the entire backup folder to a matching Linux Pod, then pass --restore --target-root /.")
        return
    if os.name != "posix" or args.target_root is None:
        raise RuntimeError("Restore only on Linux with an explicit --target-root")
    target_root = args.target_root.resolve()
    roots = [PurePosixPath(p) for p in manifest["roots"]]
    entries = manifest["entries"]
    def target(entry):
        path = PurePosixPath(entry["path"])
        if not path.is_absolute() or ".." in path.parts or not any(path.is_relative_to(r) for r in roots):
            raise RuntimeError("Unsafe destination in backup manifest")
        result = target_root/Path(*path.parts[1:])
        for parent in result.parents:
            if parent == target_root:
                break
            if parent.is_symlink():
                raise RuntimeError(f"Existing destination parent is a symlink: {parent}")
        return result
    if target_root == Path("/") and digest("/usr/bin/python3.12") != manifest["base_python_sha256"]:
        raise RuntimeError("Base Python differs from the captured image; restore using the pinned image first")
    directories = [e for e in entries if e["type"] == "directory"]
    for entry in sorted(directories,key=lambda e:len(PurePosixPath(e["path"]).parts)):
        target(entry).mkdir(parents=True,exist_ok=True)
    files = {}
    for entry in entries:
        if entry["type"] == "file":
            files.setdefault(entry["sha256"],[]).append(entry)
    restored = set()
    def write_object(checksum,stream):
        destinations = files[checksum]
        first = target(destinations[0])
        if first.is_symlink():
            raise RuntimeError(f"Refusing to overwrite an existing symlink: {first}")
        temporary = first.with_name(first.name+".restore-part")
        h=hashlib.sha256()
        with temporary.open("wb") as output:
            for block in iter(lambda:stream.read(4*1024*1024),b""):
                h.update(block)
                output.write(block)
        if h.hexdigest() != checksum:
            raise RuntimeError(f"Corrupt object: {checksum}")
        temporary.replace(first)
        for entry in destinations[1:]:
            destination=target(entry)
            if destination.is_symlink():
                raise RuntimeError(f"Refusing to overwrite a symlink: {destination}")
            shutil.copyfile(first,destination)
        restored.add(checksum)
    local = json.loads((backup/"local_objects.json").read_text())
    for checksum,relative in local.items():
        with (backup/relative).open("rb") as stream:
            write_object(checksum,stream)
    for archive in json.loads((backup/"archives.json").read_text()):
        path=backup/"archives"/archive["name"]
        if digest(path) != archive["sha256"]:
            raise RuntimeError(f"Corrupt archive: {path}")
        with tarfile.open(path,"r|gz") as tar:
            for member in tar:
                checksum=PurePosixPath(member.name).name
                if not member.isfile() or checksum not in files or checksum in restored or member.name != checksum[:2]+"/"+checksum:
                    raise RuntimeError("Unexpected archived object")
                write_object(checksum,tar.extractfile(member))
    if restored != set(files):
        raise RuntimeError("Snapshot restoration is incomplete")
    for entry in entries:
        if entry["type"] == "symlink":
            destination=target(entry)
            if destination.is_symlink():
                destination.unlink()
            elif destination.exists():
                raise RuntimeError(f"Expected a symlink, found existing data: {destination}")
            destination.symlink_to(entry["target"])
    for entry in [e for e in entries if e["type"] != "directory"]+list(reversed(directories)):
        destination=target(entry)
        if entry["type"] != "symlink":
            destination.chmod(entry["mode"])
        if os.geteuid() == 0:
            os.chown(destination,entry["uid"],entry["gid"],follow_symlinks=False)
        os.utime(destination,ns=(entry["mtime_ns"],entry["mtime_ns"]),follow_symlinks=False)
    print("RESTORE_COMPLETE: all file contents verified; directories, symlinks and permissions restored.")
    print("Training remains off. Use the original stage commands only when ready.")


if __name__ == "__main__":
    main()
