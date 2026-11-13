"""Build and verify a standalone local backup before stopping the training Pod."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "download", "verify"])
    parser.add_argument("--backup", required=True, type=Path)
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--wait-for-download", action="store_true", help="Verify completed archives while remaining downloads finish")
    args = parser.parse_args()
    backup = args.backup.resolve()
    cfg = json.loads(args.connection.read_text())
    known = "UserKnownHostsFile=" + cfg["known_hosts"]
    common = ["-i", cfg["private_key"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
              "-o", known, "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30"]
    address = "root@" + cfg["host"]
    backup.mkdir(parents=True, exist_ok=True)
    downloads = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/runpod_downloads"
    task = args.connection.parent

    if args.action == "prepare":
        subprocess.run(["scp", *common, "-P", str(cfg["port"]),
            address+":/tmp/chimp-pod-backup/inventory.json", str(backup/"inventory.json")], check=True)
    manifest = json.loads((backup/"inventory.json").read_text())
    objects = {e["sha256"]:e for e in manifest["entries"] if e["type"] == "file"}

    if args.action == "prepare":
        grouped = {}
        for entry in manifest["entries"]:
            if entry["type"] == "file":
                grouped.setdefault(entry["sha256"], []).append(entry)
        def candidates(entry):
            path = entry["path"]
            prefix = "/workspace/chimp-project/"
            if path.startswith(prefix):
                relative = path[len(prefix):]
                yield ROOT/relative
                yield downloads/relative
            if path.startswith("/workspace/chimp-uploads/"):
                yield task/"runpod_upload"/Path(path).name
            if path.startswith("/workspace/") and "/" not in path[len("/workspace/"):]:
                yield downloads/Path(path).name
                if path == "/workspace/chimp-smoke.log":
                    yield downloads/"notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_runpod_v1_smoke/run.log"
                if path == "/workspace/chimp-benchmark.log":
                    yield downloads/"notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_runpod_v1_speed_v1/run.log"
            prefix = "/opt/chimp-training-venv/lib/python3.12/site-packages/"
            if path.startswith(prefix) and entry["bytes"] >= 1024*1024:
                yield Path.home()/".conda/envs/cvdl/Lib/site-packages"/path[len(prefix):]
            prefix = "/root/.cache/pip/"
            if path.startswith(prefix) and entry["bytes"] >= 1024*1024:
                yield Path.home()/"AppData/Local/pip/Cache"/path[len(prefix):]
        reused, missing, hash_cache = {}, [], {}
        tick = time.monotonic()
        for index, (checksum, entry) in enumerate(objects.items(), 1):
            relative = Path("objects")/checksum[:2]/checksum
            destination = backup/relative
            if destination.is_file() and destination.stat().st_size == entry["bytes"] and digest(destination) == checksum:
                reused[checksum] = relative.as_posix()
                continue
            found = False
            for equivalent in grouped[checksum]:
                for source in candidates(equivalent):
                    if not source.is_file() or source.stat().st_size != entry["bytes"]:
                        continue
                    key = str(source)
                    if key not in hash_cache:
                        hash_cache[key] = digest(source)
                    if hash_cache[key] == checksum:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, destination)
                        reused[checksum] = relative.as_posix()
                        found = True
                        break
                if found:
                    break
            if not found:
                missing.append(checksum)
            if time.monotonic()-tick > 15:
                print(f"Checked {index}/{len(objects)} unique contents; {len(reused)} reusable", flush=True)
                tick = time.monotonic()
        (backup/"local_objects.json").write_text(json.dumps(reused, indent=2)+"\n")
        (backup/"missing.json").write_text(json.dumps({"missing":missing}, indent=2)+"\n")
        summary = {"files":manifest["file_count"], "unique_objects":len(objects),
            "reused_objects":len(reused), "reused_bytes":sum(objects[s]["bytes"] for s in reused),
            "missing_objects":len(missing), "missing_uncompressed_bytes":sum(objects[s]["bytes"] for s in missing)}
        (backup/"reuse_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print("LOCAL_REUSE_COMPLETE", json.dumps(summary), flush=True)
        subprocess.run(["scp", *common, "-P", str(cfg["port"]), str(backup/"missing.json"),
            address+":/tmp/chimp-pod-backup/missing.json"], check=True)
        return

    if args.action == "download":
        subprocess.run(["scp", *common, "-P", str(cfg["port"]),
            address+":/tmp/chimp-pod-backup/archives.json", str(backup/"archives.json")], check=True)
        archives = json.loads((backup/"archives.json").read_text())
        (backup/"archives").mkdir(exist_ok=True)
        def one(item):
            index, archive = item
            name = archive["name"]
            assert Path(name).name == name and name.startswith("objects-")
            destination = backup/"archives"/name
            if destination.exists() and destination.stat().st_size == archive["bytes"] and digest(destination) == archive["sha256"]:
                print(f"Verified existing archive {index}/{len(archives)}", flush=True)
                return
            temporary = destination.with_suffix(destination.suffix+".part")
            print(f"Downloading {index}/{len(archives)}: {name} ({archive['bytes']/2**20:.1f} MiB)", flush=True)
            subprocess.run(["scp", *common, "-X", "nrequests=256", "-X", "buffer=262144", "-P", str(cfg["port"]),
                address+":/tmp/chimp-pod-backup/"+name, str(temporary)], check=True)
            if digest(temporary) != archive["sha256"]:
                raise RuntimeError(f"Archive failed checksum: {name}")
            temporary.replace(destination)
            print(f"Archive {index}/{len(archives)} checksum passed", flush=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(one, enumerate(archives,1)))
        print("DOWNLOAD_COMPLETE", flush=True)
        return

    # Verify every file's content, including reused local inputs and all payloads
    # inside the compressed archives. Stop is forbidden until this succeeds.
    local = json.loads((backup/"local_objects.json").read_text())
    archives = json.loads((backup/"archives.json").read_text())
    covered = set()
    for checksum, relative in local.items():
        path = backup/relative
        if path.stat().st_size != objects[checksum]["bytes"] or digest(path) != checksum:
            raise RuntimeError(f"Local backup object mismatch: {checksum}")
        covered.add(checksum)
    for index, archive in enumerate(archives,1):
        path = backup/"archives"/archive["name"]
        deadline = time.monotonic()+3600
        while args.wait_for_download and not path.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Download did not finish; do not stop the Pod")
            time.sleep(2)
        if path.stat().st_size != archive["bytes"] or digest(path) != archive["sha256"]:
            raise RuntimeError(f"Archive checksum mismatch: {path.name}")
        members = set()
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                checksum = Path(member.name).name
                if not member.isfile() or member.name != checksum[:2]+"/"+checksum or checksum not in objects or checksum in covered:
                    raise RuntimeError("Unexpected or duplicate archive member")
                stream = tar.extractfile(member)
                if member.size != objects[checksum]["bytes"] or hashlib.file_digest(stream,"sha256").hexdigest() != checksum:
                    raise RuntimeError(f"Archived content mismatch: {checksum}")
                members.add(checksum)
                covered.add(checksum)
        if members != set(archive["objects"]):
            raise RuntimeError("Archive member inventory mismatch")
        print(f"Verified archive contents {index}/{len(archives)}", flush=True)
    if covered != set(objects):
        raise RuntimeError("Backup is incomplete; do not stop the Pod")
    report = {"verified":True, "pod_id":manifest["pod_id"], "files":manifest["file_count"],
        "unique_objects":len(objects), "file_bytes":manifest["file_bytes"], "roots":manifest["roots"],
        "inventory_sha256":digest(backup/"inventory.json"), "verified_unix":time.time(),
        "local_objects_manifest_sha256":digest(backup/"local_objects.json"),
        "archives_manifest_sha256":digest(backup/"archives.json"), "safe_to_stop":True}
    (backup/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print("BACKUP_VERIFIED", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
