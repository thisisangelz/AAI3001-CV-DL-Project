"""Upload verified archives or retrieve results using native OpenSSH (no API key)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "upload", "refresh", "bootstrap", "setup", "status", "download"])
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    cfg = json.loads(args.connection.read_text(encoding="utf-8"))
    address = "root@" + cfg["host"]
    common = ["-i", cfg["private_key"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "UserKnownHostsFile=" + cfg["known_hosts"], "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3"]
    client = None
    if cfg.get("ssh_python_modules"):
        sys.path.insert(0, cfg["ssh_python_modules"])
        import paramiko
        client = paramiko.SSHClient()
        client.load_host_keys(cfg["known_hosts"])
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect(cfg["host"], port=cfg["port"], username="root",
            pkey=paramiko.Ed25519Key.from_private_key_file(cfg["private_key"]),
            allow_agent=False, look_for_keys=False, timeout=25)
        client.get_transport().set_keepalive(30)

    def ssh(command, capture=False):
        if client is not None:
            _, out, err = client.exec_command(command)
            stdout, stderr = out.read().decode(), err.read().decode()
            status = out.channel.recv_exit_status()
            if not capture:
                print(stdout, end="", flush=True)
                print(stderr, end="", file=sys.stderr, flush=True)
            if status:
                raise RuntimeError(f"Remote command exited {status}: {stderr or stdout}")
            return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=status)
        return subprocess.run(["ssh", *common, "-p", str(cfg["port"]), address, command],
            check=True, text=True, capture_output=capture)

    def copy(source, target, download=False, resume=True):
        if client is not None:
            with paramiko.SFTPClient.from_transport(client.get_transport(), window_size=64*1024*1024) as sftp:
                last = [time.monotonic()]
                def progress(done, total):
                    now = time.monotonic()
                    if now-last[0] >= 25:
                        print(f"  {done/2**20:.1f}/{total/2**20:.1f} MiB transferred", flush=True)
                        last[0] = now
                if download:
                    sftp.get(str(source), str(target), callback=progress, max_concurrent_prefetch_requests=64)
                else:
                    sftp.put(str(source), str(target), callback=progress)
            return
        files = [f"{address}:{source}", str(target)] if download else [str(source), f"{address}:{target}"]
        if not download:
            local = str(source).replace("\\", "/").replace('"', '\\"')
            remote = str(target).replace('"', '\\"')
            exists = ssh("if test -f " + shlex.quote(str(target)) + "; then echo exists; fi", True)
            verb = "reput" if resume and exists.stdout.strip() == "exists" else "put"
            subprocess.run(["sftp", *common, "-P", str(cfg["port"]), "-B", "262144",
                "-R", "256", "-b", "-", address], input=f'{verb} "{local}" "{remote}"\n',
                text=True, check=True)
            return
        subprocess.run(["scp", *common, "-X", "nrequests=256", "-X", "buffer=262144",
            "-P", str(cfg["port"]), *files], check=True)

    root = "/workspace/chimp-project"
    uploads = "/workspace/chimp-uploads"
    if args.action == "check":
        ssh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; python3 --version; df -h /workspace")
    elif args.action == "upload":
        if args.bundle is None:
            parser.error("upload needs --bundle")
        archives = json.loads((args.bundle / "archives.json").read_text())
        ssh(f"mkdir -p {root} {uploads}")
        def upload_one(index_item):
            index, item = index_item
            # Only builder-generated basenames and hex checksums enter the remote shell.
            name = item["name"]
            if Path(name).name != name or not name.startswith(("project.", "videos-")):
                raise ValueError("Invalid archive basename")
            expected = item["sha256"]
            if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
                raise ValueError("Invalid checksum")
            remote = uploads + "/" + name
            result = ssh("if test -f " + shlex.quote(remote) + "; then sha256sum " + shlex.quote(remote) + "; fi", True)
            if result.stdout.split()[:1] != [expected]:
                print(f"Uploading {index}/{len(archives)}: {name} ({item['bytes']/2**20:.1f} MiB)", flush=True)
                copy(args.bundle / name, remote + ".part")
                ssh(f"echo '{expected}  {remote}.part' | sha256sum -c - && mv {remote}.part {remote}")
            else:
                print(f"Reusing verified {index}/{len(archives)}: {name}", flush=True)
            ssh(f"tar --no-same-owner -xf {remote} -C {root}")
        # Copy metadata first, then independent video shards. Never share an SFTP
        # session across threads; the optional Python client uses a serial fallback.
        upload_one((1, archives[0]))
        from concurrent.futures import ThreadPoolExecutor
        workers = 1 if client is not None else args.workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(upload_one, enumerate(archives[1:], 2)))
        print("UPLOAD_COMPLETE: every archive verified and extracted", flush=True)
    elif args.action == "refresh":
        if args.bundle is None:
            parser.error("refresh needs --bundle")
        bundle = json.loads((args.bundle / "bundle_manifest.json").read_text())
        project = Path(__file__).resolve().parents[2]
        for item in bundle["files"]:
            if item["path"].startswith("tools/runpod/"):
                remote = root + "/" + item["path"]
                copy(project / item["path"], remote, resume=False)
                ssh(f"echo '{item['sha256']}  {remote}' | sha256sum -c -")
        copy(args.bundle / "bundle_manifest.json", root + "/bundle_manifest.json", resume=False)
        print("PROJECT_METADATA_REFRESHED", flush=True)
    elif args.action == "bootstrap":
        # Install dependencies while independent video shards are still uploading.
        ssh(f"cd {root} && head -n -1 tools/runpod/setup_linux.sh > tools/runpod/setup_environment_only.sh "
            "&& nohup bash -c 'bash tools/runpod/setup_environment_only.sh; "
            "echo $? > /workspace/chimp-env.exit' > /workspace/chimp-env.log 2>&1 < /dev/null &")
        print("ENVIRONMENT_INSTALL_LAUNCHED", flush=True)
    elif args.action == "setup":
        # Detached setup survives local SSH disconnects. It never starts training.
        ssh(f"cd {root} && (test ! -f /workspace/chimp-setup.pid || ! kill -0 $(cat /workspace/chimp-setup.pid) 2>/dev/null) "
            "&& nohup bash -c 'echo $$ > /workspace/chimp-setup.pid; "
            "bash tools/runpod/setup_linux.sh; result=$?; echo $result > /workspace/chimp-setup.exit; exit $result' "
            "> /workspace/chimp-setup.log 2>&1 < /dev/null &")
        print("SETUP_LAUNCHED", flush=True)
    elif args.action == "status":
        ssh("if test -f /workspace/chimp-setup.exit; then echo EXIT=$(cat /workspace/chimp-setup.exit); fi; "
            "if test -f /workspace/chimp-env.exit; then echo ENV_EXIT=$(cat /workspace/chimp-env.exit); fi; "
            "du -sh /workspace/chimp-uploads /workspace/chimp-project /opt/chimp-training-venv 2>/dev/null || true; "
            "tail -n 8 /workspace/chimp-env.log 2>/dev/null || true; "
            "tail -n 14 /workspace/chimp-setup.log 2>/dev/null || true")
    elif args.action == "download":
        if args.destination is None:
            parser.error("download needs --destination")
        # Skip the bulky source videos, exported JPEGs and dependency caches.
        # Call while training is stopped/completed for a consistent recovery snapshot.
        run = "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged640_v3_runpod_v1"
        remote_tar = "/workspace/chimp-results.tar.gz"
        ssh(f"cd {root} && tar -czf {remote_tar} --exclude='*/data/images' --exclude='*/library_cache' {run}")
        args.destination.mkdir(parents=True, exist_ok=True)
        dest = args.destination / "chimp-results.tar.gz"
        copy(remote_tar, dest, True)
        import hashlib
        with dest.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = ssh(f"sha256sum {remote_tar}", True).stdout.split()[0]
        if actual != expected:
            raise ValueError("Downloaded results failed SHA-256 verification")
        with tarfile.open(dest) as tar:
            tar.extractall(args.destination, filter="data")
        print(f"DOWNLOAD_VERIFIED: {args.destination}", flush=True)


if __name__ == "__main__":
    main()
