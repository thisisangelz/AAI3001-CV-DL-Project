"""Exercise archive restore, duplicate contents, symlinks, modes and corruption."""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile


def main():
    assert os.name == "posix", "Run the restore self-test on Linux"
    script=Path(__file__).with_name("restore_pod_backup.py")
    with tempfile.TemporaryDirectory(prefix="chimp-restore-test-") as temporary:
        base=Path(temporary)
        backup=base/"backup"
        (backup/"objects").mkdir(parents=True)
        (backup/"archives").mkdir()
        first,second=b"first file\x00\n",b"archived bytes\xff\n"
        ha,hb=hashlib.sha256(first).hexdigest(),hashlib.sha256(second).hexdigest()
        relative="objects/"+ha
        (backup/relative).write_bytes(first)
        moment=1700000000000000000
        def entry(path,kind,**extra):
            return {"path":path,"type":kind,"mode":0o755 if kind=="directory" else 0o640,
                    "mtime_ns":moment,"uid":os.getuid(),"gid":os.getgid(),**extra}
        entries=[entry("/workspace","directory"),entry("/workspace/nested","directory"),
            entry("/workspace/nested/a","file",bytes=len(first),sha256=ha),
            entry("/workspace/nested/duplicate","file",bytes=len(first),sha256=ha),
            entry("/workspace/nested/b","file",bytes=len(second),sha256=hb),
            entry("/workspace/link","symlink",target="nested/a")]
        manifest={"roots":["/workspace"],"entries":entries,"image":"self-test",
                  "file_count":3,"file_bytes":len(first)*2+len(second)}
        archive=backup/"archives/objects-001.tar.gz"
        with tarfile.open(archive,"w:gz") as tar:
            info=tarfile.TarInfo(hb[:2]+"/"+hb)
            info.size=len(second)
            tar.addfile(info,io.BytesIO(second))
        values={"inventory.json":manifest,"local_objects.json":{ha:relative},
                "archives.json":[{"name":archive.name,"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"objects":[hb]}]}
        for name,value in values.items():
            (backup/name).write_text(json.dumps(value))
        report={"verified":True,"safe_to_stop":True}
        for name,key in [("inventory.json","inventory_sha256"),("local_objects.json","local_objects_manifest_sha256"),("archives.json","archives_manifest_sha256")]:
            report[key]=hashlib.sha256((backup/name).read_bytes()).hexdigest()
        (backup/"verification.json").write_text(json.dumps(report))
        command=[sys.executable,str(script),"--backup",str(backup),"--restore","--target-root",str(base/"restored")]
        subprocess.run(command,check=True)
        restored=base/"restored/workspace"
        assert (restored/"nested/a").read_bytes()==first
        assert (restored/"nested/duplicate").read_bytes()==first
        assert (restored/"nested/b").read_bytes()==second
        assert os.readlink(restored/"link")=="nested/a"
        assert stat.S_IMODE((restored/"nested/a").stat().st_mode)==0o640
        assert (restored/"nested/a").stat().st_mtime_ns==moment
        archive.write_bytes(archive.read_bytes()+b"corrupt")
        failed=subprocess.run(command,capture_output=True,text=True)
        assert failed.returncode!=0 and "Corrupt archive" in failed.stderr
        print("RESTORE_SELFTEST_PASS: files, duplicates, archive, symlinks, modes, timestamps and corruption refusal")


if __name__=="__main__":
    main()
