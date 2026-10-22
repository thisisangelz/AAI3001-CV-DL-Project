"""Acquire official ChimpBehave sources without altering other datasets.

Run with --acquire, then --verify after inspecting the native annotation schema.
Only requests, OpenCV, and the Python standard library are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlencode, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/chimpbehave"
META = DATA / "official_metadata"
OUT = ROOT / "dataset_harmonisation"
REPO = "https://github.com/MitchFuchs/ChimpBehave"
API = "https://api.github.com/repos/MitchFuchs/ChimpBehave"
ARCHIVES = [("chimpbehave.tar", "1KwdALFX7lRnFD8nQq_qIIzIWAK0sO4Jw"),
            ("bboxes.tar.xz", "1RYp11Gj1jdU9KssIqqT8GBzX9lrCITuT")]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def table(path, rows, fields=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def session():
    s = requests.Session()
    s.headers.update({"User-Agent": "ChimpBehave-source-acquisition/1.0", "Accept-Encoding": "identity"})
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504])))
    return s


def snapshot():
    baseline = META / "protected_inputs_before.json"
    if baseline.exists():
        return json.loads(baseline.read_text(encoding="utf-8"))
    files = set()
    for folder in ["data/ChimpACT_release_v1", "data/PanAf500", "data/PanAf500_chimp", "data_audit", "dataset_harmonisation"]:
        files.update(p for p in (ROOT / folder).rglob("*") if p.is_file())
    print(f"Fingerprinting {len(files):,} protected existing files...", flush=True)
    def one(p):
        st = p.stat()
        return p.relative_to(ROOT).as_posix(), dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha256(p))
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = dict(pool.map(one, sorted(files)))
    dump(baseline, result)
    return result


def check_protected(before):
    print("Rechecking protected existing files...", flush=True)
    def one(item):
        name, old = item
        p = ROOT / name
        current = dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, sha256=sha256(p)) if p.is_file() else None
        return dict(path=name, sha256_before=old["sha256"], sha256_after=current["sha256"] if current else "",
                    size_before=old["size"], size_after=current["size"] if current else "",
                    unchanged=current == old)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, before.items()))
    table(DATA / "protected_input_integrity.csv", rows)
    changed = [r["path"] for r in rows if not r["unchanged"]]
    if changed:
        raise RuntimeError(f"Protected source changes detected: {changed}")
    return len(rows)


class DriveForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.params = {}
        self.inside = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action = attrs.get("action")
            self.inside = True
        if self.inside and tag == "input" and attrs.get("type") == "hidden":
            self.params[attrs["name"]] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.inside = False


def drive_response(s, file_id, offset=0):
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    for _ in range(3):
        r = s.get(url, headers=headers, stream=True, timeout=(30, 90))
        r.raise_for_status()
        if "text/html" not in r.headers.get("Content-Type", ""):
            return r
        html = r.text
        r.close()
        form = DriveForm()
        form.feed(html)
        if not form.action or form.params.get("id") != file_id:
            raise RuntimeError("Google Drive did not supply a download confirmation form; possible quota/access restriction")
        if urlsplit(form.action).hostname != "drive.usercontent.google.com":
            raise RuntimeError("Unexpected Google Drive confirmation host")
        url = form.action + "?" + urlencode(form.params)
    raise RuntimeError("Google Drive confirmation loop")


def download_archive(filename, file_id):
    target = DATA / "downloads" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    info_path = target.with_name(target.name + ".download.json")
    if target.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if target.stat().st_size == info["downloaded_size"] and sha256(target) == info["sha256"]:
            print(f"Verified existing archive: {filename}", flush=True)
            return info
    if target.exists():
        raise RuntimeError(f"Existing archive without matching integrity record: {target}")
    part = target.with_name(target.name + ".part")
    s = session()
    for attempt in range(5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            with drive_response(s, file_id, offset) as response:
                content_range = response.headers.get("Content-Range", "")
                if offset and (response.status_code != 206 or not content_range.startswith(f"bytes {offset}-")):
                    raise RuntimeError("Server did not honour the resume byte range; partial file preserved")
                expected = int(content_range.rsplit("/", 1)[1]) if content_range else (
                    int(response.headers["Content-Length"]) if response.headers.get("Content-Length") else None)
                disposition = response.headers.get("Content-Disposition", "")
                if filename not in disposition:
                    raise RuntimeError(f"Unexpected download filename: {disposition}")
                print(f"Downloading {filename}: offset={offset:,}, expected={expected}", flush=True)
                last = time.monotonic()
                with part.open("ab" if offset else "wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            stream.write(block)
                        if time.monotonic() - last > 20:
                            print(f"  {filename}: {stream.tell():,} bytes", flush=True)
                            last = time.monotonic()
                size = part.stat().st_size
                if expected is None or size != expected:
                    raise RuntimeError(f"Cannot confirm download completeness: expected {expected}, received {size}")
                info = dict(source_url=f"https://drive.google.com/file/d/{file_id}/view", google_drive_file_id=file_id,
                            archive_filename=filename, downloaded_size=size, expected_size=expected, sha256=sha256(part),
                            downloaded_at_utc=now(), method="requests_stream_confirmation_form_http_range",
                            dependencies_installed="none", extraction_status="pending", number_extracted_files=0)
                part.rename(target)
                dump(info_path, info)
                return info
        except (requests.RequestException, OSError, RuntimeError) as exc:
            print(f"Download attempt {attempt + 1} failed for {filename}: {exc}", flush=True)
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 16))


def member_path(name, archive):
    """Strip only the documented dataset wrapper; preserve every source leaf name."""
    if "\\" in name:
        raise ValueError(f"Backslash archive path rejected: {name}")
    parts = list(PurePosixPath(name).parts)
    if any(p in {"..", "/"} or ":" in p for p in parts):
        raise ValueError(f"Unsafe archive path: {name}")
    if parts[:2] == ["data", "chimpbehave"]:
        parts = parts[2:]
    elif parts[:1] == ["chimpbehave"]:
        parts = parts[1:]
    if not parts:
        return None
    allowed = {"bboxes"} if archive == "bboxes.tar.xz" else {"original", "labels.csv", "miniclips", "bboxes"}
    if parts[0] not in allowed:
        raise ValueError(f"Unexpected archive layout (inspect before extraction): {name}")
    for p in parts:
        if p.endswith((".", " ")) or any(c in p for c in '<>"|?*') or any(ord(c) < 32 for c in p):
            raise ValueError(f"Unsafe Windows filename: {name}")
    return Path(*parts)


def extract_archive(info):
    filename = info["archive_filename"]
    archive = DATA / "downloads" / filename
    rows = []
    skipped_links = []
    official_bbox_hashes = {}
    bbox_manifest = DATA / "bboxes.tar.xz.extracted_files.csv"
    if bbox_manifest.exists():
        with bbox_manifest.open(encoding="utf-8", newline="") as stream:
            official_bbox_hashes = {r["source_path"]: r["sha256"] for r in csv.DictReader(stream)}
    with tarfile.open(archive, "r:*") as tar:
        members = tar.getmembers()
        seen = set()
        for member in members:
            rel = member_path(member.name, filename)
            if not (member.isfile() or member.isdir()):
                # Main archive contains the publisher's unusable absolute Linux bbox
                # symlinks. Never create/follow them. Accept only when the separately
                # published bbox archive has already supplied that exact source file.
                target = DATA / rel if rel else DATA
                safe_bbox_reference = (filename == "chimpbehave.tar" and member.issym()
                    and rel is not None and rel.parent == Path("bboxes")
                    and rel.name.endswith("_bboxes.json")
                    and PurePosixPath(member.linkname).name == rel.name
                    and target.is_file() and not target.is_symlink()
                    and official_bbox_hashes.get(target.relative_to(ROOT).as_posix()) == sha256(target))
                if not safe_bbox_reference:
                    raise ValueError(f"Links/devices/special members rejected: {member.name}")
                skipped_links.append(dict(archive_member=member.name, original_link_target=member.linkname,
                    status="not_materialised_external_symlink_official_bbox_archive_used", source_path=target.relative_to(ROOT).as_posix()))
            if member.isfile():
                key = str(rel).casefold()
                if key in seen:
                    raise ValueError(f"Duplicate/case-colliding archive path: {member.name}")
                seen.add(key)
        print(f"Extracting {filename}: {len(seen)} regular files", flush=True)
        for member in members:
            if member.issym():
                continue
            rel = member_path(member.name, filename)
            if rel is None:
                continue
            target = DATA / rel
            if not target.resolve().is_relative_to(DATA.resolve()):
                raise ValueError("Archive escaped destination")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.is_symlink():
                raise ValueError(f"Existing destination symlink rejected: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            with source:
                if target.exists():
                    source_hash = hashlib.file_digest(source, "sha256").hexdigest()
                    if target.stat().st_size != member.size or sha256(target) != source_hash:
                        raise ValueError(f"Existing extracted source differs; refusing overwrite: {target}")
                else:
                    with target.open("xb") as dest:
                        shutil.copyfileobj(source, dest, length=1024 * 1024)
            if target.stat().st_size != member.size:
                raise ValueError(f"Extraction length mismatch: {target}")
            rows.append(dict(archive_filename=filename, archive_member=member.name,
                             source_path=target.relative_to(ROOT).as_posix(), size=member.size, sha256=sha256(target)))
    table(DATA / f"{filename}.extracted_files.csv", rows)
    if skipped_links:
        table(DATA / f"{filename}.unmaterialized_links.csv", skipped_links)
        info["unmaterialized_external_bbox_links"] = len(skipped_links)
    info.update(extraction_status="extracted_verified", number_extracted_files=len(rows))
    dump(archive.with_name(archive.name + ".download.json"), info)
    return info


def metadata():
    s = session()
    existing = META / "source_info.json"
    prior = json.loads(existing.read_text(encoding="utf-8")) if existing.exists() else None
    if prior:
        commit = prior["repository_commit"]
    else:
        r = s.get(API + "/commits/main", timeout=30)
        r.raise_for_status()
        commit = r.json()["sha"]
    r = s.get(API + f"/git/trees/{commit}?recursive=1", timeout=30)
    r.raise_for_status()
    tree = r.json()
    if tree.get("truncated"):
        raise RuntimeError("Incomplete repository tree")
    entries = [e for e in tree["tree"] if e["type"] == "blob" and (
        e["path"].startswith("cross_validation_annotations/") or e["path"] in
        {"README.md", "LICENSE", "tools/chimpbehave_extract_miniclips.py"})]
    def fetch(entry):
        name = entry["path"]
        target = META / name
        url = f"https://raw.githubusercontent.com/MitchFuchs/ChimpBehave/{commit}/{name}"
        def git_hash(data):
            return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if target.exists():
            data = target.read_bytes()
            if git_hash(data) != entry["sha"]:
                raise RuntimeError(f"Existing official metadata differs: {target}")
        else:
            response = session().get(url, timeout=60)
            response.raise_for_status()
            data = response.content
            if len(data) != entry["size"] or git_hash(data) != entry["sha"]:
                raise RuntimeError(f"Git blob verification failed: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return dict(path=name, source_url=url, git_blob_sha=entry["sha"], sha256=hashlib.sha256(data).hexdigest(), size=len(data))
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, entries))
    info = dict(repository=REPO, repository_commit=commit, obtained_at_utc=prior["obtained_at_utc"] if prior else now(),
        files=files, dependencies_installed=[], miniclip_script_executed=False,
        layout_discrepancy="None in README; miniclips are generated later, not required for acquisition. Cross-validation directory also contains PanAf comparison metadata, retained as metadata only.",
        dataset_license="Not explicitly established by README; repository MIT LICENSE is not assumed to license the separately hosted dataset.")
    dump(existing, info)
    print(f"Official metadata: {len(files)} files, commit {commit}", flush=True)
    return info


def inspect_bbox(path, width=None, height=None):
    result = dict(path=path.relative_to(DATA).as_posix(), status="valid", frames=0, boxes=0,
                  track_ids=[], max_boxes_per_frame=0, out_of_bounds=0, issues=[])
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, list) or not document:
            raise ValueError("Expected nonempty frame list")
        ids = set()
        frame_ids = []
        for frame in document:
            frame_ids.append(frame["frame_id"])
            boxes = [box for group in frame["track_bboxes"] for box in group]
            result["max_boxes_per_frame"] = max(result["max_boxes_per_frame"], len(boxes))
            for box in boxes:
                if len(box) != 6 or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in box):
                    raise ValueError("Expected six finite numbers per track row")
                track, x1, y1, x2, y2, extra = box
                if x2 < x1 or y2 < y1:
                    raise ValueError("Inverted XYXY coordinates")
                if width and height and (x1 < 0 or y1 < 0 or x2 > width or y2 > height):
                    result["out_of_bounds"] += 1
                ids.add(track)
                result["boxes"] += 1
        if frame_ids != list(range(len(document))):
            result["issues"].append("frame_ids_not_contiguous_zero_based")
        result.update(frames=len(document), track_ids=sorted(ids))
    except (ValueError, KeyError, TypeError) as exc:
        result.update(status="malformed_or_empty", issues=[str(exc)])
    return result


def inspect_video(path, full_decode=True):
    import cv2
    result = dict(filename=path.name, size=path.stat().st_size, source_video_path=path.relative_to(ROOT).as_posix(),
                  frame_count=0, fps=0, width=0, height=0, duration=0, decoded_frames=0, video_status="valid")
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    else:
        cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not result["size"]:
            result["video_status"] = "unreadable_or_empty"
            return result
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        result.update(frame_count=n, fps=fps, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), duration=n / fps if fps > 0 else 0)
        if n <= 0 or fps <= 0:
            result["video_status"] = "invalid_metadata"
        elif full_decode:
            while cap.grab():
                result["decoded_frames"] += 1
            if result["decoded_frames"] != n:
                result["video_status"] = "decode_frame_count_mismatch"
        else:
            for index in sorted({0, n // 2, n - 1}):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    result["video_status"] = "sample_decode_failure"
                    break
            result["decoded_frames"] = "sampled_first_middle_last"
    finally:
        cap.release()
    return result


def inspect_folds(videos, labels, miniclip_names):
    membership = defaultdict(list)
    rows = []
    problems = []
    for path in sorted((META / "cross_validation_annotations/chimpbehave").glob("*.txt")):
        class_counts = Counter()
        originals = set()
        missing = []
        invalid = []
        seen = Counter()
        path_prefixes = Counter()
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                source_name, class_id = line.rsplit(maxsplit=1)
                # OOD lists retain the publisher's ../cropped_chimpBehave/
                # prefix. Resolve only for local existence checks; never rewrite
                # official text files, membership, class IDs, or filenames.
                name = PurePosixPath(source_name).name
                path_prefixes[str(PurePosixPath(source_name).parent)] += 1
                class_id = int(class_id)
                match = re.fullmatch(r"(.+)_(sitting|standing|walking|hanging|climbing_up|climbing_down|running)_clip_(\d+)_(\d+)\.mp4", name)
                if not match:
                    raise ValueError("Unexpected official miniclip naming format")
                original = match[1] + ".mp4"
                label_values = {(r["class"], int(r["class_id"])) for r in labels.get(original, [])}
                if (match[2], class_id) not in label_values:
                    invalid.append(dict(line=line_number, original=original, text=line))
                if name not in miniclip_names:
                    missing.append(name)
                originals.add(original)
                class_counts[class_id] += 1
                seen[name] += 1
            except (ValueError, TypeError) as exc:
                problems.append(dict(file=path.name, line=line_number, problem=str(exc)))
        for original in originals:
            membership[original].append(path.stem)
        rows.append(dict(annotation_file=path.relative_to(META).as_posix(), rows=sum(class_counts.values()),
                         unique_original_sequences=len(originals), class_counts=dict(class_counts),
                         missing_miniclip_files=missing, label_disagreements=invalid,
                         source_path_prefix_counts=dict(path_prefixes),
                         path_resolution="unchanged_source_paths_joined_by_preserved_basename_to_local_miniclips",
                         duplicate_miniclip_entries={k:v for k,v in seen.items() if v > 1},
                         references_missing_originals=sorted(originals - set(videos))))
    return membership, rows, problems


def verified_video_cache(path):
    """Reuse prior decode evidence only when every corresponding video hash matches."""
    with (DATA / "source_file_fingerprints.csv").open(encoding="utf-8", newline="") as stream:
        expected = {r["path"]: r for r in csv.DictReader(stream)}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    def validate(row):
        video = ROOT / row["source_video_path"]
        record = expected[row["source_video_path"]]
        if video.stat().st_size != int(record["size"]) or sha256(video) != record["sha256"]:
            raise RuntimeError(f"Video changed since decoding: {video}")
        for key in ["frame_count", "width", "height", "size"]:
            row[key] = int(row[key])
        for key in ["fps", "duration"]:
            row[key] = float(row[key])
        if row["decoded_frames"].isdigit():
            row["decoded_frames"] = int(row["decoded_frames"])
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(validate, rows))
    print(f"Reused {len(result)} decode records after checking every source SHA256", flush=True)
    return result


def verify(refresh=False):
    inventory_path = OUT / "chimpbehave_inventory.csv"
    report_path = OUT / "CHIMPBEHAVE_ACQUISITION_REPORT.md"
    if (inventory_path.exists() or report_path.exists()) and not refresh:
        raise RuntimeError("Acquisition outputs already exist; refusing silent overwrite")
    if refresh:
        protected = snapshot()
        for path in [inventory_path, report_path]:
            if path.relative_to(ROOT).as_posix() in protected:
                raise RuntimeError("Refusing refresh of a pre-existing protected report")
    archive_records = [json.loads((DATA / "downloads" / (name + ".download.json")).read_text(encoding="utf-8")) for name, _ in ARCHIVES]
    table(DATA / "download_manifest.csv", archive_records)
    label_file = DATA / "labels.csv"
    with label_file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields != ["new_filename_with_ext", "class", "class_id"]:
            raise ValueError(f"Unexpected labels.csv schema: {fields}")
        raw_labels = list(reader)
    labels = defaultdict(list)
    for row in raw_labels:
        labels[row["new_filename_with_ext"]].append(row)
    videos = sorted((DATA / "original").rglob("*.mp4"))
    video_names = {p.name for p in videos}
    mini = sorted((DATA / "miniclips").rglob("*.mp4"))
    bbox_paths = sorted((DATA / "bboxes").glob("*.json"))
    bbox_all = sorted((DATA / "bboxes").rglob("*.json"))
    bbox_names = {p.name for p in bbox_paths}
    missing_bbox = sorted(n for n in video_names if Path(n).stem + "_bboxes.json" not in bbox_names)
    orphan_bbox = sorted(p.name for p in bbox_paths if p.name.removesuffix("_bboxes.json") + ".mp4" not in video_names)
    print(f"Validating {len(videos)} original videos (full sequential decode) and {len(mini)} supplied miniclips (bounded decode)...", flush=True)
    if refresh and (DATA / "original_video_verification.csv").exists():
        metadata_records = verified_video_cache(DATA / "original_video_verification.csv")
    else:
        metadata_records = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, result in enumerate(pool.map(inspect_video, videos), 1):
                metadata_records.append(result)
                if index % 100 == 0:
                    print(f"  originals decoded: {index}/{len(videos)}", flush=True)
    video_by_name = {r["filename"]: r for r in metadata_records}
    if refresh and (DATA / "supplied_miniclip_verification.csv").exists():
        mini_records = verified_video_cache(DATA / "supplied_miniclip_verification.csv")
    else:
        mini_records = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, result in enumerate(pool.map(lambda p: inspect_video(p, full_decode=False), mini), 1):
                mini_records.append(result)
                if index % 1000 == 0:
                    print(f"  supplied miniclips sampled: {index}/{len(mini)}", flush=True)
    bbox_results = []
    for path in bbox_all:
        video_name = path.name.removesuffix("_bboxes.json") + ".mp4"
        vm = video_by_name.get(video_name, {})
        result = inspect_bbox(path, vm.get("width"), vm.get("height"))
        result["active_sequence_annotation"] = path.parent == DATA / "bboxes"
        if vm and result["frames"] != vm["frame_count"]:
            result["issues"].append("bbox_video_frame_count_mismatch")
        bbox_results.append(result)
    memberships, folds, fold_errors = inspect_folds(video_names, labels, {p.name for p in mini})
    inventory = []
    class_counts = Counter()
    for video in metadata_records:
        name = video["filename"]
        unique_labels = sorted({(r["class"], int(r["class_id"])) for r in labels.get(name, [])})
        notes = []
        if len(labels[name]) > 1:
            notes.append(f"{len(labels[name])} source label rows; duplicates retained in raw CSV")
        if len(unique_labels) != 1:
            notes.append("missing_or_conflicting_sequence_label")
        bbox = DATA / "bboxes" / (Path(name).stem + "_bboxes.json")
        if not bbox.exists():
            notes.append("missing_bbox")
        action, action_id = unique_labels[0] if len(unique_labels) == 1 else ("", "")
        if action:
            class_counts[(action, action_id)] += 1
        inventory.append(dict(dataset="ChimpBehave", video_id=Path(name).stem,
            source_video_path=video["source_video_path"], bbox_annotation_path=bbox.relative_to(ROOT).as_posix() if bbox.exists() else "",
            original_action=action, original_action_id=action_id, duration=video["duration"], fps=video["fps"],
            frame_count=video["frame_count"], width=video["width"], height=video["height"],
            official_split_or_fold=json.dumps(memberships.get(name, [])), source_status=video["video_status"], notes="; ".join(notes)))
    duplicate_labels = {k:len(v) for k,v in labels.items() if len(v) > 1}
    duplicate_video_names = {k:v for k,v in Counter(p.name.casefold() for p in videos).items() if v > 1}
    duplicate_mini_names = {k:v for k,v in Counter(p.name.casefold() for p in mini).items() if v > 1}
    duplicates_all = {k:v for k,v in Counter(p.name.casefold() for p in videos + mini + bbox_all).items() if v > 1}
    source_files = sorted(set(videos + mini + bbox_all + [label_file] + [p for p in META.rglob("*")
        if p.is_file() and p.name != "protected_inputs_before.json"]))
    print(f"Hashing {len(source_files)} extracted/official source files...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        fingerprints = list(pool.map(lambda p: dict(path=p.relative_to(ROOT).as_posix(), size=p.stat().st_size,
            sha256=sha256(p)), source_files))
    table(DATA / "source_file_fingerprints.csv", fingerprints)
    table(inventory_path, inventory)
    table(DATA / "original_video_verification.csv", metadata_records)
    table(DATA / "supplied_miniclip_verification.csv", mini_records)
    dump(DATA / "bbox_schema_validation.json", bbox_results)
    dump(DATA / "official_fold_validation.json", dict(files=folds, parse_errors=fold_errors))
    info = json.loads((META / "source_info.json").read_text(encoding="utf-8"))
    info["actual_packaging_discrepancies"] = ["Main archive supplies miniclips already; README says they will be generated later. None generated in this task.",
        "Main archive contains 1,021 absolute Linux bbox symlinks to the author's machine. These were never followed or created. Real matching JSON bytes come exclusively from the official separate bbox archive; original link targets are recorded separately and remain in the retained tar.",
        "labels.csv uses climbing_up/climbing_down, whereas README example headings use spaces.",
        "labels.csv contains two duplicate sequence rows; preserved unchanged.",
        "BBox archive includes one notebook-checkpoint JSON, preserved as ancillary source, not a separate sequence."]
    info["actual_packaging_discrepancies"].append("Official OOD text files use ../cropped_chimpBehave/ path prefixes. Those paths are preserved unchanged; existence and parent-sequence joins use the exact basename against the supplied local miniclips directory.")
    dump(META / "source_info.json", info)
    # Update only the generated source-info fingerprint, never native sources.
    for row in fingerprints:
        if row["path"] == (META / "source_info.json").relative_to(ROOT).as_posix():
            row.update(size=(META / "source_info.json").stat().st_size, sha256=sha256(META / "source_info.json"))
    table(DATA / "source_file_fingerprints.csv", fingerprints)
    protected_count = check_protected(snapshot())
    active_bbox = [r for r in bbox_results if r["active_sequence_annotation"]]
    malformed = [r["path"] for r in bbox_results if r["status"] != "valid"]
    summary = dict(created_at_utc=now(), repository_commit=info["repository_commit"], original_videos=len(videos),
        supplied_miniclips=len(mini), miniclips_generated=0, primary_bbox_json_files=len(bbox_paths), all_bbox_json_files=len(bbox_all),
        raw_label_rows=len(raw_labels), unique_label_sequences=len(labels), unique_behavior_classes=len(class_counts),
        exact_behaviors=[dict(original_action=a, original_action_id=i, original_sequence_count=c,
            raw_label_row_count=sum(1 for r in raw_labels if r["class"] == a)) for (a,i),c in sorted(class_counts.items(), key=lambda item:item[0][1])],
        total_duration_seconds=sum(v["duration"] for v in metadata_records), total_original_frames=sum(v["frame_count"] for v in metadata_records),
        total_decoded_original_frames=sum(v["decoded_frames"] for v in metadata_records),
        fps_distribution=dict(Counter(str(v["fps"]) for v in metadata_records)),
        resolution_distribution=dict(Counter(f"{v['width']}x{v['height']}" for v in metadata_records)),
        missing_bbox_videos=missing_bbox, unmatched_primary_bbox=orphan_bbox,
        labels_without_video=sorted(set(labels)-video_names), videos_without_label=sorted(video_names-set(labels)),
        duplicate_label_rows=duplicate_labels, duplicate_original_filenames=duplicate_video_names,
        duplicate_miniclip_filenames=duplicate_mini_names, repeated_basenames_all_video_json_sources=duplicates_all,
        malformed_bbox_files=malformed, bbox_validation_issues=[r for r in bbox_results if r["issues"]],
        bbox_frames=sum(r["frames"] for r in active_bbox), bbox_instances=sum(r["boxes"] for r in active_bbox),
        max_annotated_boxes_per_frame=max(r["max_boxes_per_frame"] for r in active_bbox),
        track_ids_observed=sorted({i for r in active_bbox for i in r["track_ids"]}),
        out_of_bounds_boxes=sum(r["out_of_bounds"] for r in active_bbox),
        corrupt_or_empty_original_videos=[r["filename"] for r in metadata_records if r["video_status"] != "valid"],
        failed_supplied_miniclip_samples=[r["filename"] for r in mini_records if r["video_status"] != "valid"],
        official_chimp_fold_files=len(folds), official_metadata_files=len(info["files"]),
        official_fold_parse_errors=fold_errors, official_fold_missing_clip_references=sum(len(r["missing_miniclip_files"]) for r in folds),
        official_fold_label_disagreements=sum(len(r["label_disagreements"]) for r in folds),
        extracted_and_official_source_bytes=sum(r["size"] for r in fingerprints), retained_archive_bytes=sum(r["downloaded_size"] for r in archive_records),
        protected_existing_files=protected_count, protected_existing_files_unchanged=True,
        mappings_applied=False, training_performed=False, splits_changed=False,
        inventory_path=str(inventory_path), report_path=str(report_path))
    dump(DATA / "acquisition_validation.json", summary)
    write_report(summary, folds, info, archive_records)
    print(json.dumps(summary, indent=2), flush=True)


def write_report(s, folds, info, archives):
    rows = ["# ChimpBehave acquisition and schema report", "", f"Created: {s['created_at_utc']}", "",
        "## Sources and preservation", "",
        f"Official repository: {REPO}. Pinned commit: `{info['repository_commit']}`. README, LICENSE, official extraction tool, and all cross-validation metadata were copied byte-for-byte and verified against Git blob hashes. The tool was inspected, never executed. No dependency was installed; requests handles the Drive confirmation form, streamed transfer, HTTP byte-range resume, retries and exponential backoff.", "",
        "Citation supplied by README: Fuchs, M., Genty, E., Bangerter, A., Zuberbuehler, K., and Cotofrei, P. (2024). From Forest to Zoo: Great Ape Behavior Recognition with ChimpBehave. arXiv:2405.20025. Exact citation/BibTeX is preserved in official_metadata/README.md.", "",
        "The repository has an MIT software licence. The README does not explicitly assign a licence to the separately hosted videos/annotations. Dataset redistribution permission remains unverified; do not treat the code licence as a dataset licence.", "",
        f"All {s['protected_existing_files']:,} pre-existing files under ChimpACT, PanAf500, its chimp derivative, data_audit, and existing dataset_harmonisation outputs have unchanged hashes, sizes, and modification times. No two-dataset report was overwritten. No labels harmonised, folds changed, sources cleaned, classes renamed, clips generated, or models trained.", "",
        "## Archive provenance", "", "| Archive | Drive source | Bytes | SHA256 | Extracted files |", "|---|---|---:|---|---:|"]
    for a in archives:
        rows.append(f"| {a['archive_filename']} | [official download]({a['source_url']}) | {a['downloaded_size']:,} | `{a['sha256']}` | {a['number_extracted_files']:,} |")
    rows += ["", "Archives remain in data/chimpbehave/downloads for provenance/resuming; they have not been deleted. download_manifest.csv records transfers/extraction. Archive-member manifests and source_file_fingerprints.csv record extracted byte hashes. chimpbehave.tar.unmaterialized_links.csv records external Linux bbox links; only the separate official bbox archive provides local bbox bytes. Integrity is local and against HTTP sizes/Git blobs, not an unpublished publisher checksum.", "",
        "## Packaging discrepancies", ""] + [f"- {x}" for x in info["actual_packaging_discrepancies"]]
    rows += ["", "## Inventory", "", f"- Original sequence MP4s: {s['original_videos']:,}.",
        f"- Supplied miniclips: {s['supplied_miniclips']:,}; generated here: 0.",
        f"- Original duration: {s['total_duration_seconds']:,.3f} seconds ({s['total_duration_seconds']/3600:.4f} hours). Miniclip duration is not added, since these reuse sequence content.",
        f"- Original frames: {s['total_original_frames']:,}; fully sequentially decoded: {s['total_decoded_original_frames']:,}.",
        f"- Active sequence bbox JSONs: {s['primary_bbox_json_files']:,}; all JSONs including checkpoint: {s['all_bbox_json_files']:,}.",
        f"- labels.csv: {s['raw_label_rows']:,} rows, {s['unique_label_sequences']:,} unique sequence filenames.",
        f"- Extracted/official source size: {s['extracted_and_official_source_bytes']:,} bytes; retained archive size: {s['retained_archive_bytes']:,} bytes. Sum: {s['extracted_and_official_source_bytes']+s['retained_archive_bytes']:,} bytes. Generated audit records are additional small overhead.",
        f"- FPS distribution (sequence counts): `{json.dumps(s['fps_distribution'])}`.",
        f"- Resolutions (sequence counts): `{json.dumps(s['resolution_distribution'])}`.", "",
        "## Exact native taxonomy", "", "| Original class_id | Exact labels.csv class | Unique original sequences | Raw CSV rows |", "|---:|---|---:|---:|"]
    rows += [f"| {r['original_action_id']} | {r['original_action']} | {r['original_sequence_count']} | {r['raw_label_row_count']} |" for r in s["exact_behaviors"]]
    rows += ["", "Counts are sequence counts, not frame/instance counts. The inventory has one row per original sequence; identical duplicate CSV rows are flagged without altering the original CSV or choosing between conflicting actions. No harmonised class column exists.", "",
        "ChimpBehave appears to use the same seven locomotion/posture label names as seven PanAf500 labels: sitting, standing, walking, hanging, climbing_up, climbing_down, running. This is a lexical observation only, not verified operational equivalence. PanAf500 additionally has sitting_on_back and camera_interaction. No cross-dataset mapping was applied.", "",
        "## Native annotation schema", "",
        "labels.csv is comma-separated UTF-8 with header `new_filename_with_ext,class,class_id`. The filename including .mp4 is the exact original-sequence join key. There is one categorical action and explicit numeric class ID per source row, assigned to the entire sequence. It is not per-frame or per-individual behaviour annotation. The two repeated rows have identical labels, not simultaneous actions.", "",
        "Each primary JSON is named `<original video stem>_bboxes.json`. Root is a list of frame records, each with `frame_id` and `track_bboxes`. Local frame IDs are contiguous zero-based `0..N-1`. `track_bboxes` has one outer group; each track row has six numeric values: `[track_id, x1, y1, x2, y2, extra_value]`. The official extraction tool uses columns 1..4 as pixel XYXY corners and column 0 as local individual/track ID. Coordinates are floating-point pixel coordinates, not XYWH or normalised fractions. The sixth value looks score-like but its semantics are not documented in the reviewed source; it is not a behaviour ID.", "",
        f"Observed {s['bbox_frames']:,} primary JSON frames and {s['bbox_instances']:,} box rows. Maximum annotated boxes per frame: {s['max_annotated_boxes_per_frame']}; observed track IDs: {s['track_ids_observed']}. Thus annotations describe one focal track, not exhaustive multi-chimp instance labelling. Other chimps may be visible but cannot be inferred from these labels. No global biological identity field is supplied. Filename name/session prefixes must not be promoted to verified cross-video identities.", "",
        "The official tool selects track ID 0 and attaches the sequence action when making 20-frame cropped miniclips. Behaviour-to-bbox linkage is therefore sequence-level action plus local focal-track boxes, not an independently labelled action for every visible chimp. There is no species column, no per-instance action list, and no multi-label representation in the inspected native files. Original source-recording frame ranges suggested by names are not substituted for local video-frame indices.", "",
        f"Boxes outside original video bounds: {s['out_of_bounds_boxes']}. They are flagged only, never clipped or edited.", "",
        "## Official cross-validation metadata", "",
        f"Preserved {s['official_metadata_files']} official repository files, including {s['official_chimp_fold_files']} ChimpBehave annotation text files. There are CB_train_cv1..5 and CB_test_cv1..5 files, matching head_cls_balanced variants, and CB_OOD_all_cls / CB_OOD_head_cls. The neighbouring panaf directory is official comparison metadata only; it was not applied to this project's PanAf dataset.", "",
        "Each nonblank text line contains a supplied miniclip path/filename and integer class ID. OOD files use the author's ../cropped_chimpBehave/ prefix; those literal directories are not recreated. All source text is unchanged. Local existence checks resolve the exact preserved basename under miniclips/ and record original prefix counts in official_fold_validation.json. These are miniclip-level memberships, not one permanent train/validation/test designation for an original sequence. The inventory's JSON list preserves all official file memberships per parent sequence. No new fold was inferred or generated. There is no separately named validation partition in these files. Balanced/OOD alternatives are preserved but not activated.", "",
        "| ChimpBehave annotation file | Rows | Unique parent sequences | Missing supplied clips | Label disagreements |", "|---|---:|---:|---:|---:|"]
    rows += [f"| {Path(f['annotation_file']).name} | {f['rows']} | {f['unique_original_sequences']} | {len(f['missing_miniclip_files'])} | {len(f['label_disagreements'])} |" for f in folds]
    rows += ["", "## Missing, duplicate, malformed and ambiguous source records", ""]
    for title, key in [("Videos without bbox", "missing_bbox_videos"), ("Primary bbox files without video", "unmatched_primary_bbox"),
        ("Labels without video", "labels_without_video"), ("Videos without label", "videos_without_label"),
        ("Duplicate raw label keys", "duplicate_label_rows"), ("Duplicate original video filenames", "duplicate_original_filenames"),
        ("Duplicate supplied miniclip filenames", "duplicate_miniclip_filenames"), ("Malformed/empty bbox JSONs", "malformed_bbox_files"),
        ("Corrupt/empty or decode-failed originals", "corrupt_or_empty_original_videos"), ("Sample-decode-failed supplied miniclips", "failed_supplied_miniclip_samples"),
        ("Fold parsing errors", "official_fold_parse_errors")]:
        rows.append(f"- {title}: `{json.dumps(s[key])}`.")
    rows += [f"- Bbox structural/frame-count issue records: {len(s['bbox_validation_issues'])}; details in bbox_schema_validation.json.",
        f"- Missing supplied-miniclip references across official ChimpBehave lists: {s['official_fold_missing_clip_references']} (references, not unique clips).",
        f"- Official fold/native-label disagreements: {s['official_fold_label_disagreements']}. Details in official_fold_validation.json.", "",
        "Originals were fully decoded sequentially with OpenCV, comparing decoded count with container metadata. This detects unreadable/truncated streams but is not a semantic assessment of every frame or a publisher checksum. Supplied miniclips were checked only at first/middle/last frames; unobserved corruption remains possible. Native sources, including ancillary notebook checkpoints and duplicate CSV rows, were preserved without cleaning.", "",
        "## Readiness and next boundary", "",
        "Acquisition and schema evidence is available for later harmonisation, subject to review of reported source anomalies, dataset usage rights, focal-track limitations, official fold-reference coverage, and label-definition equivalence. Machine-readable checks are in acquisition_validation.json. Do not treat this as approval to harmonise, rebalance, change splits, or train. No full multi-dataset audit was run.", ""]
    (OUT / "CHIMPBEHAVE_ACQUISITION_REPORT.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquire", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--refresh-generated-reports", action="store_true", help="Explicitly refresh only this acquisition's generated reports, never pre-existing protected reports")
    args = parser.parse_args()
    before = snapshot()
    try:
        if args.acquire:
            metadata()
            downloads = []
            # The main tar references external author-machine bbox symlinks;
            # obtain actual bbox bytes from the official bbox archive first.
            for filename, file_id in reversed(ARCHIVES):
                downloads.append(download_archive(filename, file_id))
                table(DATA / "download_manifest.csv", downloads)
                downloads[-1] = extract_archive(downloads[-1])
                table(DATA / "download_manifest.csv", downloads)
        if args.verify:
            verify(refresh=args.refresh_generated_reports)
    finally:
        check_protected(before)


if __name__ == "__main__":
    main()
