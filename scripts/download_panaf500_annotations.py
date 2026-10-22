"""Download original PanAf500 annotations; never download or write video files.

Run: python scripts/download_panaf500_annotations.py --workers 4
Read-only network/local verification (reports only): add --verify-only

Resources are enumerated from the publisher's public directory tables, including
the train/validation/test links at the annotation root. No filenames are listed
in this source. Files are streamed to temporary .part files and published without
parsing/re-serialising their contents. Reports never modify annotation contents.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sys
import time
from urllib.parse import unquote, urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if __package__:
    from .download_panaf500 import DirectoryParser
else:
    from download_panaf500 import DirectoryParser


DATASET_URL = "https://data.bris.ac.uk/data/dataset/15d043cf87c2fc7648c0a94d3116a9b5"
ROOT_URL = "https://data.bris.ac.uk/datasets/1h73erszj3ckn2qjwm4sqmr2wt/PanAf500/annotations/"
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "PanAf500"
SPLITS = ("train", "validation", "test")
TIMEOUT = (15, 45)
FIELDS = ["split", "filename", "source_url", "download_status", "file_size",
          "expected_size", "matching_video_stem", "verification", "sha256",
          "attempts", "error", "checked_at_utc"]


@dataclass(frozen=True)
class AnnotationResource:
    split: str
    filename: str
    url: str
    size: int | None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def new_session():
    session = requests.Session()
    # Applies to listing requests and response headers. Body/size failures also
    # have an explicit retry loop below, with exponential backoff.
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "PanAf500-annotation-downloader/1.0",
                            "Accept-Encoding": "identity"})
    return session


def directory_entries(html, base_url):
    parser = DirectoryParser()
    parser.feed(html)
    base = urlsplit(base_url)
    entries = []
    for cells, links in parser.rows:
        for href in links:
            if href in {"..", "../"}:
                continue
            url = urljoin(base_url, href)
            parsed = urlsplit(url)
            path = parsed.path.rstrip("/")
            if ((parsed.scheme, parsed.netloc) != (base.scheme, base.netloc)
                    or path.rsplit("/", 1)[0] != base.path.rstrip("/")):
                raise ValueError(f"Link outside the annotation directory: {url}")
            name = unquote(path.rsplit("/", 1)[-1])
            if (not name or name[-1:] in {" ", "."}
                    or any(c in name for c in '/\\<>:"|?*')
                    or any(ord(c) < 32 for c in name)):
                raise ValueError(f"Unsafe filename (will not rename it): {name!r}")
            size_text = cells[-1] if cells else ""
            entries.append((name, url, int(size_text) if re.fullmatch(r"\d+", size_text) else None,
                            parsed.path.endswith("/")))
    return entries


def enumerate_resources(session):
    with session.get(ROOT_URL, timeout=TIMEOUT) as response:
        response.raise_for_status()
        root_html = response.text
    children = {name: url for name, url, _, is_dir in directory_entries(root_html, ROOT_URL) if is_dir}
    if set(children) != set(SPLITS):
        raise ValueError(f"Unexpected split directories: {sorted(children)}")
    resources, listing_hashes = [], {}
    for split in SPLITS:
        url = children[split]
        with session.get(url, timeout=TIMEOUT) as response:
            response.raise_for_status()
            html = response.text
        listing_hashes[split] = hashlib.sha256(html.encode("utf-8")).hexdigest()
        entries = directory_entries(html, url)
        for name, source, size, is_dir in entries:
            if is_dir or Path(name).suffix.lower() not in {".json", ".xml", ".jsonl", ".txt", ".csv"}:
                raise ValueError(f"Unexpected annotation resource, inspect before proceeding: {source}")
            resources.append(AnnotationResource(split, name, source, size))
        if not entries:
            raise ValueError(f"Empty resource listing for {split}")
        names = Counter(r.filename.casefold() for r in resources if r.split == split)
        if any(count > 1 for count in names.values()):
            raise ValueError(f"Duplicate filenames within {split}; refusing to overwrite resources")
    return resources, listing_hashes


def read_document(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def file_check(path, expected):
    if not path.is_file():
        return "missing"
    if path.stat().st_size == 0:
        return "empty_file"
    if expected is not None and path.stat().st_size != expected:
        return "size_mismatch"
    if path.suffix.lower() not in {".json", ".part"}:
        return "unsupported_format"
    try:
        data = read_document(path)
    except (ValueError, UnicodeError):
        return "malformed_json"
    if data is None or data == {} or data == []:
        return "empty_document"
    return "complete" if expected is not None else "size_unverified"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def fetch_one(resource, annotation_root, max_attempts=4):
    target = annotation_root / resource.split / resource.filename
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    row = dict(split=resource.split, filename=resource.filename, source_url=resource.url,
               download_status="pending", file_size=target.stat().st_size if target.is_file() else 0,
               expected_size=resource.size if resource.size is not None else "",
               matching_video_stem="", verification="pending", sha256="", attempts=0,
               error="", checked_at_utc=utc_now())
    if file_check(target, resource.size) == "complete":
        row.update(download_status="skipped_valid", verification="complete", sha256=digest(target))
        return row
    with new_session() as session:
        for attempt in range(max_attempts):
            row["attempts"] = attempt + 1
            try:
                # No Range is needed for these small JSON files: interrupted
                # partials restart, while all valid completed files are skipped.
                with session.get(resource.url, stream=True, timeout=TIMEOUT) as response:
                    response.raise_for_status()
                    if response.status_code != 200:
                        raise ValueError(f"Unexpected HTTP status {response.status_code}")
                    if response.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Unexpected compressed body; cannot compare byte sizes")
                    length = response.headers.get("Content-Length")
                    expected = resource.size if resource.size is not None else int(length) if length else None
                    if length and expected is not None and int(length) != expected:
                        raise ValueError("Response size disagrees with repository listing")
                    with part.open("wb") as stream:
                        for chunk in response.iter_content(chunk_size=65536):
                            if chunk:
                                stream.write(chunk)
                actual = part.stat().st_size
                if expected is not None and actual != expected:
                    raise ValueError(f"Incomplete body: expected {expected}, received {actual}")
                # Preserve exact publisher bytes even when the publisher file
                # is malformed; report it rather than repairing or dropping it.
                part.replace(target)
                check = file_check(target, expected)
                row.update(download_status="downloaded" if check == "complete" else "downloaded_invalid",
                           expected_size=expected if expected is not None else "",
                           verification=check, file_size=actual, sha256=digest(target), error="")
                break
            except (requests.RequestException, OSError, ValueError) as error:
                row.update(download_status="failed", error=str(error))
                if attempt + 1 == max_attempts:
                    break
                delay = min(2 ** attempt, 8)
                logging.warning("Retry %s/%s in %ss: %s", resource.split, resource.filename, delay, error)
                time.sleep(delay)
    row["file_size"] = target.stat().st_size if target.is_file() else 0
    row["verification"] = file_check(target, int(row["expected_size"]) if row["expected_size"] != "" else None)
    row["checked_at_utc"] = utc_now()
    return row


def write_manifest(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    replace_with_retry(temporary, path)


def replace_with_retry(source, destination):
    """Windows scanners/readers may briefly lock the report during replacement."""
    for attempt in range(6):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(min(0.1 * 2 ** attempt, 2))


def match_stem(path, video_stems):
    """Use the raw JSON video field if possible; filename is an explicit fallback."""
    try:
        data = read_document(path)
        if isinstance(data, dict) and isinstance(data.get("video"), str):
            stem = Path(data["video"]).stem
            return stem if stem in video_stems else ""
    except (OSError, ValueError, UnicodeError):
        pass
    return path.stem if path.stem in video_stems else ""


def inspect_documents(rows, dataset_root):
    """Read-only schema and coverage inspection; do not normalise any values."""
    videos = {p.stem for p in (dataset_root / "videos").glob("*.mp4")}
    species, behaviours, detection_keys, frame_keys, top_keys = Counter(), Counter(), Counter(), Counter(), Counter()
    species_files = defaultdict(set)
    schema_issues, samples, frame_summaries = [], [], []
    covered, no_video, empty_annotations = set(), [], []
    frames = detections = multi_ape_frames = no_detection_frames = 0
    max_apes = 0
    ape_ids, bbox_min, bbox_max = set(), float("inf"), float("-inf")
    for row in rows:
        path = dataset_root / "annotations" / row["split"] / row["filename"]
        name = f"{row['split']}/{row['filename']}"
        row["matching_video_stem"] = match_stem(path, videos)
        if row["matching_video_stem"] and path.is_file():
            covered.add(row["matching_video_stem"])
        elif not row["matching_video_stem"]:
            no_video.append(name)
        if row["verification"] != "complete":
            continue
        data = read_document(path)
        if not isinstance(data, dict) or not isinstance(data.get("video"), str) or not isinstance(data.get("annotations"), list):
            schema_issues.append({"file": name, "issue": "unexpected top-level schema"})
            continue
        top_keys.update(data.keys())
        if Path(data["video"]).stem != path.stem:
            schema_issues.append({"file": name, "issue": "video field differs from filename", "video": data["video"]})
        annotations = data["annotations"]
        if not annotations:
            empty_annotations.append(name)
        ids = []
        for frame in annotations:
            frames += 1
            if not isinstance(frame, dict) or type(frame.get("frame_id")) is not int or not isinstance(frame.get("detections"), list):
                schema_issues.append({"file": name, "issue": "unexpected frame schema"})
                continue
            frame_keys.update(frame.keys())
            ids.append(frame["frame_id"])
            instances = frame["detections"]
            max_apes = max(max_apes, len(instances))
            multi_ape_frames += len(instances) > 1
            no_detection_frames += not instances
            per_frame_ids = []
            for instance in instances:
                detections += 1
                if not isinstance(instance, dict):
                    schema_issues.append({"file": name, "frame": frame["frame_id"], "issue": "non-object detection"})
                    continue
                detection_keys.update(instance.keys())
                sp, behaviour, ape = instance.get("species"), instance.get("behaviour"), instance.get("ape_id")
                if not isinstance(sp, str) or not isinstance(behaviour, str) or type(ape) is not int:
                    schema_issues.append({"file": name, "frame": frame["frame_id"], "issue": "unexpected detection field type"})
                species[str(sp)] += 1
                behaviours[str(behaviour)] += 1
                species_files[str(sp)].add(name)
                if type(ape) is int:
                    ape_ids.add(ape)
                    per_frame_ids.append(ape)
                box = instance.get("bbox")
                numeric = isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in box)
                if not numeric:
                    schema_issues.append({"file": name, "frame": frame["frame_id"], "issue": "invalid bbox type"})
                else:
                    bbox_min, bbox_max = min(bbox_min, *box), max(bbox_max, *box)
                    if box[2] <= box[0] or box[3] <= box[1]:
                        schema_issues.append({"file": name, "frame": frame["frame_id"], "ape_id": ape, "issue": "non-positive XYXY bbox area", "bbox": box})
                # Record at least one example of every split/species plus a multi-ape frame.
                sample_key = (row["split"], sp)
                if not any((s["split"], s["detection"]["species"]) == sample_key for s in samples):
                    samples.append({"split": row["split"], "file": row["filename"], "frame_id": frame["frame_id"], "detection": instance})
            if len(per_frame_ids) != len(set(per_frame_ids)):
                schema_issues.append({"file": name, "frame": frame["frame_id"], "issue": "duplicate ape_id within frame"})
        frame_summaries.append({"file": name, "frames": len(ids), "first": ids[0] if ids else None,
                                "last": ids[-1] if ids else None,
                                "min": min(ids) if ids else None, "max": max(ids) if ids else None,
                                "contiguous": bool(ids) and ids == list(range(ids[0], ids[0] + len(ids))),
                                "duplicate_frame_ids": len(ids) != len(set(ids))})
    filename_counts = Counter(row["filename"] for row in rows)
    return dict(
        checked_at_utc=utc_now(), total_annotations=len(rows),
        listed_counts=dict(Counter(row["split"] for row in rows)),
        valid_counts=dict(Counter(row["split"] for row in rows if row["verification"] == "complete")),
        total_bytes=sum(int(row["file_size"]) for row in rows),
        statuses=dict(Counter(row["download_status"] for row in rows)),
        verification_counts=dict(Counter(row["verification"] for row in rows)),
        malformed_or_incomplete=[f"{r['split']}/{r['filename']}" for r in rows if r["verification"] != "complete"],
        empty_annotation_lists=empty_annotations,
        duplicate_filenames={name: count for name, count in filename_counts.items() if count > 1},
        case_colliding_filenames={name: count for name, count in Counter(r["filename"].casefold() for r in rows).items() if count > 1},
        local_video_count=len(videos), annotations_without_matching_videos=no_video,
        videos_without_matching_annotations=sorted(videos - covered),
        top_level_keys=dict(top_keys), frame_keys=dict(frame_keys), detection_keys=dict(detection_keys),
        frame_records=frames, detections=detections, frames_with_multiple_apes=multi_ape_frames,
        maximum_apes_in_one_frame=max_apes, frames_without_detections=no_detection_frames,
        species_detection_counts=dict(species), species_file_counts={s: len(v) for s, v in species_files.items()},
        behaviour_detection_counts=dict(behaviours), ape_id_values=sorted(ape_ids),
        bbox_coordinate_min=bbox_min if math.isfinite(bbox_min) else None,
        bbox_coordinate_max=bbox_max if math.isfinite(bbox_max) else None,
        frame_numbering=frame_summaries, raw_examples=samples, schema_issues=schema_issues,
        note="Original annotation and video bytes were not changed by this inspection. Counts of detections are not unique individuals.",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--verify-only", action="store_true", help="No file downloads; refresh inventory and validation reports only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    root = args.data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with new_session() as session:
        resources, hashes = enumerate_resources(session)
    logging.info("Repository annotation counts: %s", dict(Counter(r.split for r in resources)))
    video_stems = {p.stem for p in (root / "videos").glob("*.mp4")}
    rows = []
    for resource in resources:
        path = root / "annotations" / resource.split / resource.filename
        rows.append(dict(split=resource.split, filename=resource.filename, source_url=resource.url,
                         download_status="not_requested", file_size=path.stat().st_size if path.is_file() else 0,
                         expected_size=resource.size if resource.size is not None else "",
                         matching_video_stem=path.stem if path.stem in video_stems else "",
                         verification=file_check(path, resource.size), sha256="", attempts=0, error="", checked_at_utc=utc_now()))
    manifest = root / "annotation_download_manifest.csv"
    write_manifest(manifest, rows)
    if not args.verify_only:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(fetch_one, resource, root / "annotations"): i for i, resource in enumerate(resources)}
            for future in as_completed(futures):
                i = futures[future]
                rows[i] = future.result()
                rows[i]["matching_video_stem"] = match_stem(root / "annotations" / rows[i]["split"] / rows[i]["filename"], video_stems)
                write_manifest(manifest, rows)
                logging.info("%s/%s | %s | bytes=%s | %s | %s", rows[i]["split"], rows[i]["filename"],
                             rows[i]["download_status"], rows[i]["file_size"], rows[i]["verification"], rows[i]["error"])
    report = inspect_documents(rows, root)
    report.update(dataset_url=DATASET_URL, annotation_root_url=ROOT_URL, listing_sha256=hashes)
    for row in rows:
        path = root / "annotations" / row["split"] / row["filename"]
        if path.is_file() and not row["sha256"]:
            row["sha256"] = digest(path)
    write_manifest(manifest, rows)
    report_path = root / "annotation_validation.json"
    temporary = report_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    replace_with_retry(temporary, report_path)
    print(json.dumps({k: report[k] for k in ["listed_counts", "valid_counts", "total_annotations", "total_bytes", "verification_counts",
                                           "duplicate_filenames", "annotations_without_matching_videos", "videos_without_matching_annotations",
                                           "species_detection_counts", "species_file_counts", "behaviour_detection_counts"]}, indent=2))
    logging.info("Manifest: %s | Validation: %s", manifest, report_path)
    return int(bool(report["malformed_or_incomplete"] or report["empty_annotation_lists"] or report["annotations_without_matching_videos"]
                    or report["videos_without_matching_annotations"] or report["duplicate_filenames"]))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (requests.RequestException, OSError, ValueError) as error:
        logging.error("Annotation download stopped: %s", error)
        raise SystemExit(1)
