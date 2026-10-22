"""Enumerate Bristol's PanAf500 directory and download unchanged MP4 resources.

Test: python scripts/download_panaf500.py --limit 2
Full set (only after approving it): python scripts/download_panaf500.py --all --workers 4
Inventory/local checks only: python scripts/download_panaf500.py --verify-only

The catalogue page identifies this deposit, but its CKAN endpoints were unavailable
during inspection. The deposit's public, non-paginated HTML directory is usable:
each table row supplies an href, original filename, modification date, and bytes.
Only that directory's direct .mp4 children are selected; no filenames are embedded.
Uses requests (already a project dependency), plus Python's standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import format_datetime
from html.parser import HTMLParser
import hashlib
import json
import logging
from pathlib import Path
import re
import struct
import sys
from urllib.parse import unquote, urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DATASET_URL = "https://data.bris.ac.uk/data/dataset/d115304aa2d5c92655dc88dbdcca726d"
LISTING_URL = "https://data.bris.ac.uk/datasets/1h73erszj3ckn2qjwm4sqmr2wt/PanAf500/videos/"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "PanAf500"
TIMEOUT = (15, 60)
CHUNK_SIZE = 1024 * 1024
FIELDS = [
    "filename", "source_url", "expected_size", "downloaded_size", "partial_size",
    "status", "verification", "sha256", "error", "repository_modified",
    "listing_url", "checked_at_utc",
]


@dataclass(frozen=True)
class Resource:
    filename: str
    url: str
    size: int | None
    modified: str = ""


class DirectoryParser(HTMLParser):
    """Read table cells without depending on Bootstrap, line breaks, or link text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[list[str], list[str]]] = []
        self.cells: list[str] = []
        self.links: list[str] = []
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells, self.links = [], []
        elif tag == "td":
            self.cell = []
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.cells.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr":
            self.rows.append((self.cells, self.links))


def parse_resources(html: str, listing_url: str) -> list[Resource]:
    parser = DirectoryParser()
    parser.feed(html)
    base = urlsplit(listing_url)
    resources = []
    for cells, links in parser.rows:
        for href in links:
            url = urljoin(listing_url, href)
            parsed = urlsplit(url)
            if not parsed.path.lower().endswith(".mp4"):
                continue
            # Never crawl parent directories, external links, or nested datasets.
            if ((parsed.scheme, parsed.netloc) != (base.scheme, base.netloc)
                    or parsed.path.rsplit("/", 1)[0] != base.path.rstrip("/")):
                raise ValueError(f"Video link outside the requested directory: {url}")
            filename = unquote(parsed.path.rsplit("/", 1)[-1])
            if (not filename or filename[-1:] in {" ", "."}
                    or any(c in filename for c in '/\\<>:"|?*')
                    or any(ord(c) < 32 for c in filename)):
                raise ValueError(f"Filename cannot be preserved safely on Windows: {filename!r}")
            size_text = cells[-1] if cells else ""
            # Do not mistake human-readable rounded sizes for exact byte counts.
            size = int(size_text) if re.fullmatch(r"\d+", size_text) else None
            modified = cells[-2] if len(cells) >= 3 else ""
            resources.append(Resource(filename, url, size, modified))
    if not resources:
        raise ValueError("Directory contained no MP4 resources; refusing an empty inventory")
    return resources


def duplicate_names(resources: list[Resource]) -> list[str]:
    counts = Counter(r.filename.casefold() for r in resources)
    # Case-insensitive too: two distinct case variants collide on Windows.
    return sorted(name for name, count in counts.items() if count > 1)


def make_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.headers.update({"User-Agent": "PanAf500-project-downloader/1.0",
                            "Accept-Encoding": "identity"})
    return session


def mp4_problem(path: Path) -> str:
    """Check top-level ISO BMFF atom bounds without loading/rewriting video data.

    This detects HTML error pages and obvious truncation, not all codec corruption.
    A matching repository size is the primary completeness check.
    """
    size = path.stat().st_size
    if size == 0:
        return "zero_byte"
    found = set()
    offset = 0
    with path.open("rb") as stream:
        while offset < size:
            stream.seek(offset)
            header = stream.read(8)
            if len(header) != 8:
                return "incomplete_atom_header"
            length, kind = struct.unpack(">I4s", header)
            header_size = 8
            if length == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    return "incomplete_extended_atom"
                length = struct.unpack(">Q", extended)[0]
                header_size = 16
            elif length == 0:
                length = size - offset
            if length < header_size or offset + length > size:
                return "invalid_or_truncated_mp4_atom"
            found.add(kind)
            offset += length
    if not {b"ftyp", b"moov", b"mdat"}.issubset(found):
        return "missing_mp4_structure"
    return ""


def file_check(path: Path, expected_size: int | None) -> str:
    if not path.is_file():
        return "missing"
    if path.stat().st_size == 0:
        return "zero_byte"
    if expected_size is not None and path.stat().st_size != expected_size:
        return "size_mismatch"
    problem = mp4_problem(path)
    if problem:
        return problem
    return "complete" if expected_size is not None else "size_unverified"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(session, resource: Resource, directory: Path) -> tuple[str, str, int]:
    """Return status/hash/expected bytes; leave interrupted transfers as .part."""
    target = directory / resource.filename
    part = directory / (resource.filename + ".part")
    expected = resource.size
    if file_check(target, expected) == "complete":
        return "skipped_complete", sha256(target), expected
    # A transfer may have finished immediately before interruption/rename.
    if file_check(part, expected) == "complete":
        digest = sha256(part)
        part.replace(target)
        return "downloaded", digest, expected
    offset = part.stat().st_size if part.is_file() else 0
    if expected is None or offset >= expected:
        offset = 0
    headers = {}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        if resource.modified:
            try:
                modified = datetime.fromisoformat(resource.modified.replace("Z", "+00:00"))
                headers["If-Range"] = format_datetime(modified, usegmt=True)
            except ValueError:
                pass
    with session.get(resource.url, stream=True, timeout=TIMEOUT, headers=headers) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise ValueError("Server returned HTML instead of a video")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Unexpected compressed transfer; cannot verify byte ranges safely")
        length = response.headers.get("Content-Length")
        length = int(length) if length is not None else None
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                 response.headers.get("Content-Range", ""))
            if not match or not offset or int(match[1]) != offset:
                raise ValueError("Invalid Content-Range; refusing to append")
            end, total = int(match[2]), int(match[3])
            if end != total - 1 or (length is not None and length != total - offset):
                raise ValueError("Partial response does not cover the remaining bytes")
            if expected is not None and total != expected:
                raise ValueError("Content-Range disagrees with repository size")
            expected = total
        elif response.status_code == 200:
            offset = 0  # Server ignored Range or If-Range changed: restart the partial.
            if length is not None:
                if expected is not None and length != expected:
                    raise ValueError("Content-Length disagrees with repository size")
                expected = length
        else:
            raise ValueError(f"Unexpected HTTP status {response.status_code}")
        with part.open("ab" if offset else "wb") as stream:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    stream.write(chunk)
    check = file_check(part, expected)
    if check != "complete":
        raise ValueError(f"Transfer could not be verified: {check}")
    digest = sha256(part)
    part.replace(target)
    return "downloaded", digest, expected


def write_manifest(path: Path, rows: list[dict]):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def transfer(resource: Resource, directory: Path) -> dict:
    """Each worker owns its HTTP session; only the main thread writes the CSV."""
    logging.info("%s | URL=%s | expected=%s", resource.filename, resource.url, resource.size)
    try:
        with make_session() as session:
            status, digest, expected = download(session, resource, directory)
        return dict(status=status, sha256=digest, expected_size=expected)
    except (requests.RequestException, OSError, ValueError) as error:
        return dict(status="failed", error=str(error))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--limit", type=int, help="Download/check only the first N listed videos")
    mode.add_argument("--all", action="store_true", help="Explicitly authorize the entire listed set")
    mode.add_argument("--verify-only", action="store_true", help="Enumerate and check local files; no video downloads")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Dataset root; videos/ and download_manifest.csv are created here")
    parser.add_argument("--expected-count", type=int, default=500,
                        help="Safety check against an incomplete or changed repository listing")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1,
                        help="Concurrent video transfers (1-4; default 1)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    output = args.output_dir.resolve()
    videos = output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    manifest = output / "download_manifest.csv"
    with make_session() as session:
        logging.info("Enumerating %s", LISTING_URL)
        with session.get(LISTING_URL, timeout=TIMEOUT) as response:
            response.raise_for_status()
            listing = response.text
        resources = parse_resources(listing, LISTING_URL)
        duplicates = duplicate_names(resources)
        if duplicates:
            raise ValueError(f"Duplicate/case-colliding filenames; refusing downloads: {duplicates}")
        if len(resources) != args.expected_count:
            raise ValueError(f"Listed {len(resources)} MP4 resources, expected {args.expected_count}; refusing downloads")
        logging.info("Listed %d MP4s; known bytes=%d; duplicate filenames=%d",
                     len(resources), sum(r.size or 0 for r in resources), len(duplicates))
        previous = {}
        if manifest.is_file():
            with manifest.open(newline="", encoding="utf-8") as stream:
                previous = {row["source_url"]: row for row in csv.DictReader(stream)}
        rows = []
        for resource in resources:
            target = videos / resource.filename
            part = videos / (resource.filename + ".part")
            prior = previous.get(resource.url, {})
            expected = resource.size
            if expected is None and prior.get("expected_size"):
                expected = int(prior["expected_size"])
            rows.append(dict(filename=resource.filename, source_url=resource.url,
                             expected_size=expected if expected is not None else "",
                             downloaded_size=target.stat().st_size if target.is_file() else 0,
                             partial_size=part.stat().st_size if part.is_file() else 0,
                             status="not_requested", verification=file_check(target, expected),
                             sha256=prior.get("sha256", ""), error="",
                             repository_modified=resource.modified, listing_url=LISTING_URL,
                             checked_at_utc=utc_now()))
        write_manifest(manifest, rows)
        selected = 0 if args.verify_only else min(args.limit or len(resources), len(resources))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {}
            for index in range(selected):
                resource, row = resources[index], rows[index]
                effective = Resource(resource.filename, resource.url,
                                     int(row["expected_size"]) if row["expected_size"] != "" else None,
                                     resource.modified)
                futures[executor.submit(transfer, effective, videos)] = index
            for future in as_completed(futures):
                index = futures[future]
                resource, row = resources[index], rows[index]
                row.update(future.result())
                target = videos / resource.filename
                part = videos / (resource.filename + ".part")
                expected = int(row["expected_size"]) if row["expected_size"] != "" else None
                row.update(downloaded_size=target.stat().st_size if target.is_file() else 0,
                           partial_size=part.stat().st_size if part.is_file() else 0,
                           verification=file_check(target, expected), checked_at_utc=utc_now())
                write_manifest(manifest, rows)
                logging.info("%s | status=%s | downloaded=%s | check=%s | error=%s",
                             resource.filename, row["status"], row["downloaded_size"], row["verification"], row["error"])
    verification = Counter(row["verification"] for row in rows)
    status = Counter(row["status"] for row in rows)
    summary = dict(
        dataset_url=DATASET_URL, listing_url=LISTING_URL,
        enumeration_method="Direct MP4 hrefs and exact byte-size cells in Bristol's non-paginated directory table",
        listing_sha256=hashlib.sha256(listing.encode("utf-8")).hexdigest(),
        checked_at_utc=utc_now(), total_video_resources=len(resources),
        total_expected_bytes=sum(int(row["expected_size"] or 0) for row in rows),
        selected_this_run=selected, downloaded_this_run=status["downloaded"],
        skipped_complete_this_run=status["skipped_complete"], failed_this_run=status["failed"],
        successfully_present=verification["complete"],
        failed_or_missing=len(rows) - verification["complete"],
        missing_files=verification["missing"], zero_byte_files=verification["zero_byte"],
        incomplete_or_unverified_files=sum(v for k, v in verification.items() if k not in {"complete", "missing", "zero_byte"}),
        partial_files=sum(bool(row["partial_size"]) for row in rows),
        duplicate_filenames=duplicates, verification_counts=dict(verification),
        unexpected_local_mp4s=sorted(p.name for p in videos.iterdir()
                                    if p.suffix.lower() == ".mp4" and p.name not in {r.filename for r in resources}),
        integrity_note="Exact byte-size plus MP4 atom structure checks, not full decoding. SHA256 is local; no publisher checksum was supplied.",
    )
    summary_path = output / "download_summary.json"
    temporary = summary_path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    temporary.replace(summary_path)
    print(json.dumps(summary, indent=2))
    logging.info("Manifest: %s", manifest)
    return int(bool(status["failed"] or ((args.all or args.verify_only) and summary["failed_or_missing"])))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (requests.RequestException, OSError, ValueError) as exc:
        logging.error("Download stopped: %s", exc)
        raise SystemExit(1)
