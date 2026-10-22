"""Offline tests; no repository or video network requests are made."""

from contextlib import nullcontext
import json

import pytest
import requests

from scripts import download_panaf500_annotations as downloader


DOCUMENT = {"video": "OriginalA", "annotations": [
    {"frame_id": 1, "detections": [
        {"bbox": [1.0, 2.0, 100.0, 200.0], "ape_id": 0,
         "species": "chimpanzee", "behaviour": "walking"},
        {"bbox": [5.0, 6.0, 50.0, 100.0], "ape_id": 1,
         "species": "gorilla", "behaviour": "sitting"},
    ]},
]}
RAW = json.dumps(DOCUMENT, indent=4).encode("utf-8") + b"\n"


def resource():
    return downloader.AnnotationResource("train", "OriginalA.json", downloader.ROOT_URL + "train/OriginalA.json", len(RAW))


class Response:
    def __init__(self, contents=RAW, expected=None):
        self.contents = contents
        self.headers = {"Content-Length": str(len(contents) if expected is None else expected)}
        self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        assert chunk_size <= 65536
        yield self.contents[:10]
        yield self.contents[10:]


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def get(self, url, **kwargs):
        assert "/annotations/" in url
        assert not url.endswith(".mp4")
        self.calls.append((url, kwargs))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        assert kwargs["stream"] is True
        return response


def install_session(monkeypatch, responses):
    session = Session(responses)
    monkeypatch.setattr(downloader, "new_session", lambda: nullcontext(session))
    return session


def test_directory_links_preserve_names_and_bytes():
    html = '''<table><tr><td><a href="..">parent</a></td></tr>
    <tr><td><a href="Original%20A.json">Original A.json</a></td><td>2024</td><td>1234</td></tr></table>'''
    assert downloader.directory_entries(html, downloader.ROOT_URL + "train/") == [
        ("Original A.json", downloader.ROOT_URL + "train/Original%20A.json", 1234, False)]


@pytest.mark.parametrize("href", ["../../videos/OriginalA.mp4", "https://other.test/evil.json", "unsafe%5Cpath.json"])
def test_rejects_links_outside_annotation_split(href):
    with pytest.raises(ValueError):
        downloader.directory_entries(f'<tr><td><a href="{href}">file</a></td></tr>', downloader.ROOT_URL + "train/")


def test_download_preserves_exact_bytes_and_skip_valid(monkeypatch, tmp_path):
    session = install_session(monkeypatch, [Response()])
    row = downloader.fetch_one(resource(), tmp_path)
    target = tmp_path / "train" / "OriginalA.json"
    assert row["download_status"] == "downloaded"
    assert target.read_bytes() == RAW
    assert len(session.calls) == 1
    modified = target.stat().st_mtime_ns
    row = downloader.fetch_one(resource(), tmp_path)
    assert row["download_status"] == "skipped_valid"
    assert row["attempts"] == 0
    assert len(session.calls) == 1
    assert target.stat().st_mtime_ns == modified


def test_body_failure_retries_with_exponential_backoff(monkeypatch, tmp_path):
    session = install_session(monkeypatch, [requests.Timeout("temporary"),
                                           Response(RAW[:10], len(RAW)), Response()])
    delays = []
    monkeypatch.setattr(downloader.time, "sleep", delays.append)
    row = downloader.fetch_one(resource(), tmp_path)
    assert row["download_status"] == "downloaded"
    assert row["attempts"] == 3
    assert delays == [1, 2]
    assert len(session.calls) == 3
    assert (tmp_path / "train" / "OriginalA.json").read_bytes() == RAW


def test_failure_keeps_partial_unpublished(monkeypatch, tmp_path):
    install_session(monkeypatch, [Response(RAW[:10], len(RAW))])
    row = downloader.fetch_one(resource(), tmp_path, max_attempts=1)
    assert row["download_status"] == "failed"
    assert row["verification"] == "missing"
    assert not (tmp_path / "train" / "OriginalA.json").exists()
    assert (tmp_path / "train" / "OriginalA.json.part").is_file()


def test_preserves_malformed_publisher_file_and_reports_it(monkeypatch, tmp_path):
    raw = b'{"malformed": '
    entry = downloader.AnnotationResource("test", "OriginalA.json", downloader.ROOT_URL + "test/OriginalA.json", len(raw))
    install_session(monkeypatch, [Response(raw)])
    row = downloader.fetch_one(entry, tmp_path)
    assert row["download_status"] == "downloaded_invalid"
    assert row["verification"] == "malformed_json"
    assert (tmp_path / "test" / "OriginalA.json").read_bytes() == raw


def test_inspection_keeps_id_zero_and_reports_instance_species(monkeypatch, tmp_path):
    install_session(monkeypatch, [Response()])
    (tmp_path / "videos").mkdir()
    # Only names are inspected; videos are neither opened nor modified.
    (tmp_path / "videos" / "OriginalA.mp4").write_bytes(b"untouched")
    (tmp_path / "videos" / "NoAnnotation.mp4").write_bytes(b"untouched")
    row = downloader.fetch_one(resource(), tmp_path / "annotations")
    report = downloader.inspect_documents([row], tmp_path)
    assert report["ape_id_values"] == [0, 1]
    assert report["species_detection_counts"] == {"chimpanzee": 1, "gorilla": 1}
    assert report["frames_with_multiple_apes"] == 1
    assert report["videos_without_matching_annotations"] == ["NoAnnotation"]
    assert report["annotations_without_matching_videos"] == []
    assert report["schema_issues"] == []
    assert row["matching_video_stem"] == "OriginalA"
    assert (tmp_path / "annotations" / "train" / "OriginalA.json").read_bytes() == RAW
    assert (tmp_path / "videos" / "OriginalA.mp4").read_bytes() == b"untouched"


@pytest.mark.parametrize("raw,expected", [(b"", "empty_file"), (b"{}", "empty_document"), (b"[]", "empty_document"), (b"{", "malformed_json")])
def test_file_validation(tmp_path, raw, expected):
    path = tmp_path / "a.json"
    path.write_bytes(raw)
    assert downloader.file_check(path, len(raw)) == expected


def test_manifest_replace_retries_temporary_windows_lock(monkeypatch, tmp_path):
    original = type(tmp_path).replace
    attempts, delays = [], []

    def flaky_replace(source, target):
        attempts.append(target)
        if len(attempts) < 3:
            raise PermissionError("temporary Windows reader lock")
        return original(source, target)

    monkeypatch.setattr(type(tmp_path), "replace", flaky_replace)
    monkeypatch.setattr(downloader.time, "sleep", delays.append)
    destination = tmp_path / "manifest.csv"
    downloader.write_manifest(destination, [{"split": "train", "filename": "OriginalA.json"}])
    assert destination.is_file()
    assert delays == [0.1, 0.2]
    assert len(attempts) == 3
