"""Offline downloader checks: no Bristol downloads are made by these tests."""

import importlib.util
from pathlib import Path
import struct
import sys

import pytest
import requests


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_panaf500.py"
SPEC = importlib.util.spec_from_file_location("download_panaf500", SCRIPT)
downloader = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = downloader
SPEC.loader.exec_module(downloader)
BASE = "https://example.org/PanAf500/videos/"


def atom(kind, payload=b""):
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


VIDEO = atom(b"ftyp", b"isom0000") + atom(b"moov") + atom(b"mdat", b"sample payload")


class Response:
    def __init__(self, chunks, status=200, headers=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = headers or {"Content-Length": str(len(VIDEO)), "Content-Type": "video/mp4"}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        assert chunk_size <= 1024 * 1024
        yield from self.chunks


class Session:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        assert kwargs["stream"] is True
        if self.response is None:
            pytest.fail("Complete existing file must not cause a video GET")
        return self.response


def resource(size=len(VIDEO)):
    return downloader.Resource("ExampleA.mp4", BASE + "ExampleA.mp4", size)


def test_enumerates_original_names_sizes_and_filters_nonvideo():
    html = '''<table><tr><td><a href="..">Parent</a></td><td></td><td></td></tr>
    <tr><td><img></td><td><a href="Original%20CASE.mp4">Original CASE.mp4</a></td>
    <td>2023-01-09T16:23:12Z</td><td>123456</td></tr>
    <tr><td><a href="Other.MP4">Other.MP4</a></td><td>2023</td><td>1.2M</td></tr>
    <tr><td><a href="annotations.json">annotations</a></td><td>10</td></tr></table>'''
    rows = downloader.parse_resources(html, BASE)
    assert [(r.filename, r.size) for r in rows] == [("Original CASE.mp4", 123456), ("Other.MP4", None)]
    assert rows[0].url == BASE + "Original%20CASE.mp4"


@pytest.mark.parametrize("href", ["../outside.mp4", "https://other.test/a.mp4", "unsafe%5Cname.mp4"])
def test_rejects_unsafe_resource_paths(href):
    with pytest.raises(ValueError):
        downloader.parse_resources(f'<tr><td><a href="{href}">video</a></td></tr>', BASE)


def test_reports_duplicate_and_case_colliding_names():
    assert downloader.duplicate_names([resource(), resource()]) == ["examplea.mp4"]
    assert downloader.duplicate_names([resource(), downloader.Resource("EXAMPLEA.mp4", BASE + "EXAMPLEA.mp4", 1)])


def test_stream_download_then_skip_complete_file(tmp_path):
    session = Session(Response([VIDEO[:10], VIDEO[10:]]))
    result = downloader.download(session, resource(), tmp_path)
    target = tmp_path / resource().filename
    assert result[0] == "downloaded"
    assert target.read_bytes() == VIDEO
    assert not target.with_suffix(".mp4.part").exists()
    before = target.stat().st_mtime_ns
    assert downloader.download(Session(), resource(), tmp_path)[0] == "skipped_complete"
    assert target.stat().st_mtime_ns == before


def test_resumes_partial_with_validated_range(tmp_path):
    part = tmp_path / (resource().filename + ".part")
    part.write_bytes(VIDEO[:10])
    session = Session(Response([VIDEO[10:]], 206, {
        "Content-Range": f"bytes 10-{len(VIDEO)-1}/{len(VIDEO)}",
        "Content-Length": str(len(VIDEO)-10),
    }))
    assert downloader.download(session, resource(), tmp_path)[0] == "downloaded"
    assert session.calls[0][1]["headers"]["Range"] == "bytes=10-"
    assert (tmp_path / resource().filename).read_bytes() == VIDEO


def test_server_ignoring_range_restarts_without_appending(tmp_path):
    (tmp_path / (resource().filename + ".part")).write_bytes(VIDEO[:10])
    downloader.download(Session(Response([VIDEO])), resource(), tmp_path)
    assert (tmp_path / resource().filename).read_bytes() == VIDEO


def test_bad_range_does_not_touch_partial(tmp_path):
    part = tmp_path / (resource().filename + ".part")
    part.write_bytes(VIDEO[:10])
    session = Session(Response([VIDEO], 206, {"Content-Range": f"bytes 0-{len(VIDEO)-1}/{len(VIDEO)}"}))
    with pytest.raises(ValueError, match="Content-Range"):
        downloader.download(session, resource(), tmp_path)
    assert part.read_bytes() == VIDEO[:10]


def test_truncated_download_not_promoted_to_final_file(tmp_path):
    with pytest.raises(ValueError, match="size_mismatch"):
        downloader.download(Session(Response([VIDEO[:10]])), resource(), tmp_path)
    assert not (tmp_path / resource().filename).exists()
    assert (tmp_path / (resource().filename + ".part")).stat().st_size == 10


@pytest.mark.parametrize("contents,check", [(b"", "zero_byte"), (b"<html>error</html>", "invalid_or_truncated_mp4_atom"), (VIDEO[:-1], "invalid_or_truncated_mp4_atom")])
def test_detects_empty_html_and_incomplete_mp4(tmp_path, contents, check):
    target = tmp_path / "bad.mp4"
    target.write_bytes(contents)
    assert downloader.mp4_problem(target) == check


def test_unknown_size_uses_get_content_length(tmp_path):
    status, _, expected = downloader.download(Session(Response([VIDEO])), resource(None), tmp_path)
    assert status == "downloaded"
    assert expected == len(VIDEO)


def test_cli_requires_explicit_download_scope():
    with pytest.raises(SystemExit) as result:
        downloader.main([])
    assert result.value.code == 2
