"""Acquisition safety checks. Network is not used by these tests."""
import io
import json
import tarfile

import pytest

from scripts import acquire_chimpbehave as acq


@pytest.mark.parametrize("name", ["../outside", "/etc/passwd", "chimpbehave/../x", "C:/x", "bboxes\\x.json", "original/a?.mp4"])
def test_archive_paths_reject_traversal_and_windows_collisions(name):
    with pytest.raises(ValueError):
        acq.member_path(name, "chimpbehave.tar")


def test_documented_wrappers_preserve_leaf_names():
    assert acq.member_path("chimpbehave/original/Benga1_364_778.mp4", "chimpbehave.tar").as_posix() == "original/Benga1_364_778.mp4"
    assert acq.member_path("data/chimpbehave/bboxes/X_bboxes.json", "bboxes.tar.xz").as_posix() == "bboxes/X_bboxes.json"


def test_confirmation_form_collects_only_download_fields():
    form = acq.DriveForm()
    form.feed('<input type="hidden" name="ignore" value="x"><form id="download-form" action="https://drive.usercontent.google.com/download"><input type="hidden" name="id" value="123"><input type="hidden" name="confirm" value="t"></form>')
    assert form.params == {"id": "123", "confirm": "t"}


def test_extraction_rejects_links_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "DATA", tmp_path)
    (tmp_path / "downloads").mkdir()
    with tarfile.open(tmp_path / "downloads/chimpbehave.tar", "w") as t:
        link = tarfile.TarInfo("chimpbehave/original/evil")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside"
        t.addfile(link)
    with pytest.raises(ValueError, match="Links/devices"):
        acq.extract_archive({"archive_filename": "chimpbehave.tar"})
    assert not (tmp_path / "original").exists()


def test_existing_source_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "DATA", tmp_path)
    (tmp_path / "downloads").mkdir()
    (tmp_path / "original").mkdir()
    target = tmp_path / "original/test.mp4"
    target.write_bytes(b"user data")
    with tarfile.open(tmp_path / "downloads/chimpbehave.tar", "w") as t:
        m = tarfile.TarInfo("chimpbehave/original/test.mp4")
        m.size = 3
        t.addfile(m, io.BytesIO(b"new"))
    with pytest.raises(ValueError, match="refusing overwrite"):
        acq.extract_archive({"archive_filename": "chimpbehave.tar"})
    assert target.read_bytes() == b"user data"


def test_focal_track_zero_and_pixel_xyxy_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "DATA", tmp_path)
    p = tmp_path / "sample_bboxes.json"
    native = [{"frame_id": 0, "track_bboxes": [[[0.0, 50.5, 20.0, 101.5, 90.0, 0.99]]]}]
    p.write_text(json.dumps(native))
    result = acq.inspect_bbox(p, width=100, height=100)
    assert result["status"] == "valid"
    assert result["track_ids"] == [0.0]
    assert result["boxes"] == 1 and result["out_of_bounds"] == 1
    assert json.loads(p.read_text()) == native  # Never clip or rewrite raw boxes.


def test_malformed_json_is_reported_not_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "DATA", tmp_path)
    p = tmp_path / "bad.json"
    p.write_text("{broken")
    assert acq.inspect_bbox(p)["status"] == "malformed_or_empty"
    assert p.read_text() == "{broken"


def test_download_manifest_allows_archive_specific_integrity_fields(tmp_path):
    p = tmp_path / "manifest.csv"
    acq.table(p, [{"archive": "bbox", "size": 10}, {"archive": "main", "size": 20, "unmaterialized_links": 1}])
    assert "unmaterialized_links" in p.read_text()


def test_ood_path_prefix_resolves_basename_without_rewriting_source(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "META", tmp_path)
    folder = tmp_path / "cross_validation_annotations/chimpbehave"
    folder.mkdir(parents=True)
    p = folder / "CB_OOD_all_cls.txt"
    text = "../cropped_chimpBehave/Benga1_364_778_sitting_clip_0_19.mp4 0\n"
    p.write_text(text)
    labels = {"Benga1_364_778.mp4": [{"class": "sitting", "class_id": "0"}]}
    membership, rows, errors = acq.inspect_folds(set(labels), labels, {"Benga1_364_778_sitting_clip_0_19.mp4"})
    assert errors == [] and rows[0]["missing_miniclip_files"] == []
    assert rows[0]["label_disagreements"] == []
    assert membership["Benga1_364_778.mp4"] == ["CB_OOD_all_cls"]
    assert rows[0]["source_path_prefix_counts"] == {"../cropped_chimpBehave": 1}
    assert p.read_text() == text


def test_decode_evidence_cache_rejects_changed_video(tmp_path, monkeypatch):
    monkeypatch.setattr(acq, "ROOT", tmp_path)
    monkeypatch.setattr(acq, "DATA", tmp_path)
    p = tmp_path / "sample.mp4"
    p.write_bytes(b"old")
    acq.table(tmp_path / "source_file_fingerprints.csv", [dict(path="sample.mp4", size=3, sha256=acq.sha256(p))])
    acq.table(tmp_path / "videos.csv", [dict(source_video_path="sample.mp4", frame_count=1, width=10,
        height=10, size=3, fps=25, duration=0.04, decoded_frames=1)])
    assert acq.verified_video_cache(tmp_path / "videos.csv")[0]["decoded_frames"] == 1
    p.write_bytes(b"new")
    with pytest.raises(RuntimeError, match="Video changed"):
        acq.verified_video_cache(tmp_path / "videos.csv")
