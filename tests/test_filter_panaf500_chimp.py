"""Species filtering tests, including mixed cases absent from the real release."""

from copy import deepcopy
import csv
import json

import pytest

from scripts import filter_panaf500_chimp as module


def instance(species="chimpanzee", track=0, action="walking", **extra):
    return {"bbox": [-1.0, 2.25, 100.0, 200.0], "ape_id": track,
            "species": species, "behaviour": action, **extra}


def document(video="sample", detections=None):
    return {"video": video, "annotations": [{"frame_id": 1, "detections": detections or []}]}


def write_source(root, split, video, frames):
    source = root / "annotations" / split / (video + ".json")
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"video": video, "annotations": frames}, indent=3), encoding="utf-8")
    videos = root / "videos"
    videos.mkdir(exist_ok=True)
    (videos / (video + ".mp4")).write_bytes(b"original-video-unchanged")
    return source


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_species_is_exact_and_unknown_not_inferred_from_same_track():
    missing = instance(track=0)
    del missing["species"]
    raw = document(detections=[instance(), missing, instance(None, 1), instance("Chimpanzee", 2)])
    info = module.inspect_species(raw)
    assert info["counts"] == {"chimpanzee": 1, "unknown": 3}
    assert info["contains_chimp"] is True
    assert info["chimp_only"] is False  # Unknown must remain visible.
    assert info["tracks"][0] == {"chimpanzee", "unknown"}
    filtered = module.filter_document(raw, info, "raw.json", "raw.mp4")
    assert len(filtered["annotations"][0]["detections"]) == 1
    assert filtered["annotations"][0]["excluded_unknown_species_instances"] == 3


def test_mixed_frame_keeps_only_chimps_and_does_not_mutate_original():
    raw = document(detections=[instance(track=0, behaviour_id=0), instance("gorilla", 1)])
    before = deepcopy(raw)
    info = module.inspect_species(raw)
    derived = module.filter_document(raw, info, "raw.json", "video.mp4")
    assert raw == before
    assert info["mixed_species"] and info["keep_for_chimp_dataset"]
    assert derived["video_contains_gorilla"] is True
    frame = derived["annotations"][0]
    assert frame["frame_contains_gorilla"] is True
    assert frame["excluded_gorilla_instances"] == 1
    assert frame["detections"] == [raw["annotations"][0]["detections"][0]]
    row = list(module.canonical_rows(raw, "train", "sample", "video.mp4", "raw.json", 24, info))[0]
    assert row["track_id"] == 0
    assert row["original_action_id"] == 0
    assert row["bbox_x1"] == -1.0  # No geometry cleaning.
    assert row["bbox_y1"] == 2.25
    assert row["frame_index"] == 0 and row["source_frame_id"] == 1
    assert row["timestamp"] == 0


def test_mixed_video_at_different_times_preserves_gorilla_only_frame():
    raw = {"video": "sample", "annotations": [
        {"frame_id": 1, "detections": [instance()]},
        {"frame_id": 2, "detections": [instance("gorilla", 1)]},
        {"frame_id": 3, "detections": []},
    ]}
    info = module.inspect_species(raw)
    derived = module.filter_document(raw, info, "raw.json", "video.mp4")
    assert info["mixed_species"] is True
    assert len(derived["annotations"]) == 3
    frame = derived["annotations"][1]
    assert frame["detections"] == [] and frame["frame_contains_gorilla"] is True
    assert derived["annotations"][2]["frame_contains_gorilla"] is False
    presence = list(module.gorilla_frame_rows(raw, "train", "sample", "video.mp4", "raw.json", 24, info))
    assert len(presence) == 1 and presence[0]["number_chimp_annotations"] == 0


def test_gorilla_only_video_is_excluded():
    raw = document(detections=[instance("gorilla")])
    info = module.inspect_species(raw)
    assert info["gorilla_only"] is True
    assert not info["keep_for_chimp_dataset"]
    assert module.filter_document(raw, info, "raw.json", "video.mp4") is None
    assert list(module.canonical_rows(raw, "test", "sample", "video.mp4", "raw.json", 24, info)) == []


def test_no_fps_leaves_timestamp_unavailable_not_zero():
    raw = document(detections=[instance()])
    info = module.inspect_species(raw)
    row = list(module.canonical_rows(raw, "train", "sample", "video.mp4", "raw.json", None, info))[0]
    assert row["timestamp"] == "" and row["timestamp_source"] == "unavailable"
    assert row["original_action_id"] == ""
    assert module.original_action_id({"behaviour_id": None}) == ""


def test_end_to_end_filters_preserves_originals_and_records_mixed_frames(tmp_path):
    source, derivative, tables = tmp_path / "PanAf500", tmp_path / "PanAf500_chimp", tmp_path / "tables"
    write_source(source, "train", "chimp", [{"frame_id": 1, "detections": [instance()]}])
    write_source(source, "test", "gorilla", [{"frame_id": 1, "detections": [instance("gorilla")]}])
    write_source(source, "validation", "mixed", [
        {"frame_id": 1, "detections": [instance(), instance("gorilla", 1)]},
        {"frame_id": 2, "detections": [instance("gorilla", 1)]},
    ])
    before = module.snapshot(source)
    report = module.build(source, derivative, tables, project=tmp_path, metadata=lambda _: (24, 2))
    assert before == module.snapshot(source)
    assert report["original_videos"] == 3
    assert report["retained_videos"] == 2
    assert report["retained_chimp_instances"] == 2
    assert report["excluded_gorilla_instances"] == 3
    assert report["mixed_species_frames"] == 1
    assert report["original_files_unchanged"] is True
    assert not list(derivative.rglob("*.mp4"))
    manifest = read_csv(derivative / "manifests" / "chimp_video_manifest.csv")
    assert len(manifest) == 3
    assert next(r for r in manifest if r["video_id"] == "gorilla")["keep_for_chimp_dataset"] == "false"
    canonical = read_csv(tables / "panaf500_chimp_annotations.csv")
    assert all(row["species"] == "chimpanzee" for row in canonical)
    assert all(row["track_id"] == "0" for row in canonical)
    assert next(r for r in canonical if r["video_id"] == "mixed")["frame_contains_gorilla"] == "true"
    mixed = read_csv(tables / "panaf500_mixed_species_frames.csv")
    assert len(mixed) == 1 and json.loads(mixed[0]["gorilla_bboxes"]) == [[-1.0, 2.25, 100.0, 200.0]]
    assert (tables / "PANAF500_CHIMP_FILTER_REPORT.md").is_file()


def test_existing_outputs_are_not_overwritten(tmp_path):
    derivative = tmp_path / "chimp"
    derivative.mkdir()
    protected = derivative / "keep.txt"
    protected.write_text("existing work")
    with pytest.raises(ValueError, match="already contains"):
        module.build(tmp_path / "source", derivative, tmp_path / "tables", project=tmp_path)
    assert protected.read_text() == "existing work"


def test_output_cannot_be_inside_original_dataset(tmp_path):
    with pytest.raises(ValueError, match="separate from"):
        module.build(tmp_path / "source", tmp_path / "source" / "chimp", tmp_path / "tables")
