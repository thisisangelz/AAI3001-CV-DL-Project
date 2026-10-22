"""Pre-merge regressions: no source rewriting, class application, or training."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import premerge_harmonisation_audit as audit


NAMES = ["moving", "climbing", "resting", "sleeping", "solitary object playing", "eating", "manipulating object",
         "grooming", "being groomed", "aggressing", "embracing", "begging", "being begged from", "taking object",
         "losing object", "carrying", "being carried", "nursing", "being nursed", "playing", "touching", "erection", "displaying"]
MAPPING = {i + 1: name for i, name in enumerate(NAMES)}


@pytest.mark.parametrize("raw", range(23))
def test_every_raw_id_maps_with_exact_offset_and_zero_survives(raw):
    listed, names = audit.decode_actions([raw], MAPPING)
    assert listed == [raw + 1]
    assert names == [NAMES[raw]]


def test_genuinely_empty_is_not_moving_and_multilabel_order_survives():
    assert audit.decode_actions([], MAPPING) == ([], [])
    assert audit.decode_actions([0, 15], MAPPING) == ([1, 16], ["moving", "carrying"])


@pytest.mark.parametrize("bad", [None, 0, [True], [-1], [23], ["0"]])
def test_invalid_or_missing_behaviors_are_not_converted_to_background(bad):
    with pytest.raises(ValueError):
        audit.decode_actions(bad, MAPPING)


def test_raw_json_canonical_frame_280_lists_bbox_and_identity(tmp_path):
    document = {"categories": [{"id": 0, "name": "Chimpanzee"}],
                "images": [{"id": 777, "file_name": "clip/images/000028.jpg", "width": [720], "height": 576}],
                "annotations": [{"id": 55, "image_id": 777, "bbox_id": 0, "bbox_id_ori": "28a1117a-example",
                                 "category_id": 0, "bbox": [-1.0, 2.5, 100.0, 50.0], "behaviors": [0, 15]}]}
    rows = list(audit.canonical_chimpact_rows(document, tmp_path / "clip.json", "train", MAPPING,
                                             tmp_path / "clip.mp4", 25, 1000, tmp_path))
    assert len(rows) == 1
    row = rows[0]
    assert row["frame_index"] == 280 and row["timestamp"] == 11.2
    assert row["source_image_id"] == 777  # Never confuse global image ID with video frame.
    assert json.loads(row["raw_action_id"]) == [0, 15]
    assert json.loads(row["model_class_index"]) == [0, 15]
    assert json.loads(row["action_list_id"]) == [1, 16]
    assert json.loads(row["original_action"]) == ["moving", "carrying"]
    assert row["bbox_x1"] == -1.0 and row["bbox_x2"] == 99.0
    assert row["local_bbox_id"] == 0
    assert row["track_id"] == "28a1117a-example"
    document["annotations"][0]["behaviors"] = []
    empty = list(audit.canonical_chimpact_rows(document, tmp_path / "clip.json", "train", MAPPING,
                                             tmp_path / "clip.mp4", 25, 1000, tmp_path))[0]
    assert empty["raw_action_id"] == "[]" and empty["label_status"] == "genuinely_empty"


def test_taxonomy_retains_every_source_and_does_not_apply_mapping(tmp_path):
    stats = audit.new_stats()
    for name in NAMES:
        audit.add_observation(stats, "ChimpACT", "train", "a", [name])
    for name in ["walking", "running", "sitting", "standing", "climbing_up", "climbing_down", "hanging", "sitting_on_back", "camera_interaction"]:
        audit.add_observation(stats, "PanAf500", "train", "b", [name])
    comparisons, candidates = audit.taxonomy(stats, MAPPING, tmp_path)
    assert len(comparisons) == 32 and len(candidates) == 26
    assert all(row["mapping_type"] != "exact" for row in comparisons)
    vertical = next(row for row in candidates if row["common_action"] == "vertical_locomotion")
    assert json.loads(vertical["PanAf500_source_labels"]) == ["climbing_up", "climbing_down"]
    hanging = next(row for row in comparisons if row["original_action"] == "hanging")
    assert hanging["candidate_common_action"] == "PanAf500::hanging"
    carried = next(row for row in comparisons if row["original_action"] == "being carried")
    assert carried["mapping_type"] == "ambiguous"
    assert all(row["original_definition_if_available"] == "" for row in comparisons if row["dataset"] == "PanAf500")
    assert next(row for row in comparisons if row["original_action"] == "moving")["raw_action_id"] == 0
    assert "common_action" not in audit.CANONICAL_FIELDS
    assert stats["actions"]["ChimpACT"]["erection"] == 1


def record(dataset, video, full_hash, phash=0, dhash=0, low=False):
    return dict(dataset=dataset, video_id=video, split="train" if dataset == "ChimpACT" else "test",
                path=Path(video + ".mp4"), sha256=full_hash, frame_count=100, fps=25,
                width=720, height=576, duration=4, sample_errors=[],
                samples=[dict(frame=10, phash=phash, dhash=dhash, pixel_sha256=video,
                              low_information=low, thumb=np.zeros((32, 32), dtype=np.uint8))])


def test_similar_background_is_uncertain_not_confirmed_duplicate():
    result = audit.compare_videos(record("ChimpACT", "a", "hash1"), record("PanAf500", "b", "hash2"))
    assert result["classification"] == "uncertain"
    assert result["sha256_equal"] is False
    assert result["cross_split"] is True


def test_whole_file_hash_proves_duplicate_but_matching_dimensions_do_not():
    a = record("ChimpACT", "a", "same")
    b = record("PanAf500", "b", "same", phash=2 ** 64 - 1, dhash=2 ** 64 - 1)
    assert audit.compare_videos(a, b)["classification"] == "confirmed duplicate"
    b["sha256"] = "different"
    assert audit.compare_videos(a, b)["classification"] == "no evidence of overlap"


def test_uninformative_frames_are_not_counted_as_reliable_negative_evidence():
    result = audit.compare_videos(record("ChimpACT", "a", "1", low=True), record("PanAf500", "b", "2"))
    assert result["classification"] == "uncertain"


def test_split_membership_reads_no_ava_action_values(tmp_path):
    (tmp_path / "data_audit/manifests").mkdir(parents=True)
    (tmp_path / "notebooks/exploration").mkdir(parents=True)
    processed = tmp_path / "processed"
    processed.mkdir()
    (tmp_path / "data_audit/manifests/input_inventory.json").write_text(json.dumps({"processed_dir": "processed"}))
    (tmp_path / "notebooks/exploration/fusion_baseline.py").write_text("VAL_VIDEOS = {'b'}\nTEST_VIDEOS = {'c'}\n")
    for split, video in [("train", "a"), ("val", "b"), ("test", "c")]:
        (processed / f"{split}_action.ava.csv").write_text(f"{video},0,0,0,0,0,WRONG_HISTORICAL_LABEL,0\n")
    mapping, _ = audit.split_membership([Path("a.json"), Path("b.json"), Path("c.json")], tmp_path)
    assert mapping == {"a": "train", "b": "validation", "c": "test"}
