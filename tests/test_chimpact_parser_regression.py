"""Raw/list/model namespace regressions. No historical artifact is rebuilt."""
import json
from pathlib import Path

import pytest

from notebooks.video_pipeline.chimpact import (
    ChimpACTAnnotationError, build_per_chimp_manifest,
    extract_chimpact_actions, parse_chimpact_action_list,
)
from notebooks.video_pipeline.datasets import encode_multilabel_target

ROOT = Path(__file__).resolve().parents[1]
ACTION_LIST = ROOT / "data/ChimpACT_release_v1/action_list.txt"


@pytest.mark.parametrize("raw,name", [(0, "moving"), (1, "climbing"), (2, "resting"), (22, "displaying")])
def test_actual_action_list_raw_mapping(tmp_path, raw, name):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"annotations": [{"behaviors": [raw]}]}))
    names, unknown = extract_chimpact_actions(path, parse_chimpact_action_list(ACTION_LIST))
    assert names == [name]
    assert not unknown


@pytest.mark.parametrize("raw,expected", [([0, 19], ["moving", "playing"]), ([], [])])
def test_multi_label_and_empty(tmp_path, raw, expected):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"annotations": [{"behaviors": raw}]}))
    names, _ = extract_chimpact_actions(path, parse_chimpact_action_list(ACTION_LIST))
    assert names == expected


@pytest.mark.parametrize("invalid", [-1, 23, 999, True, 1.5, "unknown"])
def test_invalid_ids_fail_clearly(tmp_path, invalid):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"annotations": [{"behaviors": [0, invalid]}]}))
    with pytest.raises(ChimpACTAnnotationError, match="invalid|absent"):
        extract_chimpact_actions(path, parse_chimpact_action_list(ACTION_LIST))


def test_known_frame_280_example(tmp_path):
    video = "Azibo_ObsChimp_2015_11_26_a_clip_1000_2000"
    raw = json.loads((ROOT / f"data/ChimpACT_release_v1/labels/{video}.json").read_text())
    images = {im["id"]: im for im in raw["images"]}
    matches = [a for a in raw["annotations"] if a["bbox_id_ori"].startswith("28a1117a")
               and int(Path(images[a["image_id"]]["file_name"]).stem) * 10 == 280]
    assert len(matches) == 1 and matches[0]["behaviors"] == [0]
    path = tmp_path / "regression.json"
    path.write_text(json.dumps({"annotations": matches}))
    assert extract_chimpact_actions(path, parse_chimpact_action_list(ACTION_LIST))[0] == ["moving"]


def test_manifest_to_model_namespace_round_trip(tmp_path):
    videos, labels, splits = [tmp_path / n for n in ("videos", "labels", "splits")]
    for path in (videos, labels, splits):
        path.mkdir()
    stem = "group_clip_0_1000"
    (videos / (stem + ".mp4")).touch()  # builder test only; never decoded
    (labels / (stem + ".json")).write_text(json.dumps({
        "images": [{"id": 7, "width": 720, "height": 576, "file_name": "images/000028.jpg"}],
        "annotations": [{"image_id": 7, "bbox_id": 0, "bbox_id_ori": "test-uuid", "bbox": [0, 0, 100, 100], "behaviors": [0, 19]}]}))
    split_paths = {}
    for split in ("train", "val", "test"):
        path = splits / (split + ".csv")
        path.write_text(stem + ".mp4,0\n" if split == "train" else "")
        split_paths[split] = path
    manifest = build_per_chimp_manifest(videos, labels, ACTION_LIST, split_csv_paths=split_paths).manifest
    row = manifest.iloc[0]
    assert row.action_ids == [1, 20]  # explicit action_list namespace, not raw IDs
    assert row.actions == ["moving", "playing"]
    assert row.centre_frame == 280
    target = encode_multilabel_target(row.action_ids, {i + 1: i for i in range(23)}, 23)
    assert target.nonzero().flatten().tolist() == [0, 19]
