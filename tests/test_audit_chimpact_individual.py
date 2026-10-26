"""Regressions for the standalone read-only ChimpACT audit."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("chimpact_audit", Path(__file__).resolve().parents[1] / "scripts/audit_chimpact_individual.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def action_text():
    names = [audit.GUARD.get(i, f"action_{i}") for i in range(23)]
    return "\n".join('item { name: "%s" id: %d }' % (name, i + 1) for i, name in enumerate(names))


def test_action_mapping_zero_preserved():
    mapping = audit.parse_action_list(action_text())
    assert all(mapping[raw] == name for raw, name in audit.GUARD.items())
    assert set(mapping) == set(range(23))


def test_guard_rejects_shifted_labels():
    with pytest.raises(ValueError):
        audit.parse_action_list(action_text().replace('name: "moving"', 'name: "background"'))


def test_session_parsing():
    assert audit.parse_session("Azibo_ObsChimp_2015_11_26_a_clip_1000_2000.mp4") == ("Azibo_ObsChimp_2015_11_26_a", 1000, 2000)
    with pytest.raises(ValueError):
        audit.parse_session("arbitrary_video.mp4")


@pytest.mark.parametrize("values,expected", [((0, 1000, 900, 1900), ("overlap", 100, 0)),
                                           ((0, 1000, 1000, 2000), ("adjacent", 0, 0)),
                                           ((0, 1000, 1200, 2000), ("separate", 0, 200)),
                                           ((1200, 2000, 0, 1000), ("separate", 0, 200))])
def test_interval_relationship(values, expected):
    assert audit.interval_relationship(*values) == expected


def test_identical_image_phash():
    image = np.random.default_rng(42).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    assert audit.hamming(audit.phash(image), audit.phash(image.copy())) == 0


def test_index_matches_brute_force():
    rng = np.random.default_rng(42)
    hashes = [int(x) for x in rng.integers(0, 2**63, 30, dtype=np.uint64)]
    hashes += [hashes[0] ^ ((1 << 6) - 1), hashes[1] ^ ((1 << 7) - 1), hashes[2]]
    frames = [{"phash": h, "split": str(i % 3)} for i, h in enumerate(hashes)]
    expected = {(j, i, audit.hamming(hashes[j], hashes[i])) for i in range(len(hashes)) for j in range(i)
                if frames[i]["split"] != frames[j]["split"] and audit.hamming(hashes[j], hashes[i]) <= 6}
    actual, _ = audit.near_pairs(frames)
    assert set(actual) == expected


def test_source_safety():
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/ChimpACT_release_v1"
    assert audit.assert_output_safe(root / "data_audit/chimpact_individual", [raw])
    for target in (raw, raw / "labels/results", raw.parent):
        with pytest.raises(ValueError):
            audit.assert_output_safe(target, [raw])


def test_frame_zero_legitimate_and_global_id_ignored():
    assert audit.annotation_frame({"id": 9999, "file_name": "clip/images/000000.jpg"}) == 0
    assert audit.annotation_frame({"id": 1000, "file_name": "clip/images/000028.jpg"}) == 280


def test_raw_zero_and_simultaneous_local_collision_without_writes():
    class ReadOnlyJSON:
        stem = "session_clip_0_1000"

        def read_text(self, encoding):
            return json.dumps({"images": [{"id": 9000, "width": 720, "height": 576, "file_name": "images/000000.jpg"}],
                               "annotations": [{"id": 1, "image_id": 9000, "bbox_id": 0, "bbox_id_ori": "uuid-a",
                                                "bbox": [0, 0, 100, 100], "behaviors": [0]},
                                               {"id": 2, "image_id": 9000, "bbox_id": 0, "bbox_id_ori": "uuid-b",
                                                "bbox": [200, 200, 100, 100], "behaviors": [1]}]})

    path = ReadOnlyJSON()
    meta = {path.stem: {"frame_count": 1000, "width": 720, "height": 576, "fps": 25}}
    rows, issues, _ = audit.audit_annotations([path], {path.stem: "train"}, meta, audit.parse_action_list(action_text()))
    assert rows[0]["action_ids"] == (0,)
    assert rows[0]["frame"] == 0
    assert rows[1]["action_ids"] == (1,)
    assert sum(r["issue_type"] == "simultaneous_local_id_collision" for r in issues) == 1
    reuse = [r for r in issues if r["issue_type"] == "local_id_maps_multiple_originals"]
    assert reuse[0]["severity"] == "INFORMATIONAL"
