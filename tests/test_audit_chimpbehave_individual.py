"""Pure regression tests; fixtures never open native dataset files."""
from collections import defaultdict

import numpy as np
import pytest

from scripts import audit_chimpbehave_individual as audit


def test_native_parent_and_inclusive_miniclip():
    value = audit.parse_miniclip("Benga1_1189_1371_sitting_clip_0_19.mp4", audit.NATIVE_EXPECTED)
    assert value["parent_original"] == "Benga1_1189_1371.mp4"
    assert value["parent_sequence"] == "Benga1"
    assert value["subject_token"] == "Benga"
    assert (value["absolute_start"], value["absolute_end"]) == (1189, 1208)
    assert value["local_end"] - value["local_start"] + 1 == 20


def test_compound_action_and_invalid_name():
    assert audit.parse_miniclip("Xindra8_1365_1386_climbing_up_clip_0_19.mp4", audit.NATIVE_EXPECTED)["label"] == "climbing_up"
    with pytest.raises(ValueError):
        audit.parse_miniclip("invalid.mp4", audit.NATIVE_EXPECTED)


def test_fold_lines_preserve_zero_and_windows_paths():
    assert audit.parse_fold_line("C:\\samples\\chimp.mp4 0") == ("chimp.mp4", 0)
    assert audit.parse_fold_line("chimp.mp4 6") == ("chimp.mp4", 6)


def test_within_fold_crossings_not_cv_rotation():
    assert audit.fold_crossings({1: {"train"}}, {1: {"test"}}) == [1]
    assert audit.fold_crossings({1: {"train"}}, {2: {"test"}}) == []
    assert audit.fold_crossings({1: {"train"}, 2: {"test"}}, {1: {"train"}, 2: {"test"}}) == []


def test_highest_sequence_grouping():
    items = {"a": {"parent_sequence": "Benga1", "label": "sitting"}, "b": {"parent_sequence": "Benga1", "label": "standing"}, "c": {"parent_sequence": "Benga2", "label": "sitting"}}
    membership = {"a": {"native_full": {1: {"train"}}}, "b": {"native_full": {1: {"test"}}}, "c": {"native_full": {1: {"test"}}}}
    rows = audit.shared_groups(items, membership, "parent_sequence")
    assert len(rows) == 1
    assert rows[0]["parent_sequence"] == "Benga1"
    assert rows[0]["finding"] == "STRUCTURAL_DEPENDENCE"


@pytest.mark.parametrize("bounds,expected", [((0,19,19,38), ("overlap",1,0)), ((0,19,20,39), ("adjacent",0,0)), ((0,19,21,40), ("separate",0,1)), ((20,39,0,19), ("adjacent",0,0))])
def test_inclusive_intervals(bounds, expected):
    assert audit.interval_relation(*bounds) == expected


def test_duplicate_extra_rows_not_conflicts():
    rows = [{"new_filename_with_ext": "a.mp4", "class": "sitting", "class_id": "0"}] * 3
    duplicates, conflicts = audit.duplicate_label_records(rows)
    assert len(duplicates) == 2
    assert not conflicts
    rows.append({"new_filename_with_ext": "a.mp4", "class": "standing", "class_id": "1"})
    assert len(audit.duplicate_label_records(rows)[1]) == 1


@pytest.mark.parametrize("box,flag", [([0,10,10,30,40,1], None), ([0,-1,10,30,40,1], "partially_outside"), ([0,101,10,110,40,1], "fully_outside"), ([0,10,10,10,40,1], "zero_area"), ([0,30,10,10,40,1], "negative_extent"), ([0,0,float('nan'),10,20,1], "nonfinite_record"), ([0,1,2], "missing_or_extra_coordinates")])
def test_bbox_geometry(box, flag):
    original = list(box)
    result = audit.bbox_geometry(box, 100, 100)
    if flag is None:
        assert result["flags"] == []
    else:
        assert flag in result["flags"]
    assert all((a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b))) for a, b in zip(original, box))


def test_oob_severity_measurement_and_native_track_zero():
    result = audit.bbox_geometry([0,-1,10,9,20,.99], 100, 100)
    assert result["track_id"] == 0
    assert result["magnitude"] == "mild_<=2px"
    assert result["outside_fraction"] == pytest.approx(.1)
    assert audit.bbox_geometry([0,-20,-20,-1,-1,1], 100, 100)["visible_fraction"] == 0


def test_nested_native_boxes():
    assert list(audit.flatten_boxes([[[0,1,2,3,4,.9]], [[1,2,3,4,5,.8]]])) == [[0,1,2,3,4,.9], [1,2,3,4,5,.8]]


def test_phash_identical_and_index_radius_complete():
    image = np.random.default_rng(42).integers(0, 256, (64,64,3), dtype=np.uint8)
    value = audit.phash(image)
    assert (value ^ audit.phash(image.copy())).bit_count() == 0
    for bits in ([0,9,18,27,36,45], [8,17,26,35,44,63]):
        other = value
        for bit in bits:
            other ^= 1 << bit
        assert any(a == b for a,b in zip(audit.hash_blocks(value), audit.hash_blocks(other)))


def test_source_safety():
    with pytest.raises(ValueError):
        audit.safe_output(audit.SOURCE / "labels.csv")
    with pytest.raises(ValueError):
        audit.safe_output(audit.OUTPUT / ".." / "outside.csv")
    assert audit.safe_output(audit.OUTPUT / "ok.csv").parent == audit.OUTPUT.resolve()


def test_complete_group_inventory_and_technical_bias():
    items = {"a": {"parent_sequence": "A1", "label": "sitting"}, "b": {"parent_sequence": "B1", "label": "standing"}}
    membership = {"a": {"native_full": {1: {"train"}}}, "b": {"native_full": {1: {"test"}}}}
    assert audit.shared_groups(items, membership, "parent_sequence") == []
    rows = audit.shared_groups(items, membership, "parent_sequence", only_shared=False)
    assert len(rows) == 2
    assert rows[0]["test_count"] == 0
    assert audit.technical_bias([25,25], [25,25])["effect"] == 0
    assert audit.technical_bias(["FMP4"], ["FMP4"], numeric=False)["effect"] == 0
