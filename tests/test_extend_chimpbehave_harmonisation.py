"""Incremental export and proposal safeguards; no network or real dataset writes."""
import json

from scripts import extend_chimpbehave_harmonisation as ext


def test_native_zero_label_track_and_outside_box_survive():
    label = dict(new_filename_with_ext="Kume5_75_91.mp4", **{"class":"sitting", "class_id":"0"})
    frames = [{"frame_id":0, "track_bboxes":[[[0.0,-2.5,10.0,101.2,90.0,0.95]]]}]
    inv = dict(width="100", height="100", fps="25", source_video_path="data/chimpbehave/original/Kume5_75_91.mp4")
    rows = list(ext.canonical_rows(label, 1023, 10, 2, frames, inv, {}, "native.json"))
    row = rows[0]
    assert row["original_action_id"] == 0 and row["track_id"] == 0.0
    assert row["original_action"] == "sitting"  # Never confuse with another dataset's raw zero.
    assert row["bbox_x1"] == -2.5 and row["bbox_x2"] == 101.2
    assert row["bbox_out_of_bounds"] is True
    assert row["duplicate_source_row"] is True and row["duplicate_of_source_row"] == 10
    assert row["individual_id"] == "" and row["split"] == ""
    assert row["official_fold"] == "[]"  # No invented fold for unmatched/trailing frames.
    assert json.loads(row["source_bbox_payload"]) == frames[0]["track_bboxes"][0][0]


def test_duplicate_label_occurrences_expand_without_deduplication():
    label = dict(new_filename_with_ext="v.mp4", **{"class":"walking", "class_id":"2"})
    frames = [{"frame_id":i, "track_bboxes":[[[0,1,2,3,4,0.9]]]} for i in range(2)]
    inv = dict(width=100, height=100, fps=25, source_video_path="v.mp4")
    a = list(ext.canonical_rows(label, 1, None, 2, frames, inv, {}, "bbox.json"))
    b = list(ext.canonical_rows(label, 2, 1, 2, frames, inv, {}, "bbox.json"))
    assert len(a+b) == 4
    assert all(r["source_key_has_duplicate_rows"] for r in a+b)
    assert not any(r["duplicate_source_row"] for r in a)
    assert all(r["duplicate_source_row"] for r in b)


def test_fold_membership_is_frame_specific_not_parent_union():
    label = dict(new_filename_with_ext="v.mp4", **{"class":"walking", "class_id":"2"})
    frames = [{"frame_id":i, "track_bboxes":[[[0,1,2,3,4,0.9]]]} for i in [0,20,21]]
    inv = dict(width=100, height=100, fps=25, source_video_path="v.mp4")
    fold_frames = {"v.mp4":{0:("v_walking_clip_0_19.mp4",["CB_train_cv1"]),20:("v_walking_clip_20_39.mp4",["CB_test_cv1"])}}
    rows = list(ext.canonical_rows(label, 1, None, 1, frames, inv, fold_frames, "bbox.json"))
    assert json.loads(rows[0]["official_fold"]) == ["CB_train_cv1"]
    assert json.loads(rows[1]["official_fold"]) == ["CB_test_cv1"]
    assert json.loads(rows[2]["official_fold"]) == []


def test_hanging_reuses_separate_baseline_candidate_not_climbing():
    baseline = [dict(common_action="vertical_locomotion",PanAf500_source_labels='["climbing_up","climbing_down"]'),
                dict(common_action="PanAf500::hanging",PanAf500_source_labels='["hanging"]')]
    assert ext.candidate_for("hanging", baseline) == "PanAf500::hanging"


def test_missing_grooming_is_unknown_not_negative(tmp_path, monkeypatch):
    monkeypatch.setattr(ext,"OUT",tmp_path)
    taxonomy = [dict(dataset="ChimpACT",original_action="grooming"),dict(dataset="PanAf500",original_action="walking")]
    candidates = [dict(common_action="ChimpACT::grooming",ChimpACT_source_labels='["grooming"]',PanAf500_source_labels='[]',ChimpBehave_source_labels='[]',recommendation="ACCEPT")]
    rows = ext.availability(taxonomy,candidates,dict(action_counts={"walking":2}))
    row = next(r for r in rows if r["behaviour_id"] == "ChimpACT::grooming")
    assert row["ChimpBehave"] == "not annotated"
    assert "never false" in row["missing_label_policy"]


def test_ood_prefix_does_not_change_sequence_identity():
    assert ext.parse_miniclip("../cropped_chimpBehave/Benga1_364_778_sitting_clip_0_19.mp4") == ("Benga1_364_778.mp4","sitting",0,19)


def test_canonical_has_no_applied_common_target():
    assert "common_action" not in ext.CANONICAL
    assert "model_class_index" not in ext.CANONICAL


def test_extension_copies_prior_fields_and_adds_only_native_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(ext, "OUT", tmp_path)
    monkeypatch.setattr(ext, "CB", tmp_path)
    actions = ["sitting", "standing", "walking", "hanging", "climbing_up", "climbing_down", "running"]
    ext.table(tmp_path / "labels.csv", [{"class":a,"class_id":i} for i,a in enumerate(actions)])
    prior = [dict(dataset="ChimpACT",original_action="moving",raw_action_id="0",original_definition_if_available="prior evidence",number_of_instances="9")]
    prior += [dict(dataset="PanAf500",original_action=a,raw_action_id="",original_definition_if_available="",number_of_instances="10") for a in actions]
    definitions = [("horizontal_locomotion",["walking","running"]), ("vertical_locomotion",["climbing_up","climbing_down"]),
                   ("stationary_posture",["sitting","standing"]),("PanAf500::hanging",["hanging"])]
    baseline = [dict(common_action=name,ChimpACT_source_labels="[]",PanAf500_source_labels=json.dumps(labels),
        ChimpACT_sample_count="0",PanAf500_sample_count="20",combined_sample_count="20",
        datasets_contributing="PanAf500",semantic_confidence="baseline",known_limitations="unchanged",status="prior") for name,labels in definitions]
    stats = dict(action_counts={a:3 for a in actions},unique_frame_action_counts={a:2 for a in actions},
        action_video_counts={a:1 for a in actions},action_fold_counts={a:{"CB_train_cv1":3} for a in actions})
    comparisons, extended, candidates = ext.extend_taxonomy(stats,prior,baseline)
    for old,new in zip(prior,extended):
        assert all(new[k] == v for k,v in old.items())
    sitting = next(r for r in extended if r["dataset"] == "ChimpBehave" and r["original_action"] == "sitting")
    assert sitting["original_action_id"] == 0 and sitting["model_class_index"] == ""
    assert sitting["train_count"] == ""  # CV is not a fixed train split.
    vertical = next(r for r in candidates if r["common_action"] == "vertical_locomotion")
    assert "hanging" not in json.loads(vertical["ChimpBehave_source_labels"])
    assert vertical["combined_hypothetical_count"] == 26
    assert next(r for r in candidates if r["common_action"] == "stationary_posture")["recommendation"] == "REVIEW"
    assert all(r["mapping_type"] != "exact" for r in comparisons)
