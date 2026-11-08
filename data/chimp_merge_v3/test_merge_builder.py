"""Regression checks for meaningful merge failure modes; run with unittest.

The tiny MP4 fixtures contain sample tables for metadata tests, not decodable
video. Real-pixel review is deliberately separate from these structural tests.
"""
from __future__ import annotations

import copy
import collections
import csv
from fractions import Fraction
import json
from pathlib import Path
import struct
import tempfile
import unittest

from merge_core import (
    CA_LABELS, CA_TRAIN, behavior_targets, clipped_box, sampled_window,
    supported_crop, json_text, sha_file, apply_corrections, video_timing,
)
from merge_build import DEFAULT_CONFIG, build_dataset, read_build_table, write_json
from split_policy import apply_panaf_groups, component_inventory, solve_source
from split_policy import load_conditions


def atom(kind, data):
    return struct.pack(">I4s", len(data) + 8, kind) + data


def fake_mp4(path, tag, fps=25, count=40, ctts=False, leading_empty=False):
    scale = fps * 1000
    mvhd = struct.pack(">B3xIIII", 0, 0, 0, 1000, count * 1000 // fps)
    mdhd = struct.pack(">B3xIIII", 0, 0, 0, scale, count * 1000)
    matrix = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824)
    tkhd = bytes(40) + matrix + struct.pack(">II", 720 * 65536, 576 * 65536)
    table = atom(b"stts", struct.pack(">IIII", 0, 1, count, 1000))
    table += atom(b"stsz", struct.pack(">III", 0, 0, count))
    if ctts:
        # Pairwise decode order reversal, offset back to nonnegative PTS.
        offsets = [2000 if i % 2 == 0 else 0 for i in range(count)]
        table += atom(b"ctts", struct.pack(">II", 0, count) + b"".join(struct.pack(">II", 1, o) for o in offsets))
    media = atom(b"mdhd", mdhd) + atom(b"hdlr", bytes(8) + b"vide")
    media += atom(b"minf", atom(b"stbl", table))
    edit = b""
    if leading_empty:
        edit = atom(b"edts", atom(b"elst", struct.pack(">II", 0, 2) +
                    struct.pack(">Iihh", 125, -1, 1, 0) +
                    struct.pack(">Iihh", count * 1000 // fps, 1000 if ctts else 0, 1, 0)))
    movie = atom(b"mvhd", mvhd) + atom(b"trak", atom(b"tkhd", tkhd) + edit + atom(b"mdia", media))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(atom(b"free", tag.encode()) + atom(b"moov", movie))


def fixture(data, workspace):
    ca = data / "ChimpACT_release_v1"
    (ca / "splits").mkdir(parents=True)
    (ca / "labels").mkdir()
    (ca / "action_list.txt").write_text("\n".join(f'item {{ name: "{label}" id: {i+1} }}' for i, label in enumerate(CA_LABELS)))
    for split, filename in [("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")]:
        name = f"animal_{split}_clip_0_60"
        (ca / "splits" / filename).write_text(name + ".mp4\n")
        fake_mp4(ca / "videos_full" / (name + ".mp4"), name, count=60)
        images, annotations = [], []
        for frame in range(0, 60, 10):
            images.append({"id": frame, "width": 720, "height": 576,
                           "file_name": f"{name}/images/{frame//10:06d}.jpg", "box_cnt": 3})
            for chimp, label in enumerate([0, 1, 2]):
                annotations.append({"id": frame * 3 + chimp, "image_id": frame,
                                    "bbox_id": 23 if chimp < 2 else 2,
                                    "bbox_id_ori": f"appearance-{chimp}",
                                    "bbox": [10 + chimp * 100 + frame, 20, 50, 50], "behaviors": [label]})
        write_json(ca / "labels" / (name + ".json"), {"images": images, "annotations": annotations})
    # All original labels say train: v3 must still create three new partitions.
    (ca/'splits/train.csv').write_text(''.join(f'animal_{s}_clip_0_60.mp4\n' for s in ('train','validation','test')))
    (ca/'splits/val.csv').write_text('')
    (ca/'splits/test.csv').write_text('')
    cb = data / "chimpbehave"
    (cb / "bboxes").mkdir(parents=True)
    rows = []
    labels = ["sitting", "standing", "walking", "running", "climbing_up", "climbing_down", "hanging"]
    for group in range(5):
        for class_id, label in enumerate(labels):
            first = class_id * 100
            stem = f"Animal{group}_{first}_{first+39}"
            fake_mp4(cb / "original" / (stem + ".mp4"), stem)
            write_json(cb / "bboxes" / (stem + "_bboxes.json"), [
                {"frame_id": i, "track_bboxes": [[[0, 20 + i, 30, 80 + i, 100, 0.9]]]} for i in range(40)])
            rows.append({"new_filename_with_ext": stem + ".mp4", "class": label, "class_id": class_id})
    with (cb / "labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows + rows[:1])
    pa = data / "PanAf500_chimp"
    for split in ("train", "val", "test", "holdout"):
        name = "pan_" + split
        fake_mp4(pa / "videos" / (name + ".mp4"), name, fps=24, count=48, ctts=True)
        write_json(pa / "annotations" / ('train' if split=='holdout' else split) / (name + ".json"), {
            "video": name, "video_contains_gorilla": False,
            "annotations": [{"frame_id": i + 1, "detections": [
                {"ape_id": chimp, "species": "chimpanzee", "behaviour": label,
                 "bbox": [20 + chimp * 100, 30, 80 + chimp * 100, 100]}
                for chimp, label in enumerate(["walking", "climbing_up", "sitting"])]} for i in range(48)]})
    (pa / "manifests").mkdir()
    (pa / "manifests" / "source_integrity_manifest.csv").write_text("source_file,sha256_after\n")
    refs = workspace / "references" / "chimpbehave"
    refs.mkdir(parents=True)
    (refs / "source_file_fingerprints.csv").write_text("path,size,sha256\n")
    inputs=workspace/'inputs'
    inputs.mkdir()
    with (inputs/'panaf_recording_groups.csv').open('w',newline='') as stream:
        fields=['video_id','split_eligibility','viewpoint_group_id','recommended_split_block_id','assignment_status',
                'reference_video_id','group_size','recommended_split_block_size']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for split in ('train','val','test','holdout'):
            name='pan_'+split;eligible=split!='holdout'
            writer.writerow(dict(zip(fields,[name,'ELIGIBLE' if eligible else 'HOLDOUT',name if eligible else '',
                name if eligible else '','synthetic_review',name if eligible else '',1 if eligible else '',1 if eligible else ''])))


class TaskRules(unittest.TestCase):
    def test_leading_empty_edit_and_b_frame_pts_do_not_create_fake_frames(self):
        test_root = Path(__file__).parent / "_test_work"
        test_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(test_root.resolve()))
            path = Path(temp) / "lead_in.mp4"
            fake_mp4(path, "timing", fps=24, count=48, ctts=True, leading_empty=True)
            meta = video_timing(path)
            self.assertEqual(meta["frame_count"], 48)
            self.assertEqual(meta["pts"], [1000 * i for i in range(48)])
            self.assertEqual(meta["leading_empty_edit_seconds"], 0.125)

    def test_rare_label_does_not_invent_motion_or_delete_other_supervision(self):
        t = behavior_targets("chimpact", ["begging", "touching"])
        self.assertIsNone(t["motion_target"])
        self.assertEqual(t["native_target"][CA_TRAIN.index("touching")], 1)
        self.assertEqual(len(t["native_target"]), 16)
        self.assertEqual(sum(behavior_targets("chimpact", ["begging"])["native_target"]), 0)
        self.assertEqual(sum(behavior_targets("chimpact", [])["native_known_mask"]), 0)

    def test_single_label_task_is_not_positive_only_global_bce(self):
        t = behavior_targets("chimpbehave", ["walking"])
        self.assertEqual(t["native_target"], 2)
        self.assertEqual(t["motion_target"], 0)
        self.assertEqual(t["native_task"], "chimpbehave_native")

    def test_conflicting_motion_masks_only_motion(self):
        t = behavior_targets("chimpact", ["moving", "resting", "touching"])
        self.assertEqual(t["motion_eligible"], 0)
        self.assertEqual(t["native_eligible"], 1)
        self.assertEqual(sum(t["native_target"]), 3)

    def test_sampling_same_time_scale_and_exact_target_across_fps(self):
        for fps in (24, 25, 50):
            meta = {"pts": list(range(fps * 4)), "timescale": fps}
            w, reason = sampled_window(meta, fps * 2, DEFAULT_CONFIG)
            self.assertIsNone(reason)
            self.assertEqual(w["indices"][8], fps * 2)
            self.assertEqual(len(set(w["indices"])), 16)
            self.assertLessEqual(abs(Fraction(w["pts"][-1] - w["pts"][0], fps) - Fraction(3, 4)), Fraction(1, fps))
            self.assertEqual(sampled_window(meta, 0, DEFAULT_CONFIG)[1], "video_boundary")

    def test_crop_never_extrapolates_or_bridges_sparse_gap(self):
        obs = [{"frame_index": 0, "clipped_bbox": [0, 0, 20, 20]},
               {"frame_index": 10, "clipped_bbox": [100, 0, 120, 20]}]
        meta = {"width": 200, "height": 100}
        crop, reason = supported_crop(obs, [0, 5, 10], meta, 10, 0)
        self.assertIsNone(reason)
        self.assertLessEqual(crop["bbox"][0], 0)
        self.assertGreaterEqual(crop["bbox"][2], 120)
        self.assertEqual(supported_crop(obs, [5, 11], meta, 10, 0)[1], "track_boundary")
        obs[1]["frame_index"] = 20
        self.assertEqual(supported_crop(obs, [10], meta, 10, 0)[1], "unsupported_track_gap")

    def test_clipping_does_not_accept_empty_or_reversed_boxes(self):
        self.assertIsNone(clipped_box([4, 3, 2, 10], 100, 100)[0])
        self.assertIsNone(clipped_box([110, 0, 120, 10], 100, 100)[0])
        self.assertEqual(clipped_box([-10, 0, 10, 10], 100, 100), ([0.0, 0.0, 10.0, 10.0], 0.5))

    def test_deleting_a_box_does_not_silently_make_complete_background(self):
        spec = {"video_uid": "chimpact/example", "source": "chimpact", "annotation_sha256": "abc"}
        frames = {0: {"scope": "full_scene_candidate", "coverage_quarantined": False}}
        instances = [{"instance_uid": "box-a", "frame_index": 0, "deleted": False,
                      "bbox_xyxy": [10, 10, 30, 30], "native_labels": ["moving"],
                      "track_local_id": "appearance-a"}]
        patch = {"patch_id": "remove-duplicate", "status": "approved", "author": "reviewer",
                 "reason": "reviewed deletion", "base_annotation_sha256": "abc",
                 "operation": "delete_instance", "instance_uid": "box-a",
                 "expected": {"bbox_xyxy": [10, 10, 30, 30]}}
        apply_corrections(spec, {"frame_count": 40}, frames, instances, [patch])
        self.assertTrue(instances[0]["deleted"])
        self.assertTrue(frames[0]["coverage_quarantined"])


class FullBuild(unittest.TestCase):
    def test_reproducibility_frozen_splits_corrections_and_source_protection(self):
        test_root = Path(__file__).parent / "_test_work"
        test_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(test_root.resolve()))
            data = Path(temp) / "data"
            workspace = data / "chimp_merge_v3"
            fixture(data, workspace)
            config = copy.deepcopy(DEFAULT_CONFIG)
            config.update(required_action_classes=CA_TRAIN[:3], require_condition_metadata=False, split_search_candidates=40)
            native_before = {p.relative_to(data).as_posix(): sha_file(p) for p in data.rglob("*")
                             if p.is_file() and not p.is_relative_to(workspace)}
            first = build_dataset(data, workspace, config, verbose=False)
            second = build_dataset(data, workspace, config, verbose=False)
            self.assertEqual(first["build_id"], second["build_id"])
            self.assertTrue(second["identical_to_existing"])
            lock_before = (workspace / "inputs" / "split_manifest.json").read_bytes()
            collisions = read_build_table(first, "SELECT COUNT(*) AS n FROM issues WHERE code='ambiguous_numeric_identity'")[0]["n"]
            self.assertGreater(collisions, 0)
            self.assertEqual(read_build_table(first, "SELECT COUNT(*) AS n FROM instances WHERE deleted=0")[0]["n"], 54 + 1400 + 576)
            self.assertEqual(read_build_table(first,"SELECT split FROM videos WHERE native_video_id='pan_holdout'")[0]['split'],'holdout')
            for name in ['detection_frames','tracking_observations','behavior_native','behavior_motion','behavior_action16']:
                with (first['output_dir']/'views'/f'{name}.csv').open(newline='') as stream:
                    self.assertNotIn('holdout',{r['split'] for r in csv.DictReader(stream)})
            self.assertEqual(len(first['summary']['action16_coverage']),9)
            original=read_build_table(first,"SELECT DISTINCT native_split FROM videos WHERE source_id='chimpact'")
            new=read_build_table(first,"SELECT DISTINCT split FROM videos WHERE source_id='chimpact'")
            self.assertEqual(original,[{'native_split':'train'}])
            self.assertEqual({r['split'] for r in new},{'train','validation','test'})
            record = read_build_table(first, """SELECT i.instance_uid,i.native_labels_json,v.video_uid,v.annotation_sha256
              FROM instances i JOIN frames f USING(frame_uid) JOIN videos v USING(video_uid)
              WHERE v.source_id='chimpact' ORDER BY i.instance_uid LIMIT 1""")[0]
            write_json(workspace / "inputs" / "corrections.json", {"schema_version": 1, "patches": [{
                "patch_id": "review-001", "status": "approved", "author": "test reviewer", "reason": "verified annotation correction",
                "video_uid": record["video_uid"], "base_annotation_sha256": record["annotation_sha256"],
                "operation": "update_instance", "instance_uid": record["instance_uid"],
                "expected": {"native_labels": json.loads(record["native_labels_json"])},
                "changes": {"native_labels": ["moving", "touching"]}}]})
            revised = build_dataset(data, workspace, config, verbose=False)
            self.assertNotEqual(first["build_id"], revised["build_id"])
            self.assertEqual(lock_before, (workspace / "inputs" / "split_manifest.json").read_bytes())
            native_after = {p.relative_to(data).as_posix(): sha_file(p) for p in data.rglob("*")
                            if p.is_file() and not p.is_relative_to(workspace)}
            self.assertEqual(native_before, native_after)
            write_json(workspace / "inputs" / "related_videos.json", {
                "schema_version": 1, "panaf_event_screening_complete": False,
                "links": [{"videos": ["panaf500_chimp/pan_train", "panaf500_chimp/pan_test"],
                           "reason": "synthetic verified shared event", "reviewer": "test reviewer"}]})
            with self.assertRaisesRegex(ValueError, "crosses frozen splits"):
                build_dataset(data, workspace, config, verbose=False)
            write_json(workspace / "inputs" / "related_videos.json", {
                "schema_version": 1, "panaf_event_screening_complete": False, "links": []})
            patches = json.loads((workspace / "inputs" / "corrections.json").read_text())
            patches["patches"][0]["base_annotation_sha256"] = "0" * 64
            write_json(workspace / "inputs" / "corrections.json", patches)
            with self.assertRaisesRegex(ValueError, "Stale annotation correction"):
                build_dataset(data, workspace, config, verbose=False)


class SplitConstraints(unittest.TestCase):
    def test_missing_real_condition_measurements_fail_closed(self):
        test_root=Path(__file__).parent/'_test_work';test_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temp:
            with self.assertRaisesRegex(ValueError,'Generate inputs/video_conditions.csv'):
                load_conditions([],Path(temp),required=True)
    def test_impossible_class_coverage_fails_without_relaxation(self):
        metrics=collections.defaultdict(collections.Counter)
        names=['chimpact/a','chimpact/b','chimpact/c']
        for name in names:metrics[name]['volume/videos']=1
        metrics[names[0]]['action/moving']=1
        config=copy.deepcopy(DEFAULT_CONFIG)
        config.update(required_action_classes=['moving'],split_search_candidates=4)
        with self.assertRaisesRegex(ValueError,'Cannot cover action/moving'):
            solve_source('chimpact',names,{},metrics,config)

    def test_exact_duplicates_and_conservative_blocks_are_indivisible(self):
        specs=[dict(video_uid='panaf500_chimp/'+str(i),source='panaf500_chimp',group='g'+str(i),
                    split_block='block'+str(i//2),video_sha256='hash'+str(i),split_eligible=True) for i in range(4)]
        specs[2]['video_sha256']=specs[0]['video_sha256']
        comp,members,holdouts=component_inventory(specs,{'links':[]})
        self.assertEqual(len(members),1)
        specs[3]['split_eligible']=False
        comp,members,holdouts=component_inventory(specs,{'links':[]})
        self.assertEqual(holdouts,{comp.find('g0')})

    def test_stale_panaf_group_size_is_rejected(self):
        test_root=Path(__file__).parent/'_test_work';test_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as temp:
            data=Path(temp)/'data';workspace=data/'chimp_merge_v3';fixture(data,workspace)
            from merge_core import discover
            specs,_,_=discover(data)
            path=workspace/'inputs/panaf_recording_groups.csv'
            text=path.read_text().replace('pan_train,1,1','pan_train,2,1')
            path.write_text(text)
            with self.assertRaisesRegex(ValueError,'Stale PanAf group_size'):
                apply_panaf_groups(specs,workspace)


if __name__ == "__main__":
    unittest.main()
