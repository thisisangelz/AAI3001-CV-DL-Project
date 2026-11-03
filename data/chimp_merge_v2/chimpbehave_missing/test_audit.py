"""Meaningful geometry/coverage tests without RF-DETR or GPU dependencies."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from audit import (ANALYSIS_DEFAULTS, analyze, build_events, cache_rows, canonical,
                   classify_frame, digest, file_hash, read_csv, write_json)


def prediction(boxes, scores=None):
    return {"boxes": boxes, "scores": scores or [0.9] * len(boxes), "cap_hit": False}


def gt(box=None, status="valid"):
    return {"box": [0, 0, 100, 100] if box is None else box, "status": status,
            "clipping_fraction": 0.0}


class GeometryTests(unittest.TestCase):
    def test_focal_plus_separate_box_is_suspicion(self):
        r = classify_frame(prediction([[0, 0, 100, 100], [150, 0, 220, 90]]), gt(), ANALYSIS_DEFAULTS)
        self.assertEqual(r["case"], "extra_chimp_suspected")
        self.assertEqual(r["outside_detection_count"], 1)

    def test_single_outside_detection_does_not_prove_additional_chimp(self):
        r = classify_frame(prediction([[150, 0, 220, 90]]), gt(), ANALYSIS_DEFAULTS)
        self.assertTrue(r["candidate"])
        self.assertFalse(r["geometric_focal_match"])
        self.assertEqual(r["case"], "single_or_low_confidence_detection_focal_unmatched")

    def test_near_identical_boxes_do_not_count_as_two_chimps(self):
        r = classify_frame(prediction([[0, 0, 100, 100], [1, 1, 101, 101]], [.95, .9]), gt(), ANALYSIS_DEFAULTS)
        self.assertFalse(r["candidate"])
        self.assertEqual(len(r["suppressed_near_duplicates"]), 1)

    def test_nested_boxes_are_ambiguous_not_aggressively_deleted(self):
        r = classify_frame(prediction([[0, 0, 100, 100], [20, 20, 70, 70]]), gt(), ANALYSIS_DEFAULTS)
        self.assertEqual(r["case"], "overlapping_chimp_or_duplicate_uncertain")
        self.assertEqual(r["detection_count"], 2)

    def test_invalid_focal_cannot_establish_a_match(self):
        r = classify_frame(prediction([[0, 0, 100, 100]]), gt(status="large_clipping"), ANALYSIS_DEFAULTS)
        self.assertEqual(r["case"], "focal_annotation_review")
        self.assertFalse(r["geometric_focal_match"])

    def test_no_detection_does_not_assert_empty_scene(self):
        r = classify_frame(prediction([]), gt(), ANALYSIS_DEFAULTS)
        self.assertEqual(r["case"], "no_detection_focal_unverified")

    def test_two_detections_without_focal_match_are_separate_category(self):
        r = classify_frame(prediction([[150, 0, 220, 90], [280, 0, 350, 90]]), gt(), ANALYSIS_DEFAULTS)
        self.assertEqual(r["case"], "multiple_detections_focal_unmatched")

    def test_temporal_runs_keep_single_frame_hits_and_do_not_link_distant_boxes(self):
        def row(index, box):
            return {"video_id": "test", "frame_index": index, "timestamp_seconds": index / 25,
                    "priority": 1, "case": "extra_chimp_suspected",
                    "detections_json": canonical([{"role": "outside_focal_region", "box": box, "score": .9}])}
        rows = [row(1, [100, 0, 150, 50]), row(2, [101, 0, 151, 50]), row(3, [102, 0, 152, 50]),
                row(4, [400, 0, 450, 50])]
        events = build_events(rows, ANALYSIS_DEFAULTS)
        self.assertEqual(len(events), 2)
        self.assertEqual([e["persistent"] for e in events], [1, 0])
        self.assertEqual(json.loads(events[-1]["hit_frames_json"]), [4])


class CoverageTests(unittest.TestCase):
    def test_complete_cache_reanalysis_and_unscanned_are_not_false_negatives(self):
        root = Path(__file__).parent / "_test_work"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            self.assertTrue(Path(temporary).resolve().is_relative_to(root.resolve()))
            project, output = Path(temporary) / "project", Path(temporary) / "outputs"
            project.mkdir(); output.mkdir()
            ann = project / "focal.json"
            write_json(ann, [{"frame_id": i, "track_bboxes": [[[0, 0, 0, 100, 100, .99]]]} for i in range(3)])
            old_hash = file_hash(ann)
            item = {"video_id": "one", "filename": "one.mp4", "parent_recording": "parent", "split": "train",
                    "frame_count": 3, "parent_first_frame": 10, "fps_num": 25, "fps_den": 1,
                    "annotation_path": "focal.json", "annotation_sha256": old_hash, "width": 400, "height": 300}
            other = {**item, "video_id": "two", "filename": "two.mp4"}
            header = {"frame_count": 3, "frame_stride": 1, "video_sha256": "video-hash"}
            path = output / "cache.jsonl"
            rows = []
            for i, boxes in enumerate([[[0, 0, 100, 100]], [[150, 0, 220, 90]], [[0, 0, 100, 100], [150, 0, 220, 90]]]):
                rows.append({**prediction(boxes), "frame_index": i, "timestamp_seconds": i / 25})
            lines = [canonical(r) + "\n" for r in rows]
            footer = {"record_count": 3, "decoded_frames": 3,
                      "records_sha256": hashlib.sha256("".join(lines).encode()).hexdigest()}
            path.write_text(canonical({"header": header}) + "\n" + "".join(lines) + canonical({"complete": footer}) + "\n", encoding="utf-8", newline="\n")
            self.assertEqual(len(cache_rows(path, header)), 3)
            scan = {"inference_id": "test", "identity": {"model": {"checkpoint_sha256": "checkpoint"},
                    "config": {"score_floor": .1, "frame_stride": 1}},
                    "caches": {"one": {"path": path, "header": header, "sha256": file_hash(path)}}}
            first = analyze(project, output, [item, other], scan, copy.deepcopy(ANALYSIS_DEFAULTS), "test")
            second = analyze(project, output, [item, other], scan, copy.deepcopy(ANALYSIS_DEFAULTS), "test")
            self.assertEqual(first["analysis_id"], second["analysis_id"])
            videos = read_csv(first["output_dir"] / "videos.csv")
            self.assertEqual(videos[1]["status"], "not_scanned")
            self.assertEqual(videos[1]["candidate_frame_count"], "")
            self.assertFalse(first["summary"]["all_source_frames_scanned"])
            candidates = read_csv(first["output_dir"] / "candidate_frames.csv")
            self.assertEqual([int(r["frame_index"]) for r in candidates], [1, 2])
            self.assertEqual(file_hash(ann), old_hash)
            # An interrupted cache must never masquerade as completed coverage.
            path.write_text(canonical({"header": header}) + "\n" + lines[0], encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completion footer"):
                cache_rows(path, header)


if __name__ == "__main__":
    unittest.main()
