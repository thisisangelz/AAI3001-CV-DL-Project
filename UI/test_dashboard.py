"""Regression tests for label indexing, geometry and honest sample statistics."""

import copy
import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
import json
from unittest.mock import patch

from analysis import summarize, validate_result


class ObservationContractTests(unittest.TestCase):
    def setUp(self):
        self.video = {"width": 720, "height": 576, "frame_count": 1000, "fps": 25, "duration": 40}
        self.result = {"sample_step_seconds": .4, "frames": [
            {"frame_index": 0, "objects": [{"track_id": "original-uuid", "bbox": [10, 20, 100, 200],
              "score": None, "actions": [{"id": 0, "name": "moving", "score": None},
                                          {"id": 1, "name": "climbing", "score": None}]}]},
            {"frame_index": 10, "objects": [{"track_id": "original-uuid", "bbox": [20, 20, 100, 200],
              "score": .95, "actions": [{"id": 0, "name": "moving", "score": .8}]}]},
        ]}

    def test_zero_is_moving_and_multilabel_time_can_overlap(self):
        result = validate_result(self.result, self.video)
        summary = summarize(result, self.video)
        self.assertEqual(summary["track_count"], 1)
        self.assertEqual(summary["behaviour_count"], 2)
        self.assertEqual(summary["tracks"][0]["actions"]["moving"]["observations"], 2)
        self.assertAlmostEqual(summary["tracks"][0]["actions"]["moving"]["estimated_seconds"], .8)
        self.assertAlmostEqual(summary["tracks"][0]["estimated_visible_seconds"], .8)
        self.assertAlmostEqual(sum(a["estimated_seconds"] for a in summary["actions"]), 1.2)

    def test_shifted_label_is_rejected(self):
        self.result["frames"][0]["objects"][0]["actions"][0]["id"] = 1
        with self.assertRaises(ValueError):
            validate_result(self.result, self.video)

    def test_final_model_can_declare_an_explicit_merged_taxonomy(self):
        for frame in self.result["frames"]:
            frame["objects"][0]["actions"] = [{"id": 0, "name": "locomotion", "score": .8}]
        validate_result(self.result, self.video, action_names=("locomotion", "feeding"))

    def test_duplicate_identity_in_same_frame_is_rejected(self):
        self.result["frames"][0]["objects"].append(copy.deepcopy(self.result["frames"][0]["objects"][0]))
        with self.assertRaises(ValueError):
            validate_result(self.result, self.video)

    def test_sparse_boxes_are_not_interpolated(self):
        result = validate_result(self.result, self.video)
        self.assertEqual(result["frames"][0]["end_frame"], 1)
        self.assertEqual(result["frames"][1]["frame_index"], 10)
        self.assertNotIn(5, range(result["frames"][0]["frame_index"], result["frames"][0]["end_frame"]))

    def test_invalid_bbox_and_nan_are_rejected(self):
        for box in ([100,20,10,200], [0,0,721,576], [0,0,float("nan"),100]):
            result = copy.deepcopy(self.result)
            result["frames"][0]["objects"][0]["bbox"] = box
            with self.subTest(box=box), self.assertRaises(ValueError):
                validate_result(result,self.video)

    def test_empty_detections_do_not_create_an_animal(self):
        result = {"sample_step_seconds": .4, "frames": [{"frame_index": 0, "objects": []}]}
        summary = summarize(validate_result(result,self.video),self.video)
        self.assertEqual(summary["analysed_frames"],1)
        self.assertEqual(summary["track_count"],0)
        self.assertEqual(summary["actions"],[])

    def test_empty_actions_are_not_invented(self):
        for frame in self.result["frames"]:
            frame["objects"][0]["actions"] = []
        summary = summarize(validate_result(self.result,self.video),self.video)
        self.assertEqual(summary["behaviour_count"],0)
        self.assertEqual(summary["track_count"],1)

    def test_track_between_classifier_samples_has_identity_but_no_invented_action(self):
        result={"sample_step_seconds":.4,"frames":[{"frame_index":0,"objects":[]}],
                "overlay_frames":[{"frame_index":5,"objects":[{"track_id":"brief-track", "bbox":[10,20,100,200],
                                       "actions":[],"action_source_frame":None,"action_carried_forward":False}]}]}
        summary=summarize(validate_result(result,self.video),self.video)
        self.assertEqual(summary["track_count"],1)
        self.assertEqual(summary["target_observations"],0)
        self.assertEqual(summary["actions"],[])
        self.assertAlmostEqual(summary["tracks"][0]["estimated_visible_seconds"],.04)

    def test_duration_clips_at_source_end(self):
        self.result["frames"] = [self.result["frames"][0]]
        self.result["frames"][0]["frame_index"] = 999
        summary = summarize(validate_result(self.result,self.video),self.video)
        self.assertAlmostEqual(summary["tracks"][0]["estimated_visible_seconds"],.04)


class JobLifecycleTests(unittest.TestCase):
    def test_unconfigured_profile_cannot_start_inference(self):
        import app
        from fastapi import HTTPException
        unconfigured = {"id": "experimental", "ready": False, "status": "Awaiting model integration"}
        with patch.object(app, "get_video", return_value={"filename": "input.mp4"}), \
             patch.object(app, "profiles", return_value=[unconfigured]):
            with self.assertRaises(HTTPException) as raised:
                app.create_run(app.RunRequest(video_id="demo", detector_id="experimental", classifier_id="baseline"))
        self.assertEqual(raised.exception.status_code, 409)

    def test_detector_and_classifier_choices_are_independent(self):
        import app
        def components(kind):
            return [{"id": name, "name": name, "ready": True, "weights": {kind: name},
                     "settings": {"tracker": "iou"} if kind == "detectors" else {"head": name},
                     "class_names": ["moving"]} for name in ("baseline", "experimental")]
        with patch.object(app, "profiles", side_effect=components):
            first = app.selected_pipeline("baseline", "baseline")
            changed_classifier = app.selected_pipeline("baseline", "experimental")
            changed_detector = app.selected_pipeline("experimental", "baseline")
        self.assertEqual(first["detector"], changed_classifier["detector"])
        self.assertEqual(first["classifier"], changed_detector["classifier"])
        self.assertNotEqual(first["id"], changed_classifier["id"])
        self.assertNotEqual(first["id"], changed_detector["id"])
        self.assertEqual(changed_classifier["settings"]["tracker"], "iou")
        self.assertEqual(changed_classifier["classifier"]["settings"]["head"], "experimental")

    def test_ready_detector_does_not_bypass_unready_classifier(self):
        import app
        from fastapi import HTTPException
        def components(kind):
            return [{"id": "baseline", "ready": kind == "detectors", "status": "Awaiting model integration"}]
        with patch.object(app, "profiles", side_effect=components), self.assertRaises(HTTPException) as raised:
            app.selected_pipeline("baseline", "baseline")
        self.assertEqual(raised.exception.status_code, 409)
        self.assertIn("Classifier:", raised.exception.detail)

    def test_public_configuration_separates_model_types(self):
        import app
        config = app.configuration()
        self.assertGreaterEqual(len(config["detectors"]), 2)
        self.assertGreaterEqual(len(config["classifiers"]), 2)
        self.assertNotIn("weights", config["detectors"][0])
        self.assertNotIn("weights", config["classifiers"][0])

    def test_external_path_cannot_be_requested_as_video_id(self):
        import app
        from fastapi import HTTPException
        for invalid in ("../models.json", "C:/Windows/win.ini", "..\\..\\README.md"):
            with self.subTest(invalid=invalid), self.assertRaises(HTTPException) as raised:
                app.resolve_video(invalid)
            self.assertEqual(raised.exception.status_code, 404)

    def test_adapter_job_persists_a_valid_result_and_progress(self):
        import app
        video = {"id":"test", "filename":"input.mp4", "width":100,"height":100,"fps":25,"frame_count":25,"duration":1}
        profile = {"id":"test", "name":"Test fixture", "class_names":None,
                   "detector":{"id":"detector-a", "name":"Test detector"},
                   "classifier":{"id":"classifier-b", "name":"Test classifier"}}
        job = {"id":"testjob", "video_id":"test", "status":"queued"}
        def fake_adapter(path, output, config, progress):
            progress(50,"Test observation")
            return {"sample_step_seconds":.04,"frames":[{"frame_index":0,"objects":[]}]}
        # Isolated temporary storage: no test output is mixed with dashboard runs.
        with tempfile.TemporaryDirectory(prefix="canopy-test-") as directory:
            root = Path(directory)
            (root/"runs/testjob").mkdir(parents=True)
            with patch.object(app,"RUNTIME",root), patch.object(app,"JOBS",{"testjob":job}), \
                 patch.object(app,"get_video",return_value=video), patch.object(app,"resolve_video",return_value=root/"input.mp4"), \
                 patch.object(app.model_adapter,"run_inference",side_effect=fake_adapter):
                app.execute_job("testjob",profile)
                self.assertEqual(app.get_run("testjob")["status"],"completed")
                result=app.get_result("testjob")
                self.assertEqual(result["summary"]["track_count"],0)
                self.assertEqual(result["model_id"],"test")
                self.assertEqual(result["detector_id"],"detector-a")
                self.assertEqual(result["classifier_id"],"classifier-b")
                self.assertTrue((root/"runs/testjob/job.json").is_file())
                self.assertTrue((root/"runs/testjob/result.json").is_file())


class BaselineAdapterTests(unittest.TestCase):

    def test_default_registries_process_the_full_video_every_frame(self):
        root = Path(__file__).resolve().parent.parent
        paths = [root / "UI/models.json", root / "deployment/space/models.json"]
        for path in paths:
            if not path.exists():  # A staged bundle contains only the copied UI registry.
                continue
            registry = json.loads(path.read_text(encoding="utf-8"))
            for detector in registry["detectors"]:
                if not detector["enabled"]:
                    continue
                with self.subTest(registry=str(path), detector=detector["id"]):
                    self.assertIsNone(detector["settings"]["max_samples"])
                    self.assertEqual(detector["settings"]["frame_stride"], 1)
                    self.assertEqual(detector["settings"]["tracking_stride"], 1)

    def test_classifier_cadence_does_not_shorten_the_calibrated_tracker_lifetime(self):
        import model_adapter
        for action_stride in (1, 10):
            settings = {"frame_stride": action_stride, "tracker_max_missed": 5}
            with self.subTest(action_stride=action_stride):
                self.assertEqual(model_adapter.tracker_missed_updates(settings, 1), 50)
                self.assertEqual(model_adapter.tracker_missed_updates(settings, 2), 25)

    def test_every_frame_uses_its_own_behaviour_and_detection_without_filling_a_miss(self):
        import model_adapter
        detections = [
            SimpleNamespace(frame=i, track_id=1, x1=10+i, y1=20, x2=50+i, y2=70,
                            detection_score=.95)
            for i in (0, 1, 3)
        ]
        samples = [
            {"frame_index": i, "objects": ([{"track_id": "1", "bbox": [10+i, 20, 50+i, 70],
                "score": .95, "actions": [
                {"id": label, "name": name, "score": .9}]}] if i != 2 else [])}
            for i, label, name in [(0, 0, "moving"), (1, 2, "resting"),
                                    (2, 0, "moving"), (3, 1, "climbing")]
        ]
        overlays = model_adapter.tracking_observations(detections, samples, range(4), 1)
        self.assertEqual(overlays[2]["objects"], [])
        for i, label in [(0, "moving"), (1, "resting"), (3, "climbing")]:
            obj = overlays[i]["objects"][0]
            self.assertEqual(obj["bbox"], [10+i, 20, 50+i, 70])
            self.assertEqual(obj["actions"][0]["name"], label)
            self.assertEqual(obj["action_source_frame"], i)
            self.assertFalse(obj["action_carried_forward"])
        video = {"width": 100, "height": 100, "frame_count": 4, "fps": 25, "duration": .16}
        result = validate_result({"sample_step_seconds": .04, "frames": samples,
                                  "overlay_frames": overlays}, video)
        summary = summarize(result, video)
        self.assertEqual(summary["target_observations"], 3)
        self.assertAlmostEqual(summary["tracks"][0]["estimated_visible_seconds"], .12)

    def test_tracking_boxes_move_between_classifier_samples_without_inflating_actions(self):
        import model_adapter
        detections=[SimpleNamespace(frame=i,track_id=1,x1=10+i,y1=20,x2=100+i,y2=200,
                                    detection_score=.95) for i in range(10)]
        classified=[{"frame_index":0,"objects":[{"track_id":"1","bbox":[10,20,100,200],"score":.95,
                      "actions":[{"id":0,"name":"moving","score":.8}]}]}]
        overlays=model_adapter.tracking_observations(detections,classified,range(10),10)
        self.assertEqual(overlays[5]["objects"][0]["bbox"][0],15)
        self.assertEqual(overlays[5]["objects"][0]["action_source_frame"],0)
        self.assertTrue(overlays[5]["objects"][0]["action_carried_forward"])
        video={"width":720,"height":576,"frame_count":100,"fps":25,"duration":4}
        result=validate_result({"sample_step_seconds":.4,"frames":classified,"overlay_frames":overlays},video)
        summary=summarize(result,video)
        self.assertEqual(summary["analysed_frames"],1)
        self.assertEqual(summary["actions"][0]["observations"],1)
        self.assertAlmostEqual(summary["actions"][0]["estimated_seconds"],.4)
        self.assertAlmostEqual(summary["tracks"][0]["estimated_visible_seconds"],.4)

    def test_carried_labels_expire_and_do_not_transfer_to_another_track(self):
        import model_adapter
        detections=[SimpleNamespace(frame=i,track_id=track,x1=10,y1=20,x2=100,y2=200,detection_score=.95)
                    for i,track in [(0,1),(5,2),(10,1)]]
        samples=[{"frame_index":0,"objects":[{"track_id":"1","actions":[{"id":0,"name":"moving","score":.8}]}]}]
        overlays=model_adapter.tracking_observations(detections,samples,range(11),10)
        self.assertEqual(overlays[1]["objects"],[])  # No invented box on a missed frame.
        self.assertEqual(overlays[5]["objects"][0]["actions"],[])
        self.assertEqual(overlays[10]["objects"][0]["actions"],[])
        self.assertIsNone(overlays[10]["objects"][0]["action_source_frame"])

    def test_invalid_dense_box_is_rejected(self):
        video={"width":100,"height":100,"frame_count":10,"fps":25,"duration":.4}
        result={"sample_step_seconds":.4,"frames":[],"overlay_frames":[{"frame_index":1,"objects":[
            {"track_id":"1","bbox":[0,0,200,100],"actions":[]}]}]}
        with self.assertRaises(ValueError):
            validate_result(result,video)

    def test_calibrated_moving_survives_and_empty_sampled_frames_remain(self):
        import model_adapter
        row = SimpleNamespace(frame=10, track_id=7, x1=10, y1=20, x2=100, y2=200,
                              detection_score=.95, actions="moving|climbing",
                              probabilities_json=json.dumps({"moving":.8,"climbing":.7}))
        result = model_adapter.observations([row], [0,10,20], ("moving","climbing"))
        self.assertEqual([f["frame_index"] for f in result],[0,10,20])
        self.assertEqual(result[0]["objects"],[])
        self.assertEqual(result[2]["objects"],[])
        obj=result[1]["objects"][0]
        self.assertEqual(obj["track_id"],"7")
        self.assertEqual([a["id"] for a in obj["actions"]],[0,1])
        self.assertEqual(obj["probabilities"]["moving"],.8)
        self.assertNotIn("keypoints",obj)

    def test_missing_thresholds_keep_classifier_unavailable(self):
        import app
        config={"classifiers":[{"id":"baseline","name":"Baseline","enabled":True,"adapter":"privi_mean",
                                "weights":{"action_encoder":__file__,"action_head":__file__},"settings":{}}]}
        with tempfile.TemporaryDirectory(prefix="canopy-config-test-") as folder:
            path=Path(folder)/"models.json"
            path.write_text(json.dumps(config),encoding="utf-8")
            with patch.object(app,"MODEL_CONFIG",path):
                model=app.profiles("classifiers")[0]
        self.assertFalse(model["ready"])
        self.assertIn("calibration",model["status"])

    def test_unknown_adapter_cannot_be_enabled_by_providing_a_file(self):
        import model_adapter
        self.assertIsNone(model_adapter.required_weights("detectors","custom"))
        self.assertIsNone(model_adapter.required_weights("classifiers","unimplemented"))
        self.assertIn("thresholds",model_adapter.required_weights("classifiers","privi_mean"))


if __name__ == "__main__":
    unittest.main()
