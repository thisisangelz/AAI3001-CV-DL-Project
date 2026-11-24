"""Offline tests for the staged Space's split configuration and checkpoint loading."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from imageio_ffmpeg import get_ffmpeg_exe


class SpaceSmokeTest(unittest.TestCase):
    def test_local_sources_and_invalid_hub_revision(self):
        import registry

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory, "local-head.pt").resolve()
            checkpoint.touch()
            self.assertIsNone(registry.weight_status({"action_head": str(checkpoint)}))
            self.assertEqual(registry.resolve_weights({"action_head": str(checkpoint)}),
                             {"action_head": str(checkpoint)})
        source = {"filename": "head.pt", "repo_id": "team/chimpwatch", "revision": "main"}
        self.assertIn("pinned", registry.weight_status({"action_head": source}))

    def test_selected_pair_resolves_checkpoints_only_when_run_starts(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            sample = root / "sample.mp4"
            subprocess.run([
                get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=10",
                "-frames:v", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sample),
            ], check=True)
            stack.enter_context(patch.dict(os.environ, {
                "CANOPY_RUNTIME": str(root / "runtime"),
                "CHIMPWATCH_MODEL_REPO": "",
                "CHIMPWATCH_MODEL_REVISION": "",
                "CHIMPWATCH_DEVICE": "cpu",
                "HF_TOKEN": "test-token",
            }))

            import app

            config = json.loads((app.ROOT / "models.json").read_text())
            for kind in ("detectors", "classifiers"):
                extra = {**config[kind][0], "id": "alternate", "name": "Alternate"}
                config[kind].append(extra)
            config["classifiers"][-1]["weights"] = {
                **config["classifiers"][-1]["weights"],
                "action_head": {"filename": "alternate.pt"},
            }
            config_path = root / "models.json"
            config_path.write_text(json.dumps(config))
            stack.enter_context(patch.object(app, "MODEL_CONFIG", config_path))

            def mock_download(**kwargs):
                return str(root / kwargs["filename"])

            download = stack.enter_context(patch("huggingface_hub.hf_hub_download", side_effect=mock_download))

            def predict(video, output_dir, profile, progress):
                self.assertEqual(profile["detector"]["weights"]["detector"],
                                 str(root / "chimpact_pose_stage1_augmented.pth"))
                self.assertEqual(profile["classifier"]["weights"]["action_encoder"],
                                 str(root / "privi_original_with_epoch.pth"))
                self.assertTrue(Path(profile["classifier"]["weights"]["thresholds"]).is_file())
                self.assertEqual(profile["detector"]["settings"]["device"], "cpu")
                head = Path(profile["classifier"]["weights"]["action_head"])
                score = 0.95 if head.name == "alternate.pt" else 0.92
                return {"sample_step_seconds": 1.0, "frames": [
                    {"frame_index": 0, "objects": [{
                        "track_id": "1", "bbox": [4, 8, 16, 24], "score": 0.99,
                        "actions": [{"id": 0, "name": "moving", "score": score}],
                    }]},
                    {"frame_index": 10, "objects": []},
                ]}

            stack.enter_context(patch.object(app.model_adapter, "run_inference", side_effect=predict))
            client = stack.enter_context(TestClient(app.app))
            self.assertEqual(client.get("/healthz").json(), {"status": "ok"})
            for identifier in ("detector-select", "classifier-select"):
                self.assertIn(identifier, client.get("/").text)
            config_response = client.get("/api/config").json()
            for kind in ("detectors", "classifiers"):
                self.assertFalse(config_response[kind][0]["ready"])
                self.assertNotIn("weights", config_response[kind][0])
            upload = client.post("/api/videos", headers={"X-Filename": sample.name}, content=sample.read_bytes())
            self.assertEqual(upload.status_code, 201, upload.text)
            self.assertEqual(client.get(upload.json()["url"]).content, sample.read_bytes())
            video_id = upload.json()["id"]
            request = {"video_id": video_id, "detector_id": "baseline", "classifier_id": "baseline"}
            self.assertEqual(client.post("/api/runs", json=request).status_code, 409)
            download.assert_not_called()

            revision = "a" * 40
            stack.enter_context(patch.dict(os.environ, {
                "CHIMPWATCH_MODEL_REPO": "team/chimpwatch",
                "CHIMPWATCH_MODEL_REVISION": revision,
            }))
            config_response = client.get("/api/config").json()
            self.assertTrue(config_response["detectors"][0]["ready"])
            self.assertTrue(config_response["classifiers"][0]["ready"])
            self.assertEqual(client.post("/api/runs", json={**request, "classifier_id": "typo"}).status_code, 404)
            download.assert_not_called()

            for classifier_id, score in (("baseline", 0.92), ("alternate", 0.95)):
                queued = client.post("/api/runs", json={**request, "classifier_id": classifier_id})
                self.assertEqual(queued.status_code, 202, queued.text)
                route = f'/api/runs/{queued.json()["id"]}'
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    job = client.get(route).json()
                    if job["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(job["status"], "completed", job)
                result = client.get(f"{route}/result").json()
                self.assertEqual(result["detector_id"], "baseline")
                self.assertEqual(result["classifier_id"], classifier_id)
                self.assertEqual(result["frames"][0]["objects"][0]["actions"][0]["score"], score)
            self.assertEqual(download.call_count, 6)
            download.assert_any_call(repo_id="team/chimpwatch", revision=revision,
                                     filename="alternate.pt", token="test-token")


if __name__ == "__main__":
    unittest.main()
