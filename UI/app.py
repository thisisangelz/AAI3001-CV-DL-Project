"""Local-first Canopy dashboard. Run: python UI/app.py (from project root)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
import csv
import io
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
import uuid

import cv2
import imageio_ffmpeg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import model_adapter
from analysis import ACTION_NAMES, summarize, validate_result


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RUNTIME = Path(os.environ.get("CANOPY_RUNTIME", ROOT / "runtime")).resolve()
DATA_ROOT = Path(os.environ.get("CANOPY_DATA_ROOT", PROJECT / "data")).resolve()
MODEL_CONFIG = Path(os.environ.get("CANOPY_MODELS", ROOT / "models.json")).resolve()
MAX_BYTES = int(os.environ.get("CANOPY_MAX_UPLOAD_MB", "500")) * 1024 * 1024
DEMO_STEM = "Azibo_ObsChimp_2015_11_25_d_clip_1000_2000"
DEMO_VIDEO = DATA_ROOT / "ChimpACT_release_v1" / "videos_full" / f"{DEMO_STEM}.mp4"
DEMO_LABELS = DATA_ROOT / "ChimpACT_release_v1" / "labels" / f"{DEMO_STEM}.json"
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="canopy-model")
LOCK = threading.RLock()
PREVIEW_LOCK = threading.Lock()
JOBS = {}
LOGGER = logging.getLogger("canopy")


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def video_metadata(path, video_id, filename):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, _ = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or fps <= 0 or frames <= 0:
            raise ValueError("The file could not be decoded as a video. Try an H.264 MP4.")
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8*i)) & 255) for i in range(4)).lower()
        return {"id": video_id, "filename": filename, "fps": fps, "frame_count": frames, "codec": codec,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "duration": frames / fps,
                "size_bytes": path.stat().st_size, "url": f"/api/videos/{video_id}/source",
                "poster_url": f"/api/videos/{video_id}/poster"}
    finally:
        cap.release()


def ensure_browser_preview(path, metadata):
    """Keep originals intact; cache H.264 playback copies for unsupported codecs."""
    with PREVIEW_LOCK:
        _create_browser_preview(path, metadata)


def _create_browser_preview(path, metadata):
    if metadata["codec"] in {"h264", "avc1", "vp80", "vp90", "av01"}:
        return
    folder = RUNTIME / "preview" / metadata["id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "preview.mp4"
    if target.is_file():
        return
    temporary = folder / "preview.partial.mp4"
    LOGGER.info("Creating browser-compatible preview for %s", metadata["filename"])
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
                        "-y", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "2",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-fps_mode", "passthrough",
                        "-movflags", "+faststart", str(temporary)], check=True, capture_output=True, timeout=900)
        check = video_metadata(temporary, metadata["id"], metadata["filename"])
        if check["frame_count"] != metadata["frame_count"] or abs(check["fps"]-metadata["fps"]) > .01:
            raise ValueError("Playback preview changed source frame timing; preview rejected.")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def resolve_video(video_id):
    if video_id == "demo" and DEMO_VIDEO.is_file():
        return DEMO_VIDEO
    if not re.fullmatch(r"[a-f0-9]{32}", video_id):
        raise HTTPException(404, "Video not found.")
    folder = RUNTIME / "videos" / video_id
    matches = list(folder.glob("source.*")) if folder.is_dir() else []
    if len(matches) != 1:
        raise HTTPException(404, "Video not found. Upload it again.")
    return matches[0]


def get_video(video_id):
    path = resolve_video(video_id)
    if video_id == "demo":
        return video_metadata(path, "demo", f"{DEMO_STEM}.mp4")
    return json.loads((path.parent / "metadata.json").read_text(encoding="utf-8"))


def profiles(kind):
    """Independent detector/classifier registries, with separate readiness checks."""
    config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    rows = []
    for item in config[kind]:
        row = dict(item)
        weights = {k: str((ROOT / v).resolve()) if v else None for k, v in item["weights"].items()}
        row["weights"] = weights
        if not item["enabled"]:
            reason = "Awaiting model integration"
        elif model_adapter.required_weights(kind, item["adapter"]) is None:
            reason = "Awaiting inference adapter"
        elif any(not weights.get(k) for k in model_adapter.required_weights(kind, item["adapter"])):
            reason = "Add all required checkpoint/calibration paths"
        elif any(v and not Path(v).is_file() for v in weights.values()):
            reason = "A configured checkpoint is missing"
        else:
            reason = None
        row.update(ready=reason is None, status=reason or "Ready")
        rows.append(row)
    return rows


def selected_pipeline(detector_id, classifier_id):
    selected = {}
    for kind, component_id in (("detectors", detector_id), ("classifiers", classifier_id)):
        component = next((p for p in profiles(kind) if p["id"] == component_id), None)
        label = "Detector" if kind == "detectors" else "Classifier"
        if component is None:
            raise HTTPException(404, f"Unknown {label.lower()} model.")
        if not component["ready"]:
            raise HTTPException(409, f"{label}: {component['status']}. Open Model setup for connection instructions.")
        selected[kind] = component
    detector, classifier = selected["detectors"], selected["classifiers"]
    return {
        "id": f"{detector_id}__{classifier_id}",
        "name": f"{detector['name']} + {classifier['name']}",
        "detector": detector, "classifier": classifier,
        "class_names": classifier.get("class_names"),
        "weights": {**detector["weights"], **classifier["weights"]},
        "settings": dict(detector["settings"]),
    }


@lru_cache(maxsize=1)
def demo_result():
    if not DEMO_VIDEO.is_file() or not DEMO_LABELS.is_file():
        raise HTTPException(404, "Local annotation demo unavailable. Upload your own video to preview it.")
    video = get_video("demo")
    ensure_browser_preview(DEMO_VIDEO, video)
    raw = json.loads(DEMO_LABELS.read_text(encoding="utf-8"))
    images = {image["id"]: image for image in raw["images"]}
    frame_map = {}
    for annotation in raw["annotations"]:
        image = images[annotation["image_id"]]
        # Verified ChimpACT convention: source filename index * 10, NOT image_id.
        frame_index = int(Path(image["file_name"].replace("\\", "/")).stem) * 10
        frame = frame_map.setdefault(frame_index, {"frame_index": frame_index, "objects": []})
        x, y, w, h = annotation["bbox"]
        raw_ids = annotation["behaviors"]
        if any(type(i) is not int or not 0 <= i <= 22 for i in raw_ids):
            raise ValueError("Demo annotations contain an invalid raw action ID.")
        frame["objects"].append({
            "track_id": annotation["bbox_id_ori"], "bbox": [x, y, x+w, y+h], "score": None,
            "actions": [{"id": i, "name": ACTION_NAMES[i], "score": None} for i in sorted(set(raw_ids))],
        })
    result = {"kind": "annotation_demo", "model_id": "annotation-demo", "model_name": "ChimpACT annotation demo",
              "sample_step_seconds": 10 / video["fps"], "frames": sorted(frame_map.values(), key=lambda f: f["frame_index"]),
              "note": "Original dataset annotations, not model predictions. Boxes are shown only "
                      "on their exact annotated frames; no interpolation or identity inference."}
    validate_result(result, video)
    result["summary"] = summarize(result, video)
    result["video"] = video
    return result


def update_job(job_id, **changes):
    with LOCK:
        JOBS[job_id].update(changes)
        save_json(RUNTIME / "runs" / job_id / "job.json", JOBS[job_id])


def execute_job(job_id, profile):
    try:
        update_job(job_id, status="running", progress=1, message="Loading selected pipeline")
        with LOCK:
            job = dict(JOBS[job_id])
        video = get_video(job["video_id"])
        result = model_adapter.run_inference(resolve_video(job["video_id"]), RUNTIME / "runs" / job_id,
                                            profile, lambda percent, message: update_job(
                                                job_id, progress=max(1, min(99, int(percent))), message=str(message)))
        class_names = tuple(profile.get("class_names") or ACTION_NAMES)
        validate_result(result, video, class_names)
        result["class_names"] = class_names
        result.update(kind="model", model_id=profile["id"], model_name=profile["name"], video=video)
        for component in ("detector", "classifier"):
            result[f"{component}_id"] = profile[component]["id"]
            result[f"{component}_name"] = profile[component]["name"]
        result["summary"] = summarize(result, video)
        save_json(RUNTIME / "runs" / job_id / "result.json", result)
        update_job(job_id, status="completed", progress=100, message="Analysis complete")
    except Exception as exc:
        LOGGER.exception("Analysis failed: %s", job_id)
        update_job(job_id, status="failed", message=f"Analysis failed: {str(exc)[:500]}. Check the server terminal for details.")


@asynccontextmanager
async def lifespan(app):
    (RUNTIME / "videos").mkdir(parents=True, exist_ok=True)
    (RUNTIME / "runs").mkdir(parents=True, exist_ok=True)
    for path in (RUNTIME / "runs").glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            JOBS[job["id"]] = job
            if job["status"] in {"queued", "running"}:
                update_job(job["id"], status="interrupted", message="Server restarted. Run the analysis again.")
        except (ValueError, KeyError, OSError):
            LOGGER.warning("Could not restore local run %s", path)
    yield
    EXECUTOR.shutdown(wait=True)


app = FastAPI(title="Canopy · Chimpanzee behaviour workspace", lifespan=lifespan)


@app.get("/api/config")
def configuration():
    def public(kind):
        return [{k: v for k, v in row.items() if k not in {"weights", "settings", "adapter"}} for row in profiles(kind)]
    return {"detectors": public("detectors"), "classifiers": public("classifiers"),
            "demo_available": DEMO_VIDEO.is_file() and DEMO_LABELS.is_file(),
            "max_upload_mb": MAX_BYTES // (1024*1024), "action_names": ACTION_NAMES}


@app.get("/api/demo")
def demo():
    return demo_result()


@app.post("/api/videos", status_code=201)
async def upload(request: Request):
    # Raw binary streaming avoids buffering entire uploads or multipart spooling.
    filename = request.headers.get("x-filename", "video.mp4")
    from urllib.parse import unquote
    filename = Path(unquote(filename).replace("\\", "/")).name[:200]
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".webm", ".m4v"}:
        raise HTTPException(415, "Choose an MP4, MOV, WebM or M4V video.")
    length = request.headers.get("content-length")
    if length:
        try:
            declared_size = int(length)
        except ValueError as exc:
            raise HTTPException(400, "Invalid upload size.") from exc
        if declared_size < 0 or declared_size > MAX_BYTES:
            raise HTTPException(413, "Video exceeds the configured upload limit.")
    video_id = uuid.uuid4().hex
    folder = RUNTIME / "videos" / video_id
    folder.mkdir()
    path = folder / f"source{suffix}"
    size = 0
    try:
        with path.open("wb") as stream:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Video exceeds the configured upload limit.")
                await run_in_threadpool(stream.write, chunk)
        metadata = await run_in_threadpool(video_metadata, path, video_id, filename)
        await run_in_threadpool(ensure_browser_preview, path, metadata)
        save_json(folder / "metadata.json", metadata)
        return metadata
    except BaseException as exc:
        # Only this request's newly created files are removed on failed upload.
        path.unlink(missing_ok=True)
        folder.rmdir()
        if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
            LOGGER.exception("Could not create playback preview")
            raise HTTPException(422, "Could not prepare a browser preview for this codec. Try an H.264 MP4.") from exc
        if isinstance(exc, ValueError):
            raise HTTPException(422, str(exc)) from exc
        raise


@app.get("/api/videos/{video_id}/source")
def source(video_id: str):
    path = resolve_video(video_id)
    cached = RUNTIME / "preview" / video_id / "preview.mp4"
    if cached.is_file():
        path = cached
    media = "video/webm" if path.suffix.lower() == ".webm" else "video/mp4"
    return FileResponse(path, media_type=media)


@app.get("/api/videos/{video_id}")
def video_info(video_id: str):
    return get_video(video_id)


@app.get("/api/videos/{video_id}/poster")
def poster(video_id: str):
    cap = cv2.VideoCapture(str(resolve_video(video_id)))
    try:
        ok, frame = cap.read()
        if not ok:
            raise HTTPException(422, "Could not decode a preview.")
        encoded, buffer = cv2.imencode(".jpg", frame)
        if not encoded:
            raise HTTPException(422, "Could not create a preview.")
        return Response(buffer.tobytes(), media_type="image/jpeg")
    finally:
        cap.release()


class RunRequest(BaseModel):
    video_id: str
    detector_id: str
    classifier_id: str


@app.post("/api/runs", status_code=202)
def create_run(payload: RunRequest):
    video = get_video(payload.video_id)
    profile = selected_pipeline(payload.detector_id, payload.classifier_id)
    with LOCK:
        if any(job["status"] in {"queued", "running"} for job in JOBS.values()):
            raise HTTPException(409, "One analysis is already running. Wait for it to finish.")
        job_id = uuid.uuid4().hex
        folder = RUNTIME / "runs" / job_id
        folder.mkdir()
        JOBS[job_id] = {"id": job_id, "video_id": payload.video_id, "filename": video["filename"],
                        "model_id": profile["id"], "model_name": profile["name"],
                        "detector_id": profile["detector"]["id"], "detector_name": profile["detector"]["name"],
                        "classifier_id": profile["classifier"]["id"], "classifier_name": profile["classifier"]["name"],
                        "status": "queued", "progress": 0, "message": "Waiting to start"}
        save_json(folder / "job.json", JOBS[job_id])
        save_json(folder / "profile.json", profile)
        EXECUTOR.submit(execute_job, job_id, profile)
        return dict(JOBS[job_id])


@app.get("/api/runs")
def runs():
    with LOCK:
        return list(reversed([dict(j) for j in JOBS.values()]))


@app.get("/api/runs/{job_id}")
def get_run(job_id: str):
    with LOCK:
        if job_id not in JOBS:
            raise HTTPException(404, "Run not found.")
        return dict(JOBS[job_id])


@app.get("/api/runs/{job_id}/result")
def get_result(job_id: str):
    job = get_run(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "This analysis is not complete.")
    return json.loads((RUNTIME / "runs" / job_id / "result.json").read_text(encoding="utf-8"))


@app.get("/api/export/{result_id}")
def export(result_id: str, format: str = "csv"):
    result = demo_result() if result_id == "demo" else get_result(result_id)
    if format == "json":
        return Response(json.dumps(result, indent=2), media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="canopy-analysis.json"'})
    if format != "csv":
        raise HTTPException(400, "Choose csv or json.")
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(["source", "model", "detector", "classifier", "video", "track_id", "display_name", "action",
                     "observations", "estimated_seconds", "duration_note"])
    for track in result["summary"]["tracks"]:
        for action, values in track["actions"].items():
            # Formula-safe fields when a future adapter provides external identifiers.
            cells = [result["kind"], result["model_name"], result.get("detector_name", ""), result.get("classifier_name", ""), result["video"]["filename"], track["id"], track["name"],
                     action, values["observations"], round(values["estimated_seconds"], 3), result["summary"]["duration_note"]]
            writer.writerow(["'"+x if isinstance(x, str) and x.startswith(("=", "+", "-", "@")) else x for x in cells])
    return Response(text.getvalue(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="canopy-behaviour-summary.csv"'})


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="dashboard")


if __name__ == "__main__":
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    print(f"\nCANOPY DASHBOARD  http://{args.host}:{args.port}\nModel profiles: {ROOT / 'models.json'}\n")
    uvicorn.run(app, host=args.host, port=args.port)
