"""Serve a tiny ChimpACT label-over-video viewer with only the Python stdlib."""

from __future__ import annotations

import argparse
import html
import json
import mimetypes
import re
import subprocess
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse


#DEFAULT_CLIP = "Azibo_ObsChimp_2015_11_25_d_clip_1000_2000"
DEFAULT_CLIP = "Azibo_ObsChimp_2015_11_25_d_clip_20000_21000"


def find_repo_root(start: Path) -> Path:
    for path in (start, *start.parents):
        if (path / "data" / "ChimpACT_release_v1").exists():
            return path
    raise FileNotFoundError("Could not find data/ChimpACT_release_v1.")


def load_action_names(action_list_path: Path) -> dict[int, str]:
    names = {0: "unknown / none"}
    text = action_list_path.read_text(encoding="utf-8")
    for block in text.split("item"):
        name_match = re.search(r'name:\s*"([^"]+)"', block)
        id_match = re.search(r"id:\s*(\d+)", block)
        if name_match and id_match:
            names[int(id_match.group(1))] = name_match.group(1)
    return names


def browser_video_path(release_dir: Path, clip_name: str) -> Path:
    browser_copy = release_dir / "videos_browser" / f"{clip_name}.mp4"
    if browser_copy.exists():
        return browser_copy
    return release_dir / "videos_full" / f"{clip_name}.mp4"


def available_clip_names(release_dir: Path) -> list[str]:
    video_names = {path.stem for path in (release_dir / "videos_full").glob("*.mp4")}
    label_names = {path.stem for path in (release_dir / "labels").glob("*.json")}
    return sorted(video_names & label_names)


def ffmpeg_path() -> str:
    bundled = Path.home() / ".conda" / "envs" / "cvdl" / "Library" / "bin" / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    return "ffmpeg"


def ensure_browser_video(release_dir: Path, clip_name: str) -> Path:
    browser_copy = release_dir / "videos_browser" / f"{clip_name}.mp4"
    source_video = release_dir / "videos_full" / f"{clip_name}.mp4"
    if browser_copy.exists():
        return browser_copy
    if not source_video.exists():
        raise FileNotFoundError(source_video)

    browser_copy.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path(),
        "-y",
        "-i",
        str(source_video),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(browser_copy),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout or "ffmpeg conversion failed")
    return browser_copy


def viewer_html(clip_name: str, release_dir: Path) -> bytes:
    label_path = release_dir / "labels" / f"{clip_name}.json"
    video_path = ensure_browser_video(release_dir, clip_name)
    if not label_path.exists():
        raise FileNotFoundError(label_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    with label_path.open("r", encoding="utf-8") as f:
        labels = json.load(f)

    payload = {
        "clipName": clip_name,
        "videoSrc": f"/video/{quote(clip_name)}.mp4",
        "images": labels["images"],
        "annotations": labels["annotations"],
        "categories": labels["categories"],
        "actionNames": load_action_names(release_dir / "action_list.txt"),
    }
    clip_options = "\n".join(
        f'      <option value="{html.escape(clip_name_option)}"></option>'
        for clip_name_option in available_clip_names(release_dir)
    )
    escaped_clip_name = html.escape(clip_name)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ChimpACT label viewer</title>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #f8fafc; color: #0f172a; }}
    main {{ max-width: 1100px; margin: 24px auto; padding: 0 18px; }}
    .bar {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }}
    form {{ display: grid; grid-template-columns: 1fr auto; gap: 8px; margin-bottom: 14px; }}
    input[type="text"] {{ min-width: 0; padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 6px; }}
    button {{ padding: 8px 14px; border: 1px solid #0f172a; border-radius: 6px; background: #0f172a; color: #fff; cursor: pointer; }}
    .stage {{ position: relative; background: #111827; line-height: 0; }}
    video {{ width: 100%; display: block; }}
    canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
    .controls {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-top: 10px; font-size: 14px; color: #334155; }}
    #status {{ color: #475569; font-size: 14px; }}
    select, input, label {{ font: inherit; }}
  </style>
</head>
<body>
<main>
  <form method="get">
    <input type="text" name="clip" list="clip-list" value="{escaped_clip_name}" autocomplete="off" spellcheck="false" aria-label="Clip name">
    <datalist id="clip-list">
{clip_options}
    </datalist>
    <button type="submit">Load</button>
  </form>
  <div class="bar">
    <strong>{escaped_clip_name}</strong>
    <span id="status"></span>
  </div>
  <div class="stage">
    <video id="video" controls preload="metadata" src="{payload["videoSrc"]}"></video>
    <canvas id="canvas"></canvas>
  </div>
  <div class="controls">
    <label><input id="showBoxes" type="checkbox" checked> boxes</label>
    <label><input id="showKeypoints" type="checkbox" checked> keypoints</label>
    <label><input id="showSkeleton" type="checkbox" checked> skeleton</label>
    <span>Labels are mapped evenly across the video timeline.</span>
  </div>
</main>
<script>
const payload = {json.dumps(payload)};
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const status = document.getElementById('status');
const showBoxes = document.getElementById('showBoxes');
const showKeypoints = document.getElementById('showKeypoints');
const showSkeleton = document.getElementById('showSkeleton');
const images = payload.images.slice().sort((a, b) => a.id - b.id);
const annsByImage = new Map();
for (const ann of payload.annotations) {{
  if (!annsByImage.has(ann.image_id)) annsByImage.set(ann.image_id, []);
  annsByImage.get(ann.image_id).push(ann);
}}
const category = payload.categories[0] || {{keypoints: [], skeleton: []}};
const palette = ['#f97316', '#22c55e', '#38bdf8', '#e879f9', '#facc15', '#fb7185'];

function resizeCanvas() {{
  const rect = video.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
}}

function currentImageIndex() {{
  if (!Number.isFinite(video.duration) || video.duration <= 0 || images.length <= 1) return 0;
  const progress = Math.min(1, Math.max(0, video.currentTime / video.duration));
  return Math.round(progress * (images.length - 1));
}}

function behaviorText(ann) {{
  return (ann.behaviors || []).map(id => payload.actionNames[id] || `behavior ${{id}}`).join(', ');
}}

function draw() {{
  resizeCanvas();
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  ctx.clearRect(0, 0, width, height);
  if (!images.length) return;

  const image = images[currentImageIndex()];
  const anns = annsByImage.get(image.id) || [];
  const sx = width / image.width;
  const sy = height / image.height;
  ctx.lineWidth = 2;
  ctx.font = '12px system-ui, -apple-system, Segoe UI, sans-serif';
  ctx.textBaseline = 'top';

  anns.forEach((ann, i) => {{
    const color = palette[i % palette.length];
    const [x, y, w, h] = ann.bbox;
    const dx = x * sx, dy = y * sy, dw = w * sx, dh = h * sy;
    const label = `#${{ann.bbox_id}} ${{behaviorText(ann)}}`.trim();

    if (showBoxes.checked) {{
      ctx.strokeStyle = color;
      ctx.strokeRect(dx, dy, dw, dh);
      if (label) {{
        const metrics = ctx.measureText(label);
        const labelY = Math.max(0, dy - 18);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
        ctx.fillRect(dx, labelY, metrics.width + 8, 17);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, dx + 4, labelY + 2);
      }}
    }}

    const points = [];
    for (let p = 0; p < (ann.keypoints || []).length; p += 3) {{
      points.push({{x: ann.keypoints[p] * sx, y: ann.keypoints[p + 1] * sy, v: ann.keypoints[p + 2]}});
    }}

    if (showSkeleton.checked) {{
      ctx.strokeStyle = color;
      for (const [a, b] of category.skeleton || []) {{
        const p1 = points[a], p2 = points[b];
        if (!p1 || !p2 || p1.v <= 0 || p2.v <= 0) continue;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }}
    }}

    if (showKeypoints.checked) {{
      for (const point of points) {{
        if (point.v <= 0) continue;
        ctx.beginPath();
        ctx.fillStyle = point.v === 2 ? color : '#fff';
        ctx.strokeStyle = color;
        ctx.arc(point.x, point.y, 3.4, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }}
    }}
  }});

  status.textContent = `label frame ${{image.id + 1}} / ${{images.length}} | boxes: ${{anns.length}}`;
}}

video.addEventListener('loadedmetadata', draw);
video.addEventListener('timeupdate', draw);
video.addEventListener('seeked', draw);
video.addEventListener('play', () => requestAnimationFrame(function tick() {{ draw(); if (!video.paused) requestAnimationFrame(tick); }}));
for (const input of [showBoxes, showKeypoints, showSkeleton]) input.addEventListener('change', draw);
new ResizeObserver(draw).observe(video);
draw();
</script>
</body>
</html>
""".encode("utf-8")


class ChimpACTHandler(SimpleHTTPRequestHandler):
    release_dir: Path
    clip_name: str

    def requested_clip(self) -> str:
        parsed = urlparse(self.path)
        query_clip = parse_qs(parsed.query).get("clip", [self.clip_name])[0]
        return Path(query_clip).stem

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            try:
                content = viewer_html(self.requested_clip(), self.release_dir)
            except (FileNotFoundError, RuntimeError) as exc:
                self.send_error(404, str(exc))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            return
        if parsed.path.startswith("/video/"):
            requested_clip = Path(unquote(parsed.path.removeprefix("/video/"))).stem
            try:
                video_path = ensure_browser_video(self.release_dir, requested_clip)
            except (FileNotFoundError, RuntimeError) as exc:
                self.send_error(404, str(exc))
                return
            self.send_file(video_path, send_body=False)
            return
        self.send_error(404, "Not found")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self.send_html()
            return
        if parsed.path.startswith("/video/"):
            requested_clip = Path(unquote(parsed.path.removeprefix("/video/"))).stem
            try:
                video_path = ensure_browser_video(self.release_dir, requested_clip)
            except (FileNotFoundError, RuntimeError) as exc:
                self.send_error(404, str(exc))
                return
            self.send_file(video_path)
            return
        self.send_error(404, "Not found")

    def send_html(self) -> None:
        try:
            content = viewer_html(self.requested_clip(), self.release_dir)
        except (FileNotFoundError, RuntimeError) as exc:
            self.send_error(404, str(exc))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def send_file(self, path: Path, send_body: bool = True) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, str(path))
            return
        file_size = path.stat().st_size
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        range_header = self.headers.get("Range")

        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)$", range_header.strip())
            if not match:
                self.send_error(416, "Invalid range")
                return

            start_text, end_text = match.groups()
            if start_text:
                start = int(start_text)
                end = int(end_text) if end_text else file_size - 1
            else:
                suffix_length = int(end_text)
                start = max(0, file_size - suffix_length)
                end = file_size - 1

            if start >= file_size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.end_headers()
                return

            end = min(end, file_size - 1)
            content_length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(content_length))
            self.end_headers()
            if not send_body:
                return
            with path.open("rb") as f:
                f.seek(start)
                remaining = content_length
                while remaining:
                    chunk = f.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (ConnectionError, BrokenPipeError):
                        break
                    remaining -= len(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        if not send_body:
            return
        with path.open("rb") as f:
            self.copyfile(f, self.wfile)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", default=DEFAULT_CLIP)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    repo_root = find_repo_root(Path.cwd().resolve())
    ChimpACTHandler.release_dir = repo_root / "data" / "ChimpACT_release_v1"
    ChimpACTHandler.clip_name = args.clip

    server = ThreadingHTTPServer(("127.0.0.1", args.port), ChimpACTHandler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Serving {args.clip} at {url}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
