"""Read-only ChimpBehave annotation comparison using the shared notebook viewer.

Only the selected clip is decoded/expanded. Original focal annotations and
submissions remain annotation sources, never detector evaluation ground truth.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import sqlite3

from .viewer import Box, Source, compare_video, dataset_from_manifest


ORIGINAL = "Original focal boxes"
FRIEND1 = "Friend 1: corrected + added"
FRIEND2 = "Friend 2: reviewed export"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _approval(reviews, video_uid, frame_uid):
    flags = {"alignment_approved": False, "full_scene_approved": False}
    for scope, key in (("sources", "chimpbehave"), ("videos", video_uid), ("frames", frame_uid)):
        flags.update({k: v is True for k, v in reviews.get(scope, {}).get(key, {}).items() if k in flags})
    return flags


def _core(root):
    path = root / "data/chimp_merge_v3/merge_core.py"
    spec = importlib.util.spec_from_file_location("_chimpbehave_review_merge_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def submitted_tasks(paths):
    """Deduplicate by video ID; use submitted results, never parent predictions."""
    tasks, warnings, duplicates = {}, [], 0
    for path in sorted(map(Path, paths)):
        for task in _read(path):
            video = task["data"]["original_video_id"]
            annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled", False)]
            if len(annotations) != 1:
                raise ValueError(f"{path.name}: {video} needs exactly one non-cancelled submitted annotation, found {len(annotations)}.")
            candidate = {"task": task, "annotation": annotations[0], "export_path": path}
            if video in tasks:
                duplicates += 1
                old = tasks[video]
                if old["annotation"]["result"] != annotations[0]["result"]:
                    warnings.append(f"{video}: differing exports; selected latest annotation updated_at.")
                old_time = old["annotation"].get("updated_at", "")
                new_time = annotations[0].get("updated_at", "")
                if new_time < old_time:
                    continue
            tasks[video] = candidate
    return tasks, duplicates, warnings


def expand_region(region, frame_count, width, height):
    """Yield (zero-based frame, pixel xyxy, is_stored_keyframe).

    This delivery uses 1..N positions. Enabled keys start visibility; disabled
    keys end it. Interpolate to the next key, holding a final enabled key to N.
    """
    value = region["value"]
    if value.get("framesCount") != frame_count:
        raise ValueError(f"Region {region['id']}: framesCount differs from the original clip.")
    sequence = value.get("sequence", [])
    positions = [p["frame"] for p in sequence]
    if positions != sorted(set(positions)) or any(isinstance(f, bool) or int(f) != f or not 1 <= f <= frame_count for f in positions):
        raise ValueError(f"Region {region['id']}: expected unique ordered frame positions 1..N.")
    for i, first in enumerate(sequence):
        if first.get("rotation", 0):
            raise ValueError("Rotated boxes need an explicit conversion before viewing.")
        if not first.get("enabled", True):
            continue
        second = sequence[i + 1] if i + 1 < len(sequence) else None
        stop = int(second["frame"]) if second else frame_count + 1
        for frame in range(int(first["frame"]), stop):
            ratio = (frame - first["frame"]) / (second["frame"] - first["frame"]) if second else 0
            p = {k: first[k] + ratio * (second[k] - first[k]) if second else first[k]
                 for k in ("x", "y", "width", "height")}
            yield frame - 1, (p["x"] * width / 100, p["y"] * height / 100,
                             (p["x"] + p["width"]) * width / 100,
                             (p["y"] + p["height"]) * height / 100), frame == first["frame"]


class ChimpBehaveReviewCatalog:
    def __init__(self, project_root, review_dir=None):
        self.root = Path(project_root).expanduser().resolve()
        self.review_dir = Path(review_dir).expanduser().resolve() if review_dir else self.root / "data/chimp_merge_v4"
        base = self.root / "data/chimp_merge_v3"
        current = _read(base / "CURRENT.json")
        self.build = base / current["relative_build_path"]
        with sqlite3.connect((self.build / "manifest.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            self.videos = {r["native_video_id"]: dict(r) for r in db.execute("""
                SELECT video_uid, native_video_id, relative_path, source_group, split, width, height,
                       frame_count, fps_num, fps_den, annotation_path, annotation_sha256, extra_json
                FROM videos WHERE source_id='chimpbehave'""")}
        self.core = _core(self.root)
        self.patches = collections.defaultdict(list)
        for patch in _read(self.review_dir / "friend1_corrections.json")["patches"]:
            self.patches[patch["video_uid"].split("/", 1)[1]].append(patch)
        self.reviews = _read(self.review_dir / "friend1_reviews.json")
        self.tasks, self.duplicates, self.warnings = submitted_tasks(self.review_dir.glob("friend2*_reviewed.json"))
        self.video_ids = sorted(set(self.patches) | set(self.tasks))
        if not self.video_ids:
            raise ValueError(f"No submitted clips found in {self.review_dir}.")
        missing = set(self.video_ids) - self.videos.keys()
        if missing:
            raise ValueError(f"Submitted clips missing from the local v3 manifest: {sorted(missing)}")
        self.fingerprints = {p.name: _sha(p) for p in sorted(self.review_dir.glob("*.json"))}

    def matching(self, group="All submissions", query=""):
        query = query.casefold().strip()
        return [v for v in self.video_ids if query in v.casefold() and (
            group == "All submissions" or group == "Friend 1" and v in self.patches or
            group == "Friend 2 · all" and v in self.tasks or
            group == "Friend 2 · batch 001" and v in self.tasks and self.tasks[v]["task"]["data"]["batch_key"].endswith("001") or
            group == "Friend 2 · batch 016" and v in self.tasks and self.tasks[v]["task"]["data"]["batch_key"].endswith("016"))]

    def rows(self):
        rows = []
        for vid in self.video_ids:
            video = self.videos[vid]
            patches = self.patches.get(vid, [])
            coverage = {p["frame_index"] for p in patches if p["operation"] == "set_frame_coverage" and p["scope"] == "full_scene_reviewed"}
            approved = sum(all(_approval(self.reviews, video["video_uid"],
                                         self.core.frame_uid(video["video_uid"], f)).values()) for f in coverage)
            rows.append({"video_id": vid, "reviewer": "Friend 1 + Friend 2" if vid in self.patches and vid in self.tasks else "Friend 1" if vid in self.patches else "Friend 2",
                         "batch": self.tasks[vid]["task"]["data"]["batch_key"] if vid in self.tasks else "correction patches",
                         "frames": video["frame_count"], "seconds": video["frame_count"] * video["fps_den"] / video["fps_num"],
                         "added_boxes": sum(p["operation"] == "add_instance" for p in patches),
                         "explicitly_approved_frames": approved, "existing_split": video["split"]})
        return rows

    def load_video(self, video_id):
        """Reconstruct only this clip; source files and approvals stay unchanged."""
        video = self.videos[video_id]
        uid = video["video_uid"]
        annotation = self.root / "data" / video["annotation_path"]
        source_hash = _sha(annotation)
        if source_hash != video["annotation_sha256"]:
            raise ValueError(f"{video_id}: original annotation differs from frozen v3; refresh the reference deliberately.")
        spec = {"source": "chimpbehave", "video_uid": uid, "annotation": annotation,
                "annotation_sha256": source_hash, **json.loads(video["extra_json"])}
        native_frames, instances, _ = self.core.native_records(spec, video)
        sources, details = {}, {"approved_frames": set(), "patch_frames": set(), "key_frames": set(),
                               "notes": [], "stored_per_frame": collections.Counter(), "interpolated_per_frame": collections.Counter()}

        def instance_source(name, items, metadata):
            frames = {(video_id, f): [] for f in range(video["frame_count"])}
            for item in items:
                if item["deleted"]:
                    continue
                box, _ = self.core.clipped_box(item["bbox_xyxy"], video["width"], video["height"])
                if box is None:
                    raise ValueError(f"Invalid corrected box: {item['instance_uid']}")
                identity = item.get("track_local_id")
                identity = "focal" if identity == "0" else str(identity).removeprefix("ls-b001-") if identity is not None else None
                frames[video_id, item["frame_index"]].append(Box(tuple(box), class_id=0, class_name="chimpanzee",
                                                                 identity=identity, actions=tuple(item["native_labels"])))
            return Source(name, "annotation", {k: tuple(v) for k, v in frames.items()},
                          metadata=metadata, class_names={0: "chimpanzee"})

        sources[ORIGINAL] = instance_source(ORIGINAL, instances, {"scope": "Original focal only; other chimps may be unboxed.",
                                                                "annotation_sha256": source_hash})
        if video_id in self.patches:
            corrected_frames, corrected = copy.deepcopy(native_frames), copy.deepcopy(instances)
            self.core.apply_corrections(spec, video, corrected_frames, corrected, self.patches[video_id])
            for patch in self.patches[video_id]:
                frame = patch.get("frame_index")
                if frame is None:
                    frame = int(patch["instance_uid"].rsplit("/f", 1)[1].split("/")[0])
                details["patch_frames"].add(frame)
            for frame, record in corrected_frames.items():
                approval = _approval(self.reviews, uid, self.core.frame_uid(uid, frame))
                if record["scope"] == "full_scene_reviewed" and all(approval.values()):
                    details["approved_frames"].add(frame)
            sources[FRIEND1] = instance_source(FRIEND1, corrected, {"scope": "Original focal plus saved corrections; extra boxes only where supplied.",
                                                                  "full_scene_approved_frame_count": len(details["approved_frames"]),
                                                                  "corrections_sha256": self.fingerprints.get("friend1_corrections.json"),
                                                                  "reviews_sha256": self.fingerprints.get("friend1_reviews.json")})
        if video_id in self.tasks:
            submission = self.tasks[video_id]
            data, result = submission["task"]["data"], submission["annotation"]["result"]
            if data["frame_count"] != video["frame_count"] or abs(data["fps"] - video["fps_num"] / video["fps_den"]) > 1e-6:
                raise ValueError(f"{video_id}: submitted video timing differs from original.")
            actions = {r["id"]: tuple(r["value"].get("choices", [])) for r in result if r["type"] == "choices" and r["from_name"] == "action"}
            frames = {(video_id, f): [] for f in range(video["frame_count"])}
            for region in result:
                if region["type"] == "textarea":
                    details["notes"].append({"region_id": region["id"], "text": region["value"].get("text", [])})
                if region["type"] != "videorectangle":
                    continue
                details["key_frames"].update(int(p["frame"]) - 1 for p in region["value"].get("sequence", []))
                for frame, box, stored in expand_region(region, video["frame_count"], video["width"], video["height"]):
                    frames[video_id, frame].append(Box(tuple(box), class_id=0, class_name="chimpanzee", identity=region["id"],
                                                       actions=actions.get(region["id"], ())))
                    details["stored_per_frame" if stored else "interpolated_per_frame"][frame] += 1
            sources[FRIEND2] = Source(FRIEND2, "annotation", {k: tuple(v) for k, v in frames.items()},
                                     metadata={"scope": "Submitted annotation; full-scene completeness not certified by the export.",
                                               "export": submission["export_path"].name,
                                               "export_sha256": self.fingerprints.get(submission["export_path"].name),
                                               "frame_mapping": "export frame minus one; percentage boxes converted to original pixels",
                                               "interpolation": "linear between stored keys; enabled controls visibility",
                                               "annotation_id": submission["annotation"]["id"]}, class_names={0: "chimpanzee"})
        path = self.root / "data" / video["relative_path"]
        dataset = dataset_from_manifest([], videos={video_id: path}, class_names={0: "chimpanzee"})
        info = dataset.info[video_id]
        if (info["width"], info["height"], info["count"]) != (video["width"], video["height"], video["frame_count"]) or abs(info["fps"] - video["fps_num"] / video["fps_den"]) > 1e-3:
            raise ValueError(f"{video_id}: original media disagrees with the frozen metadata.")
        dataset.splits = {video_id: video["split"] or "unassigned"}
        dataset.metadata = {"adapter": "ChimpBehave review", "build_id": self.build.name,
                            "purpose": "Visual comparison only; focal/submitted boxes are not certified full-scene ground truth."}
        return dataset, sources, details


class ChimpBehaveReviewWorkbench:
    """Reviewer/batch selector around the shared synchronized comparison viewer."""
    def __init__(self, catalog, *, group="All submissions", video_id=None, display_width=1120, output_dir=None):
        import ipywidgets as W
        self.catalog, self.viewer, self.details = catalog, None, {}
        self.output_dir = Path(output_dir) if output_dir else catalog.root / "data/viewer_exports/chimpbehave_reviews"
        self.display_width, self._busy, self._closed = display_width, False, False
        self.controls = {
            "group": W.Dropdown(description="Review set", options=["All submissions", "Friend 1", "Friend 2 · all", "Friend 2 · batch 001", "Friend 2 · batch 016"], value=group, layout=W.Layout(width="300px")),
            "search": W.Text(description="Find clip", continuous_update=False, placeholder="Name; Enter", layout=W.Layout(width="300px")),
            "clip": W.Dropdown(description="Clip", layout=W.Layout(width="100%")),
            "frame": W.BoundedIntText(description="Go to frame", min=0, max=10**8, value=0),
            "seconds": W.BoundedFloatText(description="Seconds", min=0, max=10**8, value=0),
        }
        self.panel, self.detail_html, self.message = W.VBox(), W.HTML(), W.HTML()
        wrap = lambda items: W.HBox(items, layout=W.Layout(flex_flow="row wrap", align_items="center"))

        def button(label, fn):
            item = W.Button(description=label, layout=W.Layout(width="auto"))
            item.on_click(lambda _: self._safe(fn))
            return item

        self.ui = W.VBox([
            W.HTML("<b>ChimpBehave annotation review</b> · Original video pixels in both panels. Select raw or a submitted annotation in either panel."),
            wrap([self.controls["group"], self.controls["search"], button("Previous clip", lambda: self.next_clip(-1)), button("Next clip", self.next_clip)]),
            self.controls["clip"],
            wrap([self.controls["frame"], button("Go", lambda: self.seek(self.controls["frame"].value)),
                  self.controls["seconds"], button("Go to time", lambda: self.seek(round(self.controls["seconds"].value * self.viewer.dataset.info[self.viewer.video_id]["fps"]))) ]),
            wrap([button("Previous edit / keyframe", lambda: self.jump_review_frame(-1)), button("Next edit / keyframe", self.jump_review_frame),
                  button("Original | reviewed", lambda: self.viewer.configure(left=ORIGINAL, right=self.preferred_source)),
                  button("Raw | reviewed", lambda: self.viewer.configure(left="raw", right=self.preferred_source))]),
            self.detail_html, self.panel, self.message], layout=W.Layout(width="100%", max_width=f"{display_width}px"))
        self.controls["group"].observe(lambda change: self._safe(self._filter) if not self._busy else None, names="value")
        self.controls["search"].observe(lambda change: self._safe(self._filter) if not self._busy else None, names="value")
        self.controls["clip"].observe(lambda change: self._safe(self._load) if not self._busy else None, names="value")
        self._filter(video_id)

    def _safe(self, fn):
        if self._closed:
            self.message.value = "Viewer closed. Re-run the launch cell to open a new review session."
            return
        self.message.value = ""
        try:
            return fn()
        except Exception as exc:
            self.message.value = "<b>Action needed:</b> " + html.escape(str(exc))

    def _filter(self, requested=None):
        choices = self.catalog.matching(self.controls["group"].value, self.controls["search"].value)
        previous = requested or self.controls["clip"].value
        self._busy = True
        try:
            self.controls["clip"].options = [(f"{v} · {self.catalog.videos[v]['frame_count']} frames", v) for v in choices]
            self.controls["clip"].value = previous if previous in choices else next(iter(choices), None)
        finally:
            self._busy = False
        self._load()

    def _load(self):
        if self._closed:
            raise RuntimeError("Viewer closed. Create a new ChimpBehaveReviewWorkbench.")
        previous = self.viewer
        settings = {k: previous.controls[k].value for k in ("left", "right", "single_panel", "display_width", "display_height", "show_actions", "show_ids", "show_scores", "line", "speed", "play_step", "text")} if previous else {}
        if previous:
            previous.close()
        self.viewer = None
        self.panel.children = ()
        video_id = self.controls["clip"].value
        if video_id is None:
            self.detail_html.value = "No matching clips. Clear Find clip or change Review set."
            return
        dataset, sources, self.details = self.catalog.load_video(video_id)
        self.preferred_source = FRIEND1 if FRIEND1 in sources else FRIEND2
        allowed = {"raw", *sources}
        left = settings.pop("left", ORIGINAL)
        right = settings.pop("right", self.preferred_source)
        left = left if left in allowed else ORIGINAL
        right = right if right in allowed else self.preferred_source
        self.viewer = compare_video(dataset=dataset, sources=sources, video_id=video_id, left=left, right=right,
                                    output_dir=self.output_dir, **({"display_width": self.display_width, "display_height": 540,
                                                                  "text": "Full", "show_actions": True, **settings}))
        view = self.viewer
        view._busy = True
        try:
            for side in ("left", "right"):
                selected = view.controls[side].value
                view.controls[side].options = [(label, value) for label, value in view.controls[side].options if value != "ground_truth"]
                view.controls[side].value = selected
        finally:
            view._busy = False
        view.refresh()
        # The outer catalog selects the clip; keep all playback/appearance/crop/export controls.
        view.controls["search"].layout.display = "none"
        view.controls["video"].layout.display = "none"
        view.ui.layout.max_width = f"{self.display_width}px"
        view.controls["frame"].observe(lambda change: self._frame_changed(), names="value")
        self.controls["frame"].max = dataset.info[video_id]["count"] - 1
        self.controls["seconds"].max = (dataset.info[video_id]["count"] - 1) / dataset.info[video_id]["fps"]
        self.panel.children = (view.ui,)
        self._frame_changed()

    def _frame_changed(self):
        if self.viewer is None:
            return
        view, details = self.viewer, self.details
        frame, vid = view.frame, view.video_id
        self.controls["frame"].value = frame
        self.controls["seconds"].value = frame / view.dataset.info[vid]["fps"]
        counts = " · ".join(f"{html.escape(name)}: {len(source.frames.get((vid, frame), ()))} boxes" for name, source in view.sources.items() if name != "ground_truth")
        if FRIEND1 in view.sources:
            status = "Explicit full-scene + alignment approval recorded" if frame in details["approved_frames"] else "Full-scene completeness NOT approved on this frame"
            status += " · saved patch on this frame" if frame in details["patch_frames"] else " · no saved patch on this frame"
        else:
            status = f"Submitted export · {details['stored_per_frame'][frame]} stored / {details['interpolated_per_frame'][frame]} interpolated boxes · full-scene completeness not certified"
        notes = "<br>".join(f"<b>{html.escape(n['region_id'])}</b>: {html.escape(' '.join(n['text']))}" for n in details["notes"])
        self.detail_html.value = f"<b>{html.escape(vid)}</b> · frame {frame} (export position {frame + 1})<br>{counts}<br>{html.escape(status)}" + (f"<details><summary>Reviewer notes for this clip ({len(details['notes'])})</summary>{notes}</details>" if notes else "")

    def select_video(self, video_id):
        if video_id not in self.catalog.video_ids:
            raise ValueError(f"Unknown submitted clip: {video_id}")
        self._busy = True
        try:
            self.controls["group"].value = "All submissions"
            self.controls["search"].value = ""
        finally:
            self._busy = False
        self._filter(video_id)
        return self

    def seek(self, frame):
        if self.viewer is None:
            raise ValueError("Select a clip first.")
        self.viewer.seek(frame)
        return self

    def next_clip(self, direction=1):
        choices = [v for _, v in self.controls["clip"].options]
        if not choices:
            return
        index = choices.index(self.controls["clip"].value) + direction
        if 0 <= index < len(choices):
            self.controls["clip"].value = choices[index]

    def jump_review_frame(self, direction=1):
        if self.viewer is None:
            raise ValueError("Select a clip first.")
        frames = sorted(self.details["patch_frames"] | self.details["key_frames"])
        candidates = [f for f in frames if (f - self.viewer.frame) * direction > 0]
        if candidates:
            self.seek(candidates[0] if direction > 0 else candidates[-1])

    def close(self):
        self._closed = True
        if self.viewer is not None:
            self.viewer.close()
