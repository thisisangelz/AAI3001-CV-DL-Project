"""Shared observations, validation and sample-based behaviour summaries."""

from collections import Counter, defaultdict
import math


ACTION_NAMES = (
    "moving", "climbing", "resting", "sleeping", "solitary object playing",
    "eating", "manipulating object", "grooming", "being groomed", "aggressing",
    "embracing", "begging", "being begged from", "taking object", "losing object",
    "carrying", "being carried", "nursing", "being nursed", "playing", "touching",
    "erection", "displaying",
)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_result(result, video, action_names=ACTION_NAMES):
    """Reject shifted labels, duplicate identities and unsupported geometry."""
    if not isinstance(result, dict) or not isinstance(result.get("frames"), list):
        raise ValueError("Adapter must return an object with a frames list.")
    step = result.get("sample_step_seconds")
    if not finite(step) or step <= 0:
        raise ValueError("sample_step_seconds must be positive and finite.")
    _validate_frames(result["frames"], video, action_names)
    if "overlay_frames" in result:
        if not isinstance(result["overlay_frames"], list):
            raise ValueError("overlay_frames must be a list.")
        _validate_frames(result["overlay_frames"], video, action_names)
    return result


def _validate_frames(frames, video, action_names):
    previous = -1
    for frame in frames:
        index = frame.get("frame_index")
        if type(index) is not int or not previous < index < video["frame_count"]:
            raise ValueError("Observation frames must be unique, ordered, zero-based source frames.")
        previous = index
        # Overlay validity defaults to the one frame actually observed. No box interpolation.
        end = frame.setdefault("end_frame", index + 1)
        if type(end) is not int or not index < end <= video["frame_count"]:
            raise ValueError("end_frame is an exclusive, explicitly supported source-frame bound.")
        frame["time"] = index / video["fps"]
        if not isinstance(frame.get("objects"), list):
            raise ValueError("Each observed frame needs an objects list (may be empty).")
        identities = set()
        for obj in frame["objects"]:
            track = obj.get("track_id")
            if not isinstance(track, str) or not track or track in identities:
                raise ValueError("Each observation needs a distinct non-empty string track_id.")
            identities.add(track)
            source_frame = obj.get("action_source_frame")
            if source_frame is not None and (type(source_frame) is not int or not 0 <= source_frame <= index):
                raise ValueError("Action provenance must reference a current or earlier source frame.")
            box = obj.get("bbox", [])
            if len(box) != 4 or not all(finite(x) for x in box):
                raise ValueError("bbox must contain four finite XYXY pixel coordinates.")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= video["width"] and 0 <= y1 < y2 <= video["height"]):
                raise ValueError("Boxes must fit the original video dimensions.")
            score = obj.get("score")
            if score is not None and (not finite(score) or not 0 <= score <= 1):
                raise ValueError("Detection score must be null or within 0..1.")
            actions = obj.get("actions")
            if not isinstance(actions, list):
                raise ValueError("actions must be a list, including for unlabelled observations.")
            seen = set()
            for action in actions:
                class_id = action.get("id")
                if type(class_id) is not int or not 0 <= class_id < len(action_names) or class_id in seen:
                    raise ValueError("Action indices must be distinct zero-based indices in the selected taxonomy.")
                if action.get("name") != action_names[class_id]:
                    raise ValueError(f"Class {class_id} must map to {action_names[class_id]!r}.")
                seen.add(class_id)
                probability = action.get("score")
                if probability is not None and (not finite(probability) or not 0 <= probability <= 1):
                    raise ValueError("Action score must be null or within 0..1.")
            for point in obj.get("keypoints", []):
                if len(point) != 3 or not all(finite(x) for x in point):
                    raise ValueError("Keypoints must be finite [x, y, visibility] triples.")



def summarize(result, video):
    """Estimated durations are sampled totals, not confirmed continuous events."""
    counts = Counter()
    seconds = defaultdict(float)
    tracks = {}
    dense_tracking = "overlay_frames" in result

    def ensure_track(key):
        if key not in tracks:
            tracks[key] = {"id": key, "name": f"Chimp {chr(65 + len(tracks))}" if len(tracks) < 26 else f"Track {len(tracks)+1}",
                           "observations": 0, "estimated_visible_seconds": 0, "actions": {}}
        return tracks[key]

    # Dense tracking determines detected time and identities, including short-lived
    # tracks that never coincide with a classifier sample. Carried labels are not counted.
    for frame in result.get("overlay_frames", []):
        duration = (frame["end_frame"]-frame["frame_index"])/video["fps"]
        for obj in frame["objects"]:
            ensure_track(obj["track_id"])["estimated_visible_seconds"] += duration
    for frame in result["frames"]:
        remaining = video["duration"] - frame["time"]
        weight = min(result["sample_step_seconds"], remaining)
        for obj in frame["objects"]:
            key = obj["track_id"]
            track = ensure_track(key)
            track["observations"] += 1
            if not dense_tracking:
                track["estimated_visible_seconds"] += weight
            for action in obj["actions"]:
                name = action["name"]
                counts[name] += 1
                seconds[name] += weight
                row = track["actions"].setdefault(name, {"observations": 0, "estimated_seconds": 0})
                row["observations"] += 1
                row["estimated_seconds"] += weight
    return {
        "track_count": len(tracks), "behaviour_count": len(counts),
        "analysed_frames": len(result["frames"]),
        "target_observations": sum(t["observations"] for t in tracks.values()),
        "tracks": list(tracks.values()),
        "actions": [{"name": name, "observations": n, "estimated_seconds": seconds[name]}
                    for name, n in counts.most_common()],
        "duration_note": ("Detected time uses frame-specific box totals; action time is estimated from classifier samples. " if dense_tracking else
                         "Estimated from sampled observations; visibility between samples is unverified. ") +
                         "Multi-label action durations overlap and can exceed video duration. "
                         "Track IDs do not establish the number of unique animals.",
    }
