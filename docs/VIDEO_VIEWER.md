# Reusable notebook video viewer

Implementation: **notebooks/video_pipeline/viewer.py**. The example notebook is
optional and never an execution dependency. Use the normal project environment
plus ipywidgets. MP4 export optionally needs imageio-ffmpeg. No inference runs.
The existing package initializer still imports its normal training dependencies;
the viewer itself imports widgets/OpenCV/NumPy only when needed.

## Use the calling experiment's selection

Put PROJECT_ROOT on sys.path if the checkout is not already importable.
Resolve relative video paths against their actual root: some older manifests
store paths relative to notebooks/, rather than the project root.

~~~python
from notebooks.video_pipeline.viewer import (
    dataset_from_manifest, prediction_source_from_records, compare_video,
    load_detector_cache, load_track_csv,
)

dataset = dataset_from_manifest(
    frame_manifest=validation_frames, project_root=PROJECT_ROOT,
    class_names={0: "chimpanzee"},  # YOUR actual vocabulary.
    # Optional: per_object_annotations=per_chimp_rows, action_names=action_names,
)
source = prediction_source_from_records(
    prediction_records, name="Current detector", kind="detector",
    class_names=dataset.class_names,
    frame_manifest=validation_frames,  # Explicit subset of a larger prediction set.
    metadata={"checkpoint_sha256": checkpoint_hash},  # If available.
)
if "viewer" in globals():
    viewer.close()
viewer = compare_video(
    dataset=dataset, sources={"Current detector": source},
    video_id=str(validation_frames.iloc[0].video_id),
    left="ground_truth", right="Current detector", confidence=.50,
    output_dir=RUN_DIR / "viewer_exports",
)
display(viewer.ui)
~~~

For chimp_rfdetr_tuning.ipynb, use its existing frames.query("split == 'val'")
as validation_frames and its already-generated records or saved cache. Do not
trigger training or validation inference just to launch the viewer.
Frame manifests supply actual boxes/IDs. Add the corresponding per-object
manifest for its real multi-label behaviours; missing actions stay absent.
GT fields in prediction caches never fill missing dataset labels.

## Saved detector and tracker outputs

~~~python
saved = load_detector_cache(
    RUN_DIR / "predictions/full_baseline_val.json",
    name="Saved detector", frame_manifest=validation_frames,
    class_names=dataset.class_names,
)
tracks = load_track_csv(
    RUN_DIR / "tracks/bytetrack_val.csv", name="ByteTrack",
    frame_manifest=validation_frames,
    processed_frames=saved,  # Only when this cache covers the actual tracker input.
    class_names=dataset.class_names,
    metadata={"tracker_config": actual_tracker_settings},
)
viewer = compare_video(
    dataset=dataset, sources={"Detector": saved, "ByteTrack": tracks},
    left="Detector", right="ByteTrack", output_dir=RUN_DIR / "viewer_exports",
)
display(viewer.ui)
~~~

Detector JSON caches contain metadata and records; provenance is retained.
In-memory pred_boxes/scores and track_boxes/track_ids/track_scores are accepted.
Tracker CSVs accept score or the older detector_confidence column. Older GT
correspondence columns are ignored.

processed_frames accepts a frame manifest, {video_id: [source_frames]}, or a
matching detector Source. It explicitly asserts those frames were processed,
including zero-output frames. Without it, missing CSV rows have **unknown
coverage**, rather than verified empty tracks. Never use an unrelated cache.

## Combinations and Python controls

Panel values are raw, ground_truth, or a key in the sources dictionary.
Two sources of kind="tracker" give tracker-versus-tracker inspection.

~~~python
viewer = compare_video(dataset=dataset, sources={"Pilot": pilot, "Full": full},
                       left="Pilot", right="Full")
viewer.configure(left="raw", right="Full")           # Raw | predictions.
viewer.configure(left="ground_truth", right="Full")  # GT | predictions.
viewer.configure(single_panel=True, left="Full")
viewer.configure(confidence=.3, iou=.5, text="Full", display_width=900)
viewer.configure(show_actions=False, show_ids=True, show_scores=False)
viewer.configure(classes=("chimpanzee",), actions=("grooming",))
viewer.configure(ids=("ground_truth:UUID",))         # Source-aware namespace.
viewer.reset_filters()                             # Empty tuples mean all.
viewer.select_video(VIDEO_ID)
viewer.seek(100)
viewer.step(1, available=True)                      # Next exact shared frame.
viewer.available_frames(shared=True)
viewer.jump_error("FN", direction=1)                # No inference.
viewer.play()                                      # Notebook event loop required.
viewer.pause()
viewer.configure(hold_max=9)                        # Bounded approximation.
viewer.configure(hold_max=0)                        # Exact (default).
viewer.box_table()                                 # Visible normalized records.
crop_bgr, crop_metadata = viewer.inspect_box("Full", index=0, margin=.2)
viewer.set_colour("Full", index=0, colour="#ff8800")
viewer.close()                                     # Idempotent.
~~~

Every secondary UI setting is also available through configure(...) and
viewer.controls. No capability depends on executing the example notebook.

## Review friends' ChimpBehave annotations

The appended **Review friends' ChimpBehave annotations** section in
`notebooks/video_viewer.ipynb` runs independently of its ChimpACT example.
It uses `notebooks/video_pipeline/chimpbehave_review.py` to read the current
v3 manifest and the submissions in `data/chimp_merge_v4` without changing them.

~~~python
from notebooks.video_pipeline.chimpbehave_review import (
    ChimpBehaveReviewCatalog, ChimpBehaveReviewWorkbench,
)

catalog = ChimpBehaveReviewCatalog(PROJECT_ROOT)
review_workbench = ChimpBehaveReviewWorkbench(catalog)
display(review_workbench.ui)
review_workbench.select_video("Colebe6_2498_4130").seek(122)
review_workbench.viewer.configure(left="raw", show_actions=False)
# When finished: review_workbench.close()
~~~

The reviewer/batch selector covers the 70 Friend 1 clips and 40 unique Friend 2
clips; duplicate entries in the two Friend 2 exports are removed. A clip's
original focal boxes and the available submission can be selected independently
in either synchronized panel. Only the selected clip is expanded/probed.
Friend 1 corrections are checked against actual source hashes and replayed with
the existing native adapter. Friend 2 reads submitted rectangle results, converts
percentage coordinates, maps this delivery's frame positions 1..N to 0..N-1,
and interpolates with enabled/disabled visibility boundaries. Text and choice
results do not create extra boxes.

The workbench adds clip search, previous/next clip, frame/time jumps and
previous/next saved edit/keyframe. Appearance settings persist across clips.
**Filters & appearance** has independent **Show actions**, **Show track IDs**
and **Show scores** checkboxes. Actions get a separate label line. Full/Concise
text presets enable/disable action text; the checkbox can then override the
preset. Text None hides all box text. Display filters remain separate from
label visibility, and hiding action text does not hide animals.

The status panel shows box counts, recorded full-scene/alignment approval and
stored/interpolated box counts. Clip notes are expandable; temporal action notes
are not automatically converted into frame labels. Missing actions and track IDs
remain missing. Both original and submitted boxes use `Source(kind="annotation")`;
they do not enable detector TP/FP/FN diagnostics. In particular, unboxed animals
in the focal-only baseline must not make extra submitted boxes false positives.
Crop inspection, custom colours, playback, screenshots and optional MP4 exports
use the shared viewer. Run `test_chimpbehave_review.py` for the adapter/UI checks.

## Dataset contract

dataset_from_manifest accepts dictionaries or a DataFrame:

- video_id, video_path, frame/centre_frame: original zero-based source frame.
- gt_boxes: original pixel xyxy. An empty list explicitly annotates an empty
  frame; absent/null gt_boxes means unavailable annotation.
- Optional aligned gt_class_ids, gt_class_names, gt_track_ids/gt_chimp_ids,
  gt_actions and gt_action_scores.
- Optional width, height, split. Dimensions/frame bounds are checked against video.
- JSON array strings from CSV manifests are accepted.

Only supplied frames/videos are selectable. There is no automatic expansion to
the full dataset. annotation_coverage explicitly verifies annotated frames,
including empties, but cannot expand the selection. allowed_video_ids restricts it.
videos={video_id: absolute_path} supplies paths; with no frame rows, raw viewing
is permitted throughout those videos, without fabricated GT.

Optional per_object_annotations rows use video_id, frame/centre_frame,
bbox_xyxy, track_id/chimp_id, and actions or canonical action_ids.
Objects join by identity or a unique matching box, never list position.
They cannot expand the selection. Existing frame boxes/actions stay authoritative.

~~~python
from notebooks.video_pipeline.viewer import dataset_from_chimpact
dataset = dataset_from_chimpact(
    PROJECT_ROOT / "data/ChimpACT_release_v1", video_ids=[VIDEO_ID], split="val",
)
~~~

ChimpACT reuses the established action parser/index conversion, UUID identities,
and filename-index × 10 source-frame mapping. Singleton-list dimensions are
normalized and checked against video metadata. Images with objects or box_cnt=0
establish coverage. Missing annotation rows with nonzero/unknown box_cnt do not.
GT IDs are annotation tracks, not verified animal names.
This explicit adapter allows every original video frame while keeping GT sparse.

## Prediction and coordinate contract

~~~python
record = {
    "video_id": "v", "frame": 100,
    "boxes": [[20, 30, 150, 240]],  # Original-image pixel xyxy.
    "scores": [.91], "class_ids": [0],
    # Tracker identities only: "track_ids": ["17"],
    # Genuine predictions only: "actions": [["grooming"]], "action_scores": [[.8]],
}
~~~

Aligned lengths, finite coordinates/scores, positive areas, bounds, class maps
and per-frame ID uniqueness are validated. Scores lie in [0,1].
class_map={model_id: dataset_id} reconciles differing actual class indices.
Detectors receive no fabricated persistent IDs or GT behaviours. Crop-selector
box numbers are explicitly frame-local selection positions, never identities.

~~~python
source = prediction_source_from_records(
    records, coordinate_space="normalized",
    coordinate_metadata={"original_size": [720, 576]},
)
# Direct resized pixels:
# coordinate_space="resized",
# coordinate_metadata={"original_size": [720,576], "input_size": [640,640]}
# Letterboxing requires explicit scale AND offset:
# coordinate_metadata={"original_size": [720,576], "scale": [.8,.8], "offset": [0,90]}
~~~

Coordinate conventions/padding/frame offsets are never guessed.
Transforms apply per adapter call; for mixed transforms normalize groups first
and combine original-coordinate records.

## Honest coverage, timing and diagnostics

Both panels reuse one decoded source frame. Rendering/crops are BGR; MP4 input
explicitly converts BGR to RGB. Source frame/FPS timestamps assume constant FPS.
Playback follows source time, including sparse frame steps, with at most eight
preview updates per second. Intermediate preview frames may be skipped when
needed so notebook controls remain responsive. Exact frame steps and error jumps
remain available. Exports retain source FPS and are not preview-subsampled.
Empty predictions, unprocessed frames, unknown CSV coverage, unavailable GT and
explicitly empty GT have separate messages. Hold is off by default, bounded,
labelled approximate with its source frame, and cleared by exact empty frames.

Diagnostics reuse detection.greedy_iou_match. Multi-class matches partition by
compatible canonical class names; unknown mappings disable multi-class counts.
Only exact GT/prediction coverage can produce counts. All authoritative GT and
detector-thresholded predictions participate. Class/ID/action and tracker score
filters affect display only. Tracker filtering defaults to zero and never
recomputes association. Tracker creation configuration is source metadata;
detector confidence and matching IoU are different controls.
GT/predicted IDs remain separate; matching is an evaluation correspondence only.

## Explicit exports

~~~python
png = viewer.screenshot()  # Synchronized PNG plus .png.json.
mp4 = viewer.export_clip(start_frame=100, end_frame=150)  # Half-open interval.
# Sparse manifests require explicit permission for raw-only gap frames:
mp4 = viewer.export_clip(start_frame=100, end_frame=150, include_unselected_frames=True)
~~~

Provide output_dir at launch or a path to each export. Existing files are never
overwritten. Short MP4 exports are at source FPS, silent, at most 60 seconds.
Metadata records frame/time range, sources, run/checkpoint identity when supplied,
thresholds, filters, colours, held overlays and audio policy. Long provenance
lists retain length and a hash. UI exports freeze their settings and support
progress/cancellation; Python accepts progress(done,total) and cancel() callbacks.
Watch original preserves source audio when present and explicitly plays the
entire original video even if the frame manifest is a subset.
No source videos, labels, caches or weights are modified.

## Checks and limits

Run python -m unittest discover -s tests -p test_video_viewer.py in the project
environment. Tests use tiny synthetic videos and optional three-frame exports.
Widgets need a live trusted Jupyter kernel. OpenCV seeking/timestamps assume
constant-frame-rate video. Error navigation scans cached exact frames on demand;
it does not compute AP/HOTA or replace existing error galleries.
