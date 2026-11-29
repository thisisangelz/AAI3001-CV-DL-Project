# ChimpBehave missing-detection audit

Open `../chimpbehave_missing_detections.ipynb`. The notebook inventories all 1,021
source segments, verifies the completed RF-DETR Small 640 checkpoint, runs a
small full-frame pilot, and offers an explicit resumable all-video/all-frame
scan. No training, source annotation edit, merge approval or split change occurs.

The checkpoint is the full `resolution640_v1` run's best-total EMA file. Its
stored resolution must remain 640 and its sole foreground class chimpanzee.
The 512 model, smoke checkpoints and latest non-EMA checkpoint are not fallbacks.

## Review rules

- A geometric focal match plus a separate detection yields an extra-chimp
  suspicion. It does not verify either animal's biological identity.
- A single detection away from the focal box is identity-uncertain. The focal
  chimp may be off screen, the annotation may be inaccurate, or the detector
  may have missed it. Do not count this automatically as an additional animal.
- Multiple detections without a focal match and overlapping proposals get
  their own review categories. Near-identical detector boxes are deduplicated,
  while nested/overlapping boxes remain inspectable rather than aggressively
  deleted as duplicates.
- Zero detections does not prove an empty frame. A native focal box does not
  prove that chimp is visible. Its confidence is not an identity probability.
- Single-frame suspicions are retained. Temporal/spatial event linking only
  prioritizes review; persistent detections can still be false positives.
- The original single behavior label belongs to the focal target, not to every
  newly proposed chimp. Extra proposals have no assigned behavior or trusted ID.

Thresholds in the notebook are explicit starting heuristics, not calibrated
ChimpBehave probabilities. This partial-GT audit does not calculate ordinary
full-scene precision, AP, FP or FN counts.

## Outputs (all below this folder)

`cache/<inference_id>/` stores one completed JSONL prediction cache per scanned
video/version. Each contains original-pixel boxes, scores, actual presentation
timestamps, complete frame coverage and a payload digest. Inference uses whole
frames, never the focal crop. Annotation/matching changes do not enter the
detector. Incomplete `.partial` files are not trusted as completed caches.

`runs/<analysis_id>/` contains deterministic review reports:

- `videos.csv`: one row for every source video, with explicit coverage status,
  candidate counts and exact frame lists. Unscanned videos have unknown counts,
  not zero alleged missing animals.
- `candidate_frames.csv`: one row per suspected frame, including local frame
  index, timestamp, category and proposal geometry. This is the main review list.
- `candidate_boxes.csv`: one row per non-focal/ambiguous proposal in those frames.
- `focal_review_frames.csv`: unmatched/missing/invalid focal cases, including
  frames with no detector output.
- `all_frame_audit.csv`: every actually processed frame, including zero results.
- `events.csv`: spatially linked review runs, exact hit-frame lists, representative
  frame and persistence flag. These are not ground-truth tracks.
- `summary.json`, `provenance.json`, `checksums.json`: coverage, settings,
  checkpoint/source/cache identities and reproducibility evidence.

Frame indices are zero-based within the extracted source clip; one-based frame
numbers are also exported. Clip timestamps come from decoded presentation times.
Parent positions are derived from filenames/25-FPS recording metadata and are
not independently verified against unavailable full parent recordings.

`reviews/<analysis_id>/` contains native-focal-versus-detector PNGs and their
metadata, plus an editable `decisions.csv`. Decisions are created only once and
not overwritten by re-analysis. Neither a decision nor a proposal automatically
changes the merged dataset. Apply independently reviewed annotations through
the merge's correction workflow if desired; keep all original splits.

`CURRENT_FULL.json` only points to an all-video, every-frame completed analysis.
`CURRENT_PARTIAL.json` identifies pilots, incomplete selections or sampled scans.
`library_cache/` and `_work/` keep library/temporary output away from source data.

## Execution and reproducibility

Use the existing **cvdl** kernel/environment with Torch, RF-DETR 1.11.2, PyAV,
Pillow and NumPy. No notebook cell installs packages or downloads models.

The default pilot scans a few complete short videos. Enable `RUN_FULL_SCAN` in
the notebook to scan all native frames; resuming reuses valid completed video
caches. A stride greater than one is explicitly sampled coverage and can miss
brief appearances. Changing batch/precision/device creates a separate inference
identity rather than silently mixing predictions.

Seed/settings/software/checkpoint/video identities are recorded. The installed
Torch 2.5 CUDA cumulative-sum operator rejects strict deterministic mode; fresh
GPU inference is not promised bit-identical. Immutable prediction caches make
repeat analysis byte-identical. Strict mode is an explicit setting, never a
silently downgraded guarantee. CPU/fp32 is available as an explicit slower choice.

Tests run with `python -m unittest -v test_audit.py` from this directory. Geometry
and synthetic cache tests do not replace inspection of actual review images.
