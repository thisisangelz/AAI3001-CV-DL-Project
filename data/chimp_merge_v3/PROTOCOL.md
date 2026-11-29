# Chimp Merge v3

New recording/viewpoint-disjoint **70% train / 15% validation / 15% test** manifests for ChimpACT, ChimpBehave and chimp-only PanAf500. Original source split labels are retained for provenance and do not constrain the new assignment. Train from scratch with these partitions.

Open **[build_merged_dataset.ipynb](build_merged_dataset.ipynb)** and run top to bottom. The notebook includes the policy, complete build, readable audits, mask examples and an independent full byte-comparison rebuild. The previous v2 package and native dataset folders are unchanged.

```powershell
python -m unittest discover -s data/chimp_merge_v3 -p test_merge_builder.py -v
python data/chimp_merge_v3/run_notebook.py
```

The canonical builder uses Python's standard library. Python 3.12 was used for this release; SQLite version is recorded in provenance. Notebook execution needs no Jupyter installation through the supplied runner. Optional annotation overlay QA uses PyAV and Pillow.

## Recording units and exclusions

| Source | Grouping input | Split unit |
|---|---|---|
| ChimpACT | Clip-name parent recording | Whole parent recording: 23 parents |
| ChimpBehave | Original segment filename and parent-frame interval | Whole parent recording: 50 parents |
| PanAf500 chimp | `inputs/panaf_recording_groups.csv`, final human-reviewed version | 188 assigned viewpoints; 176 CSV blocks joined by three additional approved links into 173 effective blocks |

PanAf groups mean the same place and broadly the same camera direction; the day and chimp identities may differ. Three additional between-group links were found in a background-only screen of 17,558 representative pairs and approved by the user: AUTO-001/AUTO-004, AUTO-001/SET-11, and AUTO-022/AUTO-031. These join split blocks without changing exact viewpoint IDs. The active protocol is `chimp_merge_v3_recording_holdout_action16_background_v2`; the previous candidate split is retained in `split_history/`.

The final CSV incorporates the nine approved singleton-to-existing-group cases and ten approved singleton pairs forming eight new groups. One unresolved clip, **TPVFqYjKtu**, stays in the master as `split=holdout` and is absent from all task views. All 1,543 source videos remain indexed.

Exact source-video SHA-256 matches and manually verified `related_videos.json` links join groups into indivisible components before assignment. A link to an unresolved holdout quarantines the entire connected component. Unknown shared events, re-encoded overlaps, unseen biological identities and unseen sites are not certified by this procedure.

Use `split_assignments.component_uid` for independent split units and recording-clustered evaluation. `videos.source_group` preserves the native parent or exact reviewed viewpoint ID; multiple viewpoint IDs can belong to one conservative component. The behavior-view weights retain v2's per-source/task/viewpoint normalization. For sampling uniformly by independent component, join the assignments table and recompute component weights after approval/subset filtering.

## Assignment policy

Allocate 70/15/15 within each source by independent component count, using largest-remainder rounding. Equal remainders favor test, then validation; each source must have three nonempty partitions. This yields component targets of **16/3/4 ChimpACT**, **35/7/8 ChimpBehave**, and **121/26/26 PanAf**. Video, duration, box and window percentages are approximate because recordings remain intact.

The initial allocation searches 10,000 deterministic candidates per source with seed 42 and source offsets 0/1000/2000. ChimpACT is allocated first, then ChimpBehave, then PanAf; verified cross-source components retain their first assignment. Infeasible linked-component counts or class constraints fail instead of splitting a recording or relaxing constraints silently.

The objective sums normalized absolute deviations from the requested fractions, averaged within four metric families:

- Requested action16 positive supported windows: weight **4**.
- Positive recording counts for those actions: weight **2**.
- Volume: videos, duration, decoded-frame count, structurally eligible detector frames, supported geometry windows and native-task windows: weight **1**.
- Conditions: candidate empty frames, multiple annotated animals, annotated small boxes below 1% image area, resolution and measured appearance/brightness proxies: weight **0.5**.

Every one of the **16 ChimpACT native action outputs** must have positive eligible windows in all three partitions. No ChimpBehave native7 or PanAf native9 class is a hard split-coverage requirement. External categorical native tasks and common-motion targets remain separate; they do not supply invented social/object labels for the ChimpACT head. The objective is a reproducible heuristic, not a claim of a global optimum.

The first valid assignment becomes **`inputs/split_manifest.json`**. Later annotation/approval revisions reuse it. Group inventory changes and newly linked components crossing frozen partitions fail for an explicit, separately named protocol. Do not delete the lock to optimize test performance.

## Missing actions and retained v2 conventions

The four ChimpACT boxes with empty native action lists do **not** need invented actions before splitting. Their geometry and observed tracks are retained, but their sixteen known-mask entries are zero and native/motion supervision is disabled. They do not contribute positive action support or action stratification. Exact records are listed in `reports/missing_actions.csv`.

All 23/7/9 original source labels, raw records, keypoints/visibility, original boxes, effective clipped boxes, track scope, identity ambiguity and source references remain in the master. Nonempty ChimpACT annotations use the explicit native closed-world convention from v2; empty lists remain unknown. External labels do not establish missing ChimpACT social/object negatives.

Temporal windows retain v2's 0.8-second nominal duration, 16 distinct PTS samples, anchor slot 8, 0.4-second stride, 15% padded track-union crop and source-appropriate interpolation limits. Unsupported boundaries and long gaps remain excluded. Focal-only ChimpBehave is not admitted to ordinary full-scene detector training. GT-assisted crop results require a separate end-to-end detector/tracker evaluation.

## Outputs and reproducibility

`CURRENT.json` resolves the current immutable `builds/<build_id>/` directory. It contains:

- `manifest.sqlite` and deterministic `tables/*.csv`: complete master, including holdout and excluded records.
- `views/behavior_action16.csv`: the requested native16 candidate head. `behavior_native.csv` and `behavior_motion.csv` retain separate task semantics; detection/tracking views declare their scope.
- `reports/action16_support.csv`, `missing_actions.csv`, `split_balance.csv`, `split_totals.csv`, `recording_groups.csv`, `original_to_new_split.csv`, `visual_condition_support.csv`, `class_support.csv`, exclusions and annotation review queue.
- `reports/split_boundary_review.html`: compare two frames from any two group representatives, with their split assignments shown. Its 524 embedded previews cover all 262 recording groups including the holdout; no media server is needed.
- `inputs/` and `builder/`: frozen copies of reviewed/derived inputs and all canonical builder modules.
- Config, task/schema definitions, native/input/code fingerprints, split manifest, provenance and per-file checksums.

Canonical identity includes native media/annotations, useful retained reference metadata, every input (including decoded preview assets), configuration, builder code and SQLite version. It excludes host paths, new build timestamps and filesystem mtimes. Unchanged inputs must reproduce all output bytes. Saved releases are compared, never overwritten under the same ID. The data directories must retain their source layout; media are referenced rather than copied. Keep the `references/chimpbehave/` copy or the original `data/chimpbehave.zip` available for a rebuild.

`screen_backgrounds.py` can replay the optional background-only SIFT screen. Its approved decisions and exact thresholds are preserved in `inputs/background_boundary_review.json`; `related_videos.json` supplies the active links. With the final links, effective components are screened as indivisible blocks. A zero-candidate screen is not an independence certificate.

`derive_conditions.py` is a separate preparation tool requiring OpenCV, NumPy and Pillow. It sampled three uncropped frames at 25/50/75% for every video; the stored provenance records versions and thresholds. The canonical build consumes and verifies the saved measurements and images, so routine rebuilding does not depend on a new decoder run. These proxies do not label semantic day/night, infrared, occlusion, weather or camera motion.

## Before training

Inspect the split-boundary comparison page for missed viewpoint links, and perform decoded annotation/crop-alignment review. Background grouping approval does not establish bounding-box alignment or full-scene completeness. The inherited annotation approval inputs remain false until that separate review is recorded. Task views distinguish structural eligibility from `training_approved`; the example consumer respects approvals by default.

Keep every frame, box, track, temporal window, derivative and cache with its parent split. Fit normalization, class weights, data-dependent filtering and learned preprocessing on training data only. Tune architecture, duration, crop margin, thresholds and stopping on validation. Reserve test for final reporting. Report action16 per-class and macro results, source-specific metrics for other tasks, and uncertainty clustered by independent recording; many adjacent windows do not create many independent examples. Class support after window filtering can still be sparse in independent recordings.

See **[VALIDATION.md](VALIDATION.md)** for the actual release counts and verification results.
