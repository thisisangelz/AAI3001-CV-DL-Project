# ChimpACT parser impact and scope

## Before-edit safeguard

The current raw JSON was checked before editing: video
`Azibo_ObsChimp_2015_11_26_a_clip_1000_2000`, frame 280, original UUID
`28a1117a-50b9-464c-a501-7b8e48750c78` has `behaviors=[0]`.
The actual action list resolves raw 0/1/2/22 to moving/climbing/resting/displaying
when looked up at official action-list ID r+1. This validation passed.

## Caller inspection before the fix

Repository Python/config references and notebook **code cells** were searched.
Notebooks were not executed. Dataset contents outside ChimpACT were not opened.
Execution recency and artifact provenance cannot be established from a source
reference alone. “Runnable” below means a current code path, not proof of a recent run.

| Function/file | Role and apparent status | Could generate wrong labels before fix? | Saved-output dependency |
| --- | --- | --- | --- |
| `notebooks/video_pipeline/chimpact.py::extract_chimpact_actions` | Public runnable helper | Yes: skipped raw 0 and used raw ID against one-based action_map | Direct dependency for video-level builder; actual historical execution unproven |
| Same file, `build_chimpact_manifest` | Direct caller of extract helper | Yes: video action-name lists inherited wrong extraction | Possible manifests; no particular saved file declared corrupted |
| Same file, `build_per_chimp_manifest` | Equivalent independent raw loop | Yes: skipped zero and used unconverted raw IDs/names | Per-chimp manifests if this version was used |
| `notebooks/privi_per_chimp_classifer.ipynb`, cells 6,7,17,23,24,31 | Runnable per-chimp entry point; activity unclear | Yes on missing-manifest branch via builder. Existing-manifest branch bypasses parser | Code traces manifest → one-based-ID target mapping → per-split torch feature bundles → head checkpoints. This establishes a possible path, not the provenance of existing caches/heads |
| `notebooks/chimp_detector_tracker_baseline.ipynb`, cell 5 | Runnable detector/tracker entry point; activity unclear | Yes on manifest-building branch; existing-manifest branch reuses labels | Derived frame detection manifest and copied action captions can inherit source metadata. Bounding boxes themselves are not changed by this action-index fix |
| `notebooks/privi_whole_video_baseline.ipynb`, cells 16–18 | Separate copied inline parser; activity unclear | **Yes, still unsafe:** IGNORE_ACTION_IDS={0}, followed by direct one-based lookup | Code traces raw JSON → action-name lists → metadata dataframe. Correcting the shared helper does not fix this independent copy |
| `notebooks/video_pipeline/__init__.py` | API re-export, not an executable parsing caller | Exposes the helpers | No artifact creation by the export itself |
| `tests/test_video_pipeline.py` | Synthetic regression tests | Old tests encoded the erroneous background convention | Synthetic fixtures only; updated narrowly |
| `notebooks/exploration/fusion_baseline.py::iter_observations` | Separate exploratory fusion loader | Raw IDs directly index zero-based ACTION_NAMES, including zero: **not affected by this indexing bug** | Not proof about saved fusion models; numeric invalid IDs are currently filtered rather than made strict, left unchanged |
| `notebooks/exploration/predict_raw_video.py` | Prediction-to-annotation adapter | Creates empty behaviors as prediction placeholders, not raw GT parsing | Not evidence of dropped raw action 0 |
| `notebooks/privi-main/privi/datasets/action/video_dataset.py::load_ava_dataset` | Processed AVA consumer | Enumerates action-list IDs into class indices. Different input namespace, not a raw-JSON parser | Processed-target provenance was not re-audited here |
| `data_audit/scripts/annotation_audit.py`, `test_audit.py` | Historical diagnostic audit code, not run here | Preserves raw zero and compares offset hypotheses to processed rows; not a caller of the broken shared helper. It accepts candidate namespace 0..23 for diagnosis rather than this follow-up's strict raw 0..22 validation | No old diagnostic output was regenerated or used as corrected-label truth |

Count used in the terminal summary: **3 direct/transitive executable shared-parser
caller paths** (video builder plus the two notebook entry points), plus
**1 separately unsafe copied notebook parser**. Tests and re-exports are not
counted as production callers. The per-chimp builder is additionally an affected
parsing function, not a call to the extract helper.

## Fix and explicit namespace contract

Only `notebooks/video_pipeline/chimpact.py` and relevant tests were edited.

- `parse_chimpact_action_list` continues returning official IDs **1..23**.
- Video action-name extraction uses `action_map[raw_id + 1]`. It retains raw 0,
  preserves multi-label names and fails clearly on invalid/unmapped IDs.
- The equivalent per-chimp loop is fixed too. Its emitted `action_ids` are
  explicitly **one-based action-list IDs**, preserving the interface expected by
  the current notebook's `ACTION_ID_TO_INDEX` mapping. This is not a raw-ID column.
- Thus raw r → manifest ID r+1 → model index r. For raw `[0,19]`, the names are
  `[moving, playing]`, manifest IDs `[1,20]`, and model-positive indices `[0,19]`.
- The `Counter` return slot remains for API compatibility, but invalid IDs now
  raise `ChimpACTAnnotationError` instead of allowing partial silent labels.
- No bbox logic, tracking, split selection, sampling or image preprocessing was changed.

The manifest-ID compatibility decision matters: switching only those manifest IDs
to raw 0..22 would break existing one-based target encoders or introduce another
shift. A future raw-ID manifest schema needs a separate explicit migration.

## Remaining unsafe copy: do not run

**HIGH / CONFIRMED:** `notebooks/privi_whole_video_baseline.ipynb` retains an
independent copied parser. **Do not rerun its label/metadata extraction cells.**
It is documented as unsafe here, but is NOT programmatically blocked or fixed.
It does not call the repaired helper. Editing notebooks falls outside the stated
existing-code scope (parser plus tests), so this requires a separate explicit
decision. This warning is not a claim that executable quarantine was installed.

## Historical artifacts

**Uncertain provenance:** no saved checkpoint/cache/threshold/prediction was loaded
or rewritten. Current source shows a dependency route, but does not prove which
revision generated any particular existing artifact. An existing cached manifest
can bypass the repaired parser entirely. Do not assume a parser patch repairs
cached targets or previously learned model parameters. Visual features may remain
usable even if associated metadata needs later correction, subject to a separate
row-alignment/provenance decision.

Nothing in this follow-up regenerates manifests, caches, targets, heads,
predictions, calibration results, captions or ethograms. The grouped proposal is
an analysis CSV only and is not installed in any training pipeline.

The action fix does not claim to repair every raw-schema compatibility issue.
The first audit's list-valued `width=[720]` record remains unchanged; the existing
per-chimp builder still expects scalar dimensions. Resolve that separately before
a future explicitly authorised full manifest rebuild. No bbox/dimension cleaning
was folded into this label-index change.

## Tests

The relevant existing module and new parser regressions passed **28 tests, 0
failed**. They cover raw 0/1/2/22, `[0,19]`, empty lists, invalid IDs, the known
frame-280 record, and manifest-to-model multi-hot index alignment. The initial
sandbox attempt failed on temporary-directory access (and OpenCV's synthetic-video
test); the approved rerun outside the sandbox passed. No source media was used
for those synthetic video writes, and no model was trained.
