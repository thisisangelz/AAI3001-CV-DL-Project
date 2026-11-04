# Review of merge_three_chimp_datasets.ipynb

Reviewed 30 October 2026. The seven code cells were reviewed without running the source-import or output-replacement cells. The saved code hash exactly matches `build_record.json`: `fef343f2e12a384b6ab198bacb6e80c4de4b67cabc2865c50c598f8825adefcf`. This establishes that the supplied text matches the recorded source fingerprint; a disk-source hash alone does not prove what an interactive kernel executed.

All code cells compile. Executing the split cell against an in-memory copy of the exported database reproduced every split and split-unit assignment for all 1,543 videos. The original notebook and merged dataset were left unchanged. Verification results are in `notebook_review_checks.json`; the reproducible checker is `tools/review_merge_notebook.py`.

The readable `merge_three_chimp_datasets_source.py` beside this report preserves the notebook's code with cell markers. Line numbers below refer to that snapshot. It is a review artifact, not a script to run as a build.

**[P1] Shared targets supply only positives for the external sources. Cell 3, `make_targets`, lines 248–287.**

The function initializes every class to unknown, and initializes negatives only in the ChimpACT branch. Walking in ChimpBehave therefore becomes moving=1, climbing=-1, resting=-1, with all social/object classes also unknown. Cell 7's loss masks those unknowns correctly, but has no terms penalizing other locomotion predictions on those sources.

This confirms the earlier supervision problem. A model predicting all three mapped locomotion classes on external footage is not penalized for the extra predictions there. If the sources are pooled for masked AP, dataset membership alone yields 99.56% moving AP, 100% climbing AP and 99.20% resting AP on test. The notebook itself contains no evaluator or model-training loop, so this is a demonstrated risk for downstream evaluation, not a claim that this notebook reports those scores.

Keep unannotated social/object behaviors unknown. Establish valid negative labels among mutually exclusive locomotion categories where the source definitions support them, or use separate source-appropriate heads/tasks. Evaluate by source and label coverage. Neither replacing every unknown with zero nor making ChimpACT positive-only is an adequate fix.

**[P1] The split balances source datasets, not behavior coverage. Cell 5, lines 693–729 and 781–804.**

Units are stratified by the tuple of source datasets, then ordered by a seed-dependent hash. The code never uses class support when assigning splits. Missing classes are printed afterward and recorded, but do not prevent publishing a dataset advertised with 23 target classes.

This explains the export's 10 missing validation classes and 11 missing test classes. Eating has 2,895 train positives and 300 validation positives but zero test positives. Playing has 3,898 train positives, zero validation positives and 20 test positives in one recording. ChimpACT climbing is absent from both held-out splits.

Use predeclared class-coverage constraints at the recording-group level and report independent-group support. Some tail classes appear in fewer than three groups, so a fully covered three-way 23-class benchmark is impossible without additional independent examples or a narrower evaluation vocabulary. The fixed seed is reproducible, but reproducibility does not make the current class coverage adequate.

**[P2] PanAf recording relationships remain unhandled beyond video IDs. Cell 4, lines 576–580; Cell 5, lines 667–674.**

ChimpACT explicitly removes `_clip_...` from the parent name. ChimpBehave explicitly removes the final two frame-range fields. Both group whole named recordings correctly. The union-find also joins groups sharing a byte-identical video, including across datasets. These are good protections, confirmed by replay and export checks.

PanAf passes `video_id` as its own `source_group`. SHA-256 handles identical files, but cannot discover common cameras/sites, neighboring capture events, overlapping excerpts with different encodings, or visual near-duplicates. The zero-overlap assertions therefore do not establish independence of PanAf recording events. Additional site/camera/time/event metadata and perceptual screening are needed to settle that question.

**[P2] ChimpACT's original appearance-track UUID is dropped. Cell 4, lines 490–498. Follow-up finding.**

The raw ChimpACT annotations contain both numeric `bbox_id` and `bbox_id_ori` (an original track UUID). The merger exports only `bbox_id` as `native_track_id`. The two fields should be preserved separately as an identity label and an appearance-track identifier.

This matters concretely: all 97 records flagged as duplicate track/frame entries use numeric ID 23. In the local original annotations, these records have distinct original UUIDs, and there are zero duplicate `(video, annotated frame, bbox_id_ori)` keys across the full ChimpACT input. For example, the first annotated frame of `Azibo_ObsChimp_2018_07_11_c_clip_0_1000` has three spatially distinct boxes with numeric ID 23 and three different UUIDs. They are distinct original tracks that become indistinguishable through the merger's chosen key. Thus the earlier description of these rows as ambiguous duplicates refers to the merged numeric key; they are not necessarily duplicate source annotations.

There are also 78 `(video, numeric bbox_id)` combinations containing multiple original UUIDs, consistent with separate appearance tracks sharing an identity label. Preserve both fields rather than treating numeric identity and continuous appearance track as interchangeable. Prefer the original UUID for constructing track sequences, retain the numeric ID as source identity metadata, and review eligibility after this distinction is restored. The original notebook is unchanged. Evidence is in `track_id_and_action_checks.json`.

**[P2] The example reader uses one center-frame box for every frame. Cell 7, lines 1181–1202.**

`bbox_json` is read once, outside the decode loop. The same crop coordinates are then applied to all 16 frames, without querying that animal's other boxes, interpolating sparse ChimpACT boxes, or constructing a tube crop containing its trajectory. Moving animals or camera movement can carry the intended chimp outside the crop. Other individuals may remain inside it.

The default reader-window formula was compared against the existing dense per-frame annotations, using clipped visible bounding-box areas:

| Source | Eligible centers with an annotated endpoint | At least one endpoint with less than half its box inside the crop | At least one endpoint with zero box overlap |
|---|---:|---:|---:|
| ChimpBehave | 191,157 | 4,883 | 299 |
| PanAf500 chimp | 129,100 | 5,335 | 222 |

For example, `chimpbehave:Benga1_7753_8538:frame:772` produces fixed crop `[497, 97, 1109, 753]`, but the same annotated track at frame 779 has box approximately `[1182.82, 222.39, 1501.35, 719.70]`, completely outside that crop. There are 521 affected sample windows with zero endpoint overlap across the two sources; these are overlapping windows, not 521 independent recordings. These checks use annotation geometry, not decoded-pixel inspection, so annotation/tracking errors could also explain some cases.

If this example becomes the training reader, construct a padded union of valid same-track boxes over the window, or a properly aligned per-frame crop tube. Account for track gaps and sparse ChimpACT annotations. The exported annotation rows themselves are not corrupted by this reader behavior.

**[P2] Temporal sampling changes duration with FPS. Cell 7, lines 1151–1171.**

The SQL query omits the stored FPS fields. Sampling uses 16 consecutive frame indices, so first-to-last separation is 0.625 seconds at 24 FPS, 0.60 seconds at 25 FPS, and 0.30 seconds at 50 FPS. The export really contains all three rates, including 35 ChimpACT videos at 50 FPS. Thus the same behavior is presented at different real-time scales depending on the source video.

Define a temporal duration and sampling policy matched to the intended backbone, using timestamps/FPS or consistent resampling. Short clips currently repeat the last available frame, which is a usable padding policy if intentional, but supplies little motion for the shortest examples. The final cell checks only output shapes and known-label counts; it does not validate temporal coverage or target visibility.

**[P2] The masked loss implicitly weights sources by annotation completeness. Cell 7, lines 1239–1253.**

The loss divides the sum over all known labels by the total count of known labels. This is a valid known-entry mean, but a ChimpACT sample contributes 23 loss terms and an external sample contributes one. Across eligible training rows:

| Source | Eligible rows | Known label entries |
|---|---:|---:|
| ChimpACT | 46,767 | 1,075,641 |
| ChimpBehave | 148,930 | 148,930 |
| PanAf500 chimp | 102,445 | 102,445 |

ChimpACT supplies 15.69% of rows and 81.06% of known entries. This is not an arithmetic error or an exact claim about gradient magnitude; actual gradients also depend on predictions and batch composition. It is an important training objective choice that raw dataset-size ratios conceal. Choose and document per-sample, per-source and/or per-class weighting after resolving the target semantics.

**[P2] A clean run fails at the hard-coded notebook path in this checkout. Cell 1, lines 69 and 88–90.**

The notebook expects itself at `REPO/notebooks/merge_three_chimp_datasets.ipynb`, but the supplied file is at `REPO/merged_chimpwatch_seed42_v1/merge_three_chimp_datasets.ipynb`. The expected path does not exist here. Even with valid dataset input paths, Cell 1 raises `FileNotFoundError` before building anything. Make the notebook path explicit/configurable or point it to the actual file.

The output path is also `REPO/audit_work/merged_chimpwatch_seed42_v1`, not the folder containing the supplied export. Users need an explicit indication of which build downstream training consumes.

**[P2] Cell 6 republishes in-memory data; it does not rebuild it from edited settings. Cell 6, lines 851–967.**

The export cell hashes the currently saved notebook and writes current configuration variables, but samples and splits come from the existing in-memory `db`. If an interactive user changes `SEED` in Cell 1 and reruns only Cells 1 and 6, the build record can claim the new seed while the database still contains the old split. Similarly, editing/saving earlier code can change the recorded source hash without executing that code. Existing integrity/group-overlap checks do not detect either mismatch.

This is a reproducibility risk, not evidence that the supplied export is currently inconsistent: its seed-42 assignments replay exactly. Require a clean ordered rebuild of the relevant cells, validate exported assignments against configuration, or move the builder into a function/script whose inputs determine the complete data build. A hash of saved source is useful provenance only alongside control over executed state.

**Earlier cautions the example reader already handles correctly.**

The reader rejects `eligible_for_shared_training=0` rows, clips coordinates to the decoded frame, converts unknown labels to a separate mask, and supplies nonnegative targets to the loss. Ambiguous duplicate video/frame/track rows are explicitly excluded. Those were requirements to verify in the first export-only review; they are implemented here, not additional confirmed defects. The CSVs deliberately preserve excluded rows, so other downstream readers must follow the same policy.

The ChimpACT zero-based behavior-ID handling and local annotated-image-to-video-frame conversion are also correct for these inputs, as confirmed by the earlier full annotation comparison. The supplied code does not train a model, fit preprocessing statistics, select hyperparameters on test, or demonstrate checkpoint reuse. The earlier checkpoint-contamination warning therefore remains conditional on downstream model provenance.

For production use, the example reader also repeatedly reads ZIP members and decodes videos from their beginning for each overlapping sample. This is a performance limitation rather than a split-leakage bug; a cached/indexed reader or planned feature extraction should address it.

Reproduce the new checks with `python tools/review_merge_notebook.py` from the repository root. It requires only the Python standard library and writes review evidence, not a rebuilt dataset.
