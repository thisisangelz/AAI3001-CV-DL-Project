# Using the merged dataset for RF-DETR

Reviewed 1 November 2026. Verdict: useful source material, but the supplied merge is not ready to replace the detector notebook's dataset unchanged. Preserve the original ChimpACT detector split. PanAf500 is the most promising first external addition after media, annotation and grouping checks. ChimpBehave requires a separate decision about incomplete detection labels.

## Scope and evidence

Read all seven code cells in `merged_chimpwatch_seed42_v1/merge_three_chimp_datasets.ipynb`, its saved outputs, build/mapping/checksum JSONs, the SQLite schema and annotations, and the CSV exports. Reran `tools/audit_merged_chimpwatch.py --output docs/merged_chimpwatch_audit/detector_recheck` and `tools/review_merge_notebook.py`. Compared video assignments and frame coverage with `notebooks/work/chimp_rfdetr_tuning_artifacts/full_baseline_v1/frame_manifest.csv` and the original ChimpACT splits. Independently checked original ChimpACT UUIDs.

No training, source export, test inference or external-video decoding was performed. The source notebooks, merged inputs, baseline and pilot weights were not changed. Detailed current counts are in `detector_readiness_checks.json`; the rerun's integrity evidence is in `detector_recheck/summary.json`. The existing behavior-oriented reports remain relevant for behavior work but should not be mistaken for detector requirements.

## What passed

- All nine recorded output checksums match the current files. SQLite integrity is OK and foreign-key violations are absent.
- Every row of `videos.csv`, `train.csv`, `validation.csv` and `test.csv` agrees with SQLite.
- All seven notebook code cells compile. The saved code hash matches the build record, and executing only its split logic against an in-memory database copy reproduces all 1,543 assignments.
- Named ChimpACT parent recordings and ChimpBehave focal recordings are kept together. No recorded source group, split unit or exact-file SHA-256 crosses splits.
- All 56,324 ChimpACT annotation rows match local source boxes, native labels, numeric IDs and derived video-frame positions. Annotation fingerprints also match.

These establish consistency. They do not prove exhaustive animal labels, correct pixel alignment in external footage, or absence of related-event/near-duplicate leakage.

## What is actually in the export

| Source | Video clips | Frames with at least one exported box | Box annotation rows |
| --- | ---: | ---: | ---: |
| ChimpACT | 163 | 16,028 | 56,324 |
| ChimpBehave | 1,021 | 193,372 | 193,372 |
| PanAf500 chimp subset | 359 | 103,722 | 140,629 |
| Total | 1,543 | 313,122 | 390,325 |

Counts cover the supplied train, validation and test metadata. They are not a recommendation to train on all partitions. Multiple animals create multiple rows in one image. Adjacent video frames are correlated; these are not 390,325 independent training images. The 1,021 ChimpBehave clips come from 50 inferred focal recordings. PanAf's 359 exported groups are only video IDs, not verified capture events.

The folder contains an index and annotations, not the original media. All recorded `container_path` entries point to the builder's `C:/Users/ganwe/Downloads/...` locations and are unavailable as recorded on this machine. All 163 ChimpACT MP4s exist at the known local project location. The external archives were not found in the supplied folder or known project data roots. Obtain their matching versions and use a path resolver; arbitrary other versions need fingerprint and alignment checks.

## Changes required before detector training

### 1. Keep the existing detector validation and test recordings reserved

The supplied merge intentionally makes a new split protocol. Among original ChimpACT assignments:

- 9 of 18 original validation videos move into merged training. They account for 851 of the baseline's 1,671 validation frames and 2,227 annotated animals.
- All 25 original test videos move into merged training.
- All 11 new ChimpACT test videos came from the original training set. Four original training videos also enter new validation.

Training on these new assignments and then evaluating on the original validation set would contaminate the comparison. Conversely, the current ChimpACT-trained baseline has already seen the ChimpACT portion of the new test set. Changing the split is not inherently invalid for a new, independently designed experiment; it is incompatible with a direct continuation of this baseline and reuse of exposed checkpoints.

For the next iteration, use the original ChimpACT train/validation/test groups. Add only independently reserved external training groups. Keep external validation separate and report it by source. Leave test evaluation disabled. Screen additions for exact and perceptual duplicates or related recordings of any protected data, including across source datasets.

### 2. ChimpBehave is not an exhaustive multi-animal detector export

The import selects only boxes with target ID 0 and assigns the focal individual one box per frame. Exactly one box is exported for every one of its 193,372 represented frames. This does not establish that only one chimp is visible. The [authors' dataset description](https://arxiv.org/html/2405.20025#S3) explicitly describes focal recordings that can also include other chimps.

Standard full-frame detection training treats unannotated objects as background. If another visible chimp lacks a box, a correct detection of it can be penalized. This conflicts directly with the objective of detecting every overlapping individual. Focal annotations can remain useful for behavior recognition.

Before using these full frames for RF-DETR, verify and annotate every eligible visible chimp, or use carefully audited frames known to have complete labels. An alternative is a dedicated partial-label training approach, which is additional work and should not be assumed to be supported by the existing RF-DETR adapter. A focal crop is also not automatically safe: it may still contain another unlabelled chimp.

### 3. Use detector-specific eligibility and preserve all boxes in each selected frame

`eligible_for_shared_training` is a behavior-supervision flag. It is not a detector eligibility policy. There are 13,687 rows excluded for unmapped behaviors, four ChimpACT rows without behaviors, and 97 rows excluded because numeric track IDs collide. An animal still needs its detector box when its behavior is unknown.

All boxes have finite positive geometry and retain positive area after clipping. There are 1,918 out-of-bounds boxes, so clip to validated image dimensions and verify remaining area. Group annotations by `(dataset, video, frame)` and export one full image with every accepted chimp box. Use one detector category, chimpanzee. Do not feed the 23-element behavior target vector to RF-DETR, duplicate an image for each individual, or remove selected animals while leaving their pixels unlabelled.

For ChimpACT, the 97 collision rows form 38 numeric-ID/frame keys. Their original `bbox_id_ori` UUIDs are distinct, with zero duplicate UUID/frame keys in the source. The merge discarded these UUIDs and retained only numeric `bbox_id`; 78 video/numeric-ID combinations have multiple original UUIDs. Restore both fields for tracking. Do not discard distinct spatial boxes merely because a numeric identity matches.

### 4. Restore explicit frame records and verified empty images

The merged sample table stores object rows. It has no explicit image table documenting annotated frames with zero objects. All 13 verified empty training frames and six verified empty validation frames in the current baseline are absent as frame records.

Retain the baseline's verified empty ChimpACT frames. For external data, consult the original per-frame annotation documents and annotation policy to distinguish verified empty frames from unannotated or omitted frames. A missing sample row is not sufficient evidence of a negative image. The same distinction matters when reconstructing chronological tracking clips with detection gaps.

### 5. PanAf grouping and annotation checks remain necessary

The [official PanAf description](https://obrookes.github.io/panaf.github.io/) documents frame-level full-body, species and intra-video identity annotations. Its multi-animal boxes make it a more direct candidate for detector augmentation than the current focal-only ChimpBehave export. Confirm all visible eligible chimps are labelled and check box conventions, occlusion treatment, small individuals, empty frames and frame-index alignment in the actual matching footage.

PanAf source groups equal video IDs. Obtain camera/site/time/event relationships where available, and screen for related clips and visual near-duplicates across splits. The absence of the same exact hash in two splits does not settle those relationships. Keep the chimp-only species restriction explicit.

### 6. Plan sampling and export for the actual detector

External sources contribute dense consecutive frames; ChimpACT is annotated every tenth source frame. Sample by time and recording, then select useful diversity and crowded examples. Avoid letting long, near-identical sequences dominate by raw row count. Keep diverse ordinary training cases alongside difficult cases.

The merge's last cell builds 16-frame, 224-pixel focal crops and a masked behavior loss. It is a behavior-reader demonstration, not an RF-DETR data loader. Use full images, complete per-image boxes, the existing RF-DETR COCO export conventions and a detector-specific manifest. Retain validation as the native `test` alias where required by the current trainer; do not expose the real test partition.

The notebook also expects itself at `REPO/notebooks/merge_three_chimp_datasets.ipynb`, which is absent here, and exports to `REPO/audit_work/...`. Its final export republishes existing kernel state rather than rebuilding it. Fix paths and require a clean ordered run before making a new build. The current supplied build's fingerprint and split replay passed; these are future reproducibility risks rather than proof of an inconsistent current export.

## Does the added data address overlap?

Using the supplied merged training assignments only as a metadata diagnostic:

| Source | Frames with boxes | Frames with 2+ boxes | Frames with a box pair IoU > 0.1 |
| --- | ---: | ---: | ---: |
| ChimpACT | 13,714 | 12,936 | 8,700 |
| ChimpBehave | 149,570 | 0 | 0 |
| PanAf500 chimp | 83,120 | 20,067 | 6,586 |

This is annotation-box geometry, not a physical occlusion label. ChimpBehave's zero means only one individual was exported, not that its footage contains no overlaps. These assignments must not be used unchanged for the existing baseline comparison. The counts show that ChimpACT already contains substantial crowding and that PanAf supplies candidate multi-animal examples. They do not show that the next model will improve, or that overlap-data scarcity is the only cause of errors.

## Two hypotheses and a small experiment plan

1. **Training variety:** limited visual diversity contributes to generalization errors. Adding independently sourced, complete chimp annotations will improve validation AP50:95 while protecting ChimpACT precision and recording-level performance.
2. **Individual separation:** insufficient effective image detail contributes to misses, merged boxes and poor localization in overlapping animals. Increasing input resolution will improve AP75 and fixed overlap-case review results while protecting non-overlap performance. If overlap sampling is tested instead, make it a separate experiment.

Both are hypotheses. Falling training loss with worsening validation behavior is consistent with a generalization problem, but cannot prove insufficient variety or determine its cause. Merely saying that overlap performance needs improvement defines a goal; specifying what change should improve it makes a testable hypothesis.

| Run | Training data | Resolution | Question |
| --- | --- | ---: | --- |
| A | Existing ChimpACT protocol | 512 | Current baseline |
| B | Same ChimpACT training + audited external training data | 512 | Does adding data help? |
| C | Same ChimpACT training as A | 640 | Does more image detail help? |
| D, optional later | Same data as B | 640 | Do the useful changes combine? |

Start independent controlled runs from the same released RF-DETR Small initialization. Keep evaluation settings, seed and other recipe choices fixed where possible. A fixed number of epochs gives different optimizer-update budgets when dataset size changes; document steps, exposures, wall time and schedule, and use a comparable update-budget control where feasible. A gain from adding external data does not isolate variety from extra quantity or compute.

Evaluate all candidates on the unchanged 1,671-frame ChimpACT validation set with the common evaluator. Use AP50:95 overall, AP75 and overlap errors for the target weakness, and precision at confidence 0.50, non-overlap cases and per-recording results as protections. Review the same fixed examples, including successes. Keep the existing native EMA validation AP checkpoint selection and label native versus common AP separately. Report any external validation by source; a pooled score can hide a regression on ChimpACT. For a promising detector, rerun the fixed trackers and inspect HOTA, IDF1, coverage and identity switches.

If the project later trains a joint behavior classifier, first revisit the existing behavior audit: unknown target semantics, missing positive classes, source shortcuts and the fixed-crop reader are additional concerns. They do not require solving the 23-class behavior mapping before a one-class detector can use independently audited boxes.
