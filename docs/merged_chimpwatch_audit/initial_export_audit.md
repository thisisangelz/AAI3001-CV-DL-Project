# Review of merged_chimpwatch_seed42_v1

> **Scope:** Historical audit of the first merge export. The source-only AP figures diagnose that old label/evaluation design; they are not current model accuracy. The final system uses separate task semantics and the v3 protocol. [Project overview](../../README.md).

Reviewed 30 October 2026. The exported split protects the inferred original recordings for ChimpACT and ChimpBehave. Recording groups were **not ignored** for those two sources. However, the export has substantial evaluation problems, and PanAf500 recording-event leakage remains unresolved.

The consolidated current findings, including the later notebook and original-track-ID checks, are in [the prioritized issue list](PRIORITIZED_ISSUES.md).

This initial review examined all 1,543 video metadata records and 390,325 annotation records in the CSVs and read-only SQLite database. The merger notebook was supplied afterward and is covered in [the notebook review](NOTEBOOK_REVIEW.md), including split replay, crop-reader problems and confirmation that its eligibility/unknown-mask handling is implemented. No source data or split assignments were changed. The reproducible export audit is `tools/audit_merged_chimpwatch.py`; its evidence files are beside this report.

**1. High priority: the partial labels permit nearly perfect scores from dataset membership alone.**

For every eligible ChimpBehave/PanAf500 row, exactly one shared target is positive and the other 22 targets are `-1` (unknown). These sources provide **zero explicit negative targets**, including for the other two mapped locomotion classes. For example, a walking row has moving=1, climbing=-1 and resting=-1. This preserves uncertainty about unannotated social behaviors, but also removes the comparisons needed to distinguish locomotion classes within those sources.

The following calculation uses only the manifest dataset field: predict a score of 1 for moving, climbing and resting on ChimpBehave/PanAf500, and 0 on ChimpACT. After masking unknown labels and pooling sources, its average precision is:

| Shared behavior | Validation AP | Test AP |
|---|---:|---:|
| moving | 99.37% | 99.56% |
| climbing | 100.00% | 100.00% |
| resting | 99.60% | 99.20% |

See `dataset_shortcut_baseline.csv`. This is an oracle metadata baseline, not a trained image model and not evidence that a particular model cheated. It demonstrates that the evaluation can reward recognizing the source instead of behavior. Visual differences between sources could make this shortcut learnable.

Climbing is the clearest case: all 323 known test positives come from the two partially labeled sources, which supply no known negatives. ChimpACT supplies 5,991 known test negatives and no positives. Merely separating the sources ranks every positive above every negative. Evaluating masked AP on ChimpBehave or PanAf500 alone would be even less informative: each supported class has only positive known targets.

For training, positive-only external supervision also provides no penalty for predicting all three locomotion labels on external footage. This is a supervision/evaluation design problem, distinct from the same recording crossing splits. Masking `-1` correctly is necessary but does not solve it.

Recommended change: retain unknowns for behaviors a source never annotated, but establish valid negatives among the mapped locomotion categories where the annotation definitions justify exclusivity. Alternatively, use a separate locomotion classification head for the two single-label sources and a multilabel ChimpACT head. Report metrics separately by source and label coverage; do not rely on the current pooled masked AP. The source differences in annotation design are documented in the [ChimpBehave paper](https://arxiv.org/html/2405.20025).

**2. High priority: validation and test cannot assess many advertised behaviors.**

Validation has no positives for 10 of the 23 target classes; test has none for 11. This is independently reproduced from the eligible target vectors, not just copied from the build record.

Test lacks eating, manipulating object, aggressing, begging, being begged from, taking object, losing object, carrying, being carried, erection and displaying. Validation lacks aggressing, begging, being begged from, taking object, losing object, carrying, being carried, playing, erection and displaying.

| Behavior | Train positives | Validation positives | Test positives |
|---|---:|---:|---:|
| eating | 2,895 | 300 | 0 |
| manipulating object | 659 | 5 | 0 |
| playing | 3,898 | 0 | 20 |
| carrying | 405 | 0 | 0 |
| erection | 1 | 0 | 0 |

These are annotation rows, not independent clips or events. The 20 playing test positives all occur in one video and one recording group. Every climbing positive in validation/test comes from the two partially labeled sources; ChimpACT itself has none there.

A class without positive test examples cannot measure positive detection ability. Treat its AP as unsupported, with an explicit averaging policy; silently dropping unsupported classes or inserting zeros changes what the reported macro score means. Validation cannot tune useful class-specific thresholds for absent classes.

Use group-constrained class balancing when constructing a revised split, while acknowledging that coverage of all 23 classes in all three splits is impossible with these annotations. Erection has one positive row in one group; begging and being begged from occur in one group each, and taking/losing object in two groups each. Duplicating or dividing those recordings across splits would create dependence. Define an evaluable class set, report rare classes separately, or collect additional independent recordings.

**3. The actual recording split is partly sound; PanAf500 needs stronger metadata.**

| Dataset | Group definition verified from filenames | Train / validation / test groups | Groups crossing splits |
|---|---|---:|---:|
| ChimpACT | Remove `_clip_START_END` | 19 / 2 / 2 | 0 |
| ChimpBehave | Remove `_START_END`, retaining e.g. `Benga4` | 40 / 5 / 5 | 0 |
| PanAf500 chimp subset | Entire video ID | 287 / 36 / 36 | 0 |

All ChimpACT clips from a named parent recording stay together. All ChimpBehave segments from a named focal recording stay together. The latter's 50 groups agree with the 50 focal recordings described in the [dataset paper](https://arxiv.org/html/2405.20025). No group-name extraction mismatches were found. The split-unit hashes also never cross splits.

For PanAf500, `source_group` equals `video_key`, so its zero-overlap check only proves that the same video ID is not reused. The export contains no camera, site, recording timestamp or event ID. Related camera-trap clips, neighboring recordings, repeated backgrounds and re-encoded copies therefore cannot be excluded. PanAf's [official description](https://obrookes.github.io/panaf.github.io/) identifies it as camera-trap footage with frame-level labels and intra-video identities.

There are no **recorded exact-file SHA-256 values** crossing splits, including across sources. This is useful evidence against exact duplicate files as recorded by the builder. This audit did not recompute all video hashes or compare decoded frames. Different encodings or overlapping excerpts can have different hashes. Obtain site/camera/time/event metadata and group related events; screen representative frames or clips for perceptual matches across splits.

Only two ChimpACT parent recordings support each held-out split. Thousands of nearby annotated frames do not provide thousands of independent trials. Use recording-level resampling or repeated grouped folds to assess variability. The requested 80/10/10 ratios are group ratios, so different annotation/video percentages are expected and are not themselves a split error.

**4. Animals and environments overlap across splits.**

All nine ChimpACT track IDs present in test also occur in train. The four ChimpBehave animal-name prefixes in test (Benga, Colebe, Garissa and Xindra) also occur in train; all three validation prefixes occur in train as well. ChimpBehave animal names were inferred from filenames, not from an independent identity registry. Do not interpret PanAf track IDs as identities shared across videos.

This permits appearance and environment shortcuts. It is acceptable for evaluating new recordings of a familiar population, but cannot establish performance on unseen animals, zoos or camera sites. Such claims need identity/site holdouts. Holding out whole source datasets is a separate cross-domain experiment, and only behaviors with compatible, evaluable labels can be compared.

**5. Reusing models trained under earlier splits can introduce actual contamination.**

The export intentionally creates a new split protocol. PanAf's `original_split` field shows that 26 originally test videos and 19 originally validation videos now belong to train. Of the 36 new PanAf test videos, 30 originally belonged to train.

All 11 new ChimpACT test videos belonged to the earlier training split in the local `data/ChimpACT_release_v1/splits/train.csv`. They also belonged to the repository's earlier AVA training export. Therefore a behavior classifier or adapted encoder previously trained on those videos would already have seen the new held-out content. Freezing that encoder would not remove the exposure. No such checkpoint reuse is demonstrated by this export; this is a concrete condition to check before training/evaluation.

Check checkpoint provenance, dataset-level adaptation, learned feature transforms and earlier tuning against the new held-out IDs. Generic independently pretrained feature extraction does not itself invalidate a split. PriVi's [paper](https://arxiv.org/html/2511.09675#Sx3) also reports a small unlabeled overlap with the original PanAf training set during contamination screening; resplitting changes the assumptions behind that screen. The export does not identify whether those particular videos entered a new held-out split.

Do not compare resulting numbers directly with official benchmark results: the held-out videos, label vocabulary, species subset and evaluation unit differ.

**6. Filtering, cropping and temporal sampling need explicit reader support.**

The split CSVs preserve all annotation rows, including rows flagged ineligible:

| Split | CSV rows | Eligible rows |
|---|---:|---:|
| train | 308,512 | 298,142 |
| validation | 39,348 | 37,621 |
| test | 42,465 | 40,774 |

There are 13,788 ineligible rows: 13,687 unmapped source-label records, four ChimpACT rows without behavior annotation, and 97 ambiguous duplicate video/frame/track records. The 97 records form 38 keys, often with different boxes sharing a track ID; they are not necessarily duplicate images. The builder correctly excludes them through the eligibility flag, but a reader that ignores that flag reintroduces them.

There are also 1,918 out-of-bounds boxes. Every box is finite and has positive area, and none becomes empty after clipping to its video's dimensions. Clip coordinates before extracting crops. The compact split CSVs omit the detailed box/duplicate flags; those remain in SQLite.

Treat target -1 as unknown in both loss and metrics. Passing it directly to a binary loss or changing every unknown to zero is invalid. If using masked losses, choose and document normalization/source weighting: an eligible ChimpACT row has 23 known targets, while an external row has one. About 84% of eligible training rows come from the two external sources, so row count alone does not describe their learning contribution.

The data mixes ChimpACT annotations every tenth video frame with dense frames from the other sources, and ChimpBehave segment labels are repeated over constituent frames. Keep the exported split when generating windows/crops/features. Splitting derived windows or cached features randomly would defeat the grouping. Sample rates also differ (24, 25 and some recorded 50 fps); define temporal windows in seconds or resample consistently. There are 126 ChimpBehave videos shorter than 20 frames, requiring an explicit short-clip policy.

`container_path` still points to the builder's `C:\Users\ganwe\Downloads\...` files/ZIPs. The merged archive contains metadata and annotations, not the original footage. A path resolver and the source files are needed to consume it on another machine.

**Checks that passed.**

All nine output checksums match. SQLite integrity is OK with no foreign-key violations. Every row in all three split CSVs and `videos.csv` matches the database. No sample references a missing video, every frame index is in bounds, and the build's class-coverage counts are accurate. `mapping_review.csv` contains exactly the 13,687 records marked for mapping review.

All 163 local ChimpACT annotation-file hashes and the action-list hash match the builder's fingerprints. All 56,324 original ChimpACT annotations agree with the exported native labels, track IDs, boxes and frame positions. The zero-based JSON behavior IDs versus one-based `action_list.txt` IDs are handled correctly. The common walking/running, climbing up/down and sitting/standing mappings agree with the [ChimpACT ethogram](https://arxiv.org/html/2310.16447#A1); broader cross-source compatibility still requires the supervision decisions above.

**Recommended order of work.**

1. Decide whether the target is familiar-population behavior recognition, unseen animals/sites, or cross-dataset transfer.
2. Fix the shared-label supervision/evaluation design and define a supported class set.
3. Obtain PanAf recording-event metadata, retain the current parent groups for the other sources, and rebuild a group-constrained split with documented class support. Freeze its manifest before training.
4. Audit checkpoint provenance and ensure the reader respects grouping, unknown masks, eligibility, crop bounds and temporal units.
5. Report per-source/per-class results with independent-group support, plus a dataset-membership baseline and recording-level uncertainty.

To reproduce the metadata audit from the repository root: `python tools/audit_merged_chimpwatch.py`. It uses only the standard library, opens SQLite read-only, and writes evidence under `docs/merged_chimpwatch_audit`.
