# Prioritized issues with the three-dataset merge

Based on the supplied seven-cell merger notebook, every exported CSV row, JSON metadata, read-only SQLite checks, and the local original ChimpACT annotations. The notebook source hash matches the build record, and replay reproduces every video assignment. Original ChimpBehave/PanAf archives and decoded video content were not independently reviewed here. Supporting checks and code references are in `NOTEBOOK_REVIEW.md`, `summary.json`, `notebook_review_checks.json`, and `track_id_and_action_checks.json`.

This list distinguishes confirmed defects/design weaknesses from conditional leakage risks. No cross-split parent-recording overlap was found for ChimpACT or ChimpBehave. PanAf's broader recording relationships remain unknown. The notebook builds an index and demonstrates a reader/loss; it does not train a model or implement an evaluator.

1. **Critical, confirmed: external-source supervision permits behavior-free evaluation shortcuts.** Cell 3, `make_targets`; Cell 7, `masked_behavior_loss`.

   ChimpBehave/PanAf500 provide one positive shared target and 22 unknowns per eligible row, with no explicit negatives even between the three mapped locomotion classes. Predicting moving, climbing and resting together is not penalized on those sources. If downstream evaluation pools sources and masks unknown labels, a rule using only dataset membership achieves test AP of 99.56% for moving, 100% for climbing and 99.20% for resting. No behavior analysis is required for this baseline. This can produce excellent-looking metrics without learning the intended distinctions.

   Establish justified negatives among source-appropriate locomotion alternatives, or use separate locomotion and ChimpACT multilabel tasks/heads. Keep genuinely unannotated actions unknown. Report per-source results and explicitly test source-only baselines. Do not change all unknowns to negatives.

   This is also an annotation-coverage limitation: only ChimpACT contributes supervision for the other 20 shared classes. Combining the sources does not create 23-class action annotations for forest footage or for every ChimpBehave box. The 13,687 unmapped records retain native labels but add no shared-task supervision; hanging, sitting-on-back and camera interaction remain outside the trained shared vocabulary.

2. **Critical, confirmed: the held-out splits cannot evaluate the advertised class set.** Cell 5.

   The assignment balances source-dataset strata, not class coverage. Validation has no positive examples for 10 of 23 classes; test has none for 11. Eating has 2,895 train positives but no test positives. Playing has 3,898 train positives, zero validation positives, and 20 test positives in one video. ChimpACT has no climbing positives in either held-out split. Missing classes are printed and exported rather than addressed by the split design.

   An absent positive class cannot measure positive detection ability, and its validation threshold cannot be meaningfully tuned. Even training coverage is extremely weak for some classes: erection has one positive row in one recording; begging/being-begged-from occur in one group each. Define an evaluable vocabulary and predeclared recording-level class-coverage constraints. Full three-way coverage of all 23 classes is impossible with the current independent examples. Never divide the only recording of a rare class across splits to manufacture coverage.

3. **Potentially critical, conditional: checkpoints trained under earlier splits may already have seen the new test videos.** Cell 5's new protocol and exported split metadata.

   All 11 merged ChimpACT test videos were in the earlier local training split and earlier AVA training export. Thirty of 36 merged PanAf test videos were originally PanAf train videos. Any behavior-trained classifier, adapted encoder, or learned preprocessing fitted on those videos would contaminate the new held-out evaluation if reused. Freezing a previously exposed encoder does not undo exposure.

   Check provenance before selecting weights/caches. Use checkpoints whose training data respect the new held-out set, and rebuild learned artifacts where needed. This is not proof that the current project reused such a model. Independently pretrained base features are not invalid simply because features are also extracted for test inference. The new protocol also cannot be compared directly with official benchmark numbers.

4. **High impact, unresolved: PanAf recording-event leakage and perceptual duplicates have not been ruled out.** Cell 4's PanAf registration; Cell 5's exact-hash union.

   PanAf sets `source_group` equal to the individual video ID. No camera/site/time/event metadata is used. Adjacent clips from a common capture event, overlapping excerpts, and re-encoded copies can cross splits without sharing an ID or exact SHA-256. There is no decoded-frame/perceptual screening. SHA grouping works correctly for byte-identical files but cannot establish wider independence.

   Obtain recording-event metadata, group related events before splitting, and inspect cross-split perceptual matches. Repeated camera backgrounds also limit claims about unseen locations; this is distinct from an exact event duplicated across splits. ChimpACT/ChimpBehave's filename-derived parent-recording groups are protected, but that check is not a universal proof against all near-duplicates.

5. **High priority, confirmed: ChimpACT appearance-track identifiers are lost.** Cell 4.

   The importer retains numeric `bbox_id` as `native_track_id` and drops original `bbox_id_ori`. Numeric ID 23 is assigned to multiple spatially distinct boxes in the same frame, distinguished by their original UUIDs. The 97 rows flagged as duplicate track/frame records all use that numeric ID. No original `(video, frame, bbox_id_ori)` keys collide. There are also 78 `(video, numeric ID)` combinations containing multiple original UUIDs.

   Preserve biological/source identity and appearance-track ID separately. Use the original UUID for appearance-track sequences, scoped to the video, while retaining numeric identity metadata. Review the 97 exclusions after restoring those distinctions. Otherwise trajectories, crop tubes, or per-chimp statistics can combine separate tracks, even if frame-level boxes and action names remain correct.

6. **High priority if adopted for training, confirmed: the example reader's crop can lose its target.** Cell 7, `read_merged_example`.

   One center-frame box is reused unchanged across all 16 frames. It does not follow the chimp or form a union over its trajectory. In annotation-geometry checks, 10,218 eligible windows have less than half the target's box retained at an annotated endpoint, including 521 with zero overlap (299 ChimpBehave and 222 PanAf). These are overlapping sample windows, not independent recordings, and pixels were not inspected.

   This can pair an action label with background or a different chimp. Build padded track-union crops or aligned per-frame tubes using reliable track IDs, interpolating sparse ChimpACT annotations where appropriate. Fix the track-ID distinction before constructing such tubes. This reader issue does not mean the exported boxes themselves were changed incorrectly.

7. **Medium/high, confirmed: temporal context varies with source FPS.** Cell 7.

   The reader ignores FPS and takes consecutive frames. Sixteen frames span a first-to-last interval of 0.625 seconds at 24 FPS, 0.60 seconds at 25 FPS, and 0.30 seconds at 50 FPS. All rates occur in the export, including 35 ChimpACT videos at 50 FPS. Motion is therefore represented at inconsistent temporal scales; the short default context may also be unsuitable for some target behaviors or backbones.

   Define time-based windows and a model-appropriate sampling policy. Short clips repeat their final frame; document that padding policy and decide how very short clips should be used. There are 126 ChimpBehave segments shorter than 20 frames. Repeated frames cannot supply missing motion.

8. **Medium/high, confirmed design issue: weighting and sample counts do not reflect equivalent independent evidence.** Cell 7's loss and per-frame export.

   The loss averages known entries, not samples or sources. ChimpACT contributes 23 terms per eligible row versus one for each external row. It supplies 15.69% of eligible training rows but 81.06% of known entries. These percentages are not exact gradient magnitudes; prediction errors and batching also matter. Source/class weighting needs an explicit objective.

   In addition, ChimpACT is sampled every tenth frame while other sources contribute dense adjacent frames; ChimpBehave repeats segment labels over every constituent frame. Long or near-static tracks contribute many highly correlated windows. Choose temporal/track/event sampling and explicit weighting rather than assuming the three raw row counts represent comparable data. Measure uncertainty by independent recordings rather than by individual overlapping windows.

9. **Medium/high depending on deployment, confirmed limitation: the test set contains familiar identities and environments.** Exported identities/groups.

   All nine ChimpACT identities in test and all four ChimpBehave animal-name prefixes in test also occur in train. The latter are filename-derived identity proxies. The split cannot establish performance on unseen animals, zoos, or camera sites. Each ChimpACT held-out split contains just two parent recordings, making its conclusions sensitive to those few sessions.

   Decide whether deployment concerns new recordings of familiar animals or unseen populations/sites. For the latter, add identity/site holdouts or separate transfer experiments with compatible labels. For the former, describe the scope accurately and quantify recording-level variability. Identity overlap is not automatically erroneous leakage under a familiar-population protocol.

10. **Medium, reproducibility risk: the export cell can publish stale in-memory data with new metadata.** Cell 6.

    Cell 6 exports `db` already built in earlier cells. It does not rebuild targets/splits from the current settings, even though it records current variables and hashes currently saved notebook code. Changing the seed or saving edited earlier code and rerunning only export can therefore misdescribe what generated the database. Integrity and zero-group-overlap checks need not fail.

    Require an ordered clean rebuild or a deterministic build function/script; verify output assignments against configuration. No such inconsistency was found in the supplied seed-42 export: its source fingerprint matches and its split assignments replay exactly.

11. **Lower priority, confirmed portability limitation: paths and the reader depend on the builder's environment.** Cells 1 and 7; exported `container_path`.

    The notebook hard-codes its former location under `notebooks`, which is absent in this checkout. Outputs go to `audit_work`, separate from the supplied export folder. Exported media paths point to the builder's Downloads directory. The merged archive contains metadata/annotations rather than all original footage. The reader queries the in-memory `db` rather than independently opening the saved database.

    Make notebook/input/output/media paths configurable, identify the exact dataset build used for training, and provide a reader that can open the saved index plus remapped media roots. These issues can stop a clean run or cause a user to consume an old build; they do not prove existing labels are wrong.

12. **Lower priority, confirmed performance limitation: the reader repeats video I/O and decoding for overlapping examples.** Cell 7.

    Each call reopens the media/ZIP member and decodes from the beginning to the requested window. Dense, overlapping samples repeatedly read and decode nearly identical content. The three successful example calls only demonstrate shape compatibility, not practical training throughput. Use a cached/indexed or clip-batched reader, or planned feature extraction, before scaling training.

**Existing safeguards that should not be misreported as additional bugs.**

The current example reader respects eligibility, clips crop coordinates, and masks unknown labels correctly. The CSVs preserve 13,788 ineligible rows for auditing (13,687 unmapped, four without behavior labels, and 97 merged-key collisions); downstream readers must carry those safeguards forward. The 1,918 out-of-bounds boxes have positive clipped area and are clipped by the example reader. These conditions are disclosed/handled, although the track-ID cause of the 97 collisions should be fixed.

All nine recorded output checksums matched. CSVs matched SQLite, frame indices were within recorded bounds, and ChimpACT native labels/boxes/derived keyframe positions matched local originals. No behavior-ID off-by-one error was found. These checks establish internal consistency, not decoded-video annotation correctness or freedom from every possible leakage path.
