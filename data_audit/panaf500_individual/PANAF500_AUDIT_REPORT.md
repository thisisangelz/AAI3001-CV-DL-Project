# PanAf500 individual data audit

Strict scope: **PanAf500 only**, original source plus its existing chimp-only derivative. Generated 2026-10-23T11:20:55.608014+00:00. Fixed seed **42**. Fresh source counts/geometry/hashes/decoded frames; no conclusions or code imported from any other dataset audit. No harmonisation, cleaning, split redesign, model/embedding downloads, inference, training or Cleanlab. Existing acquisition/schema reports were used only to locate files and understand expected schema, not as validation results.

## 1. Executive Summary

| Issue | Severity | Status | Evidence | Why it matters | Recommended next action |
|---|---|---|---|---|---|
| Chimp derivative lineage | INFORMATIONAL | CONFIRMED | 140629/140629 canonical rows match; filtered JSONs/manifests match | Species, native actions, geometry, frames and splits preserved | Keep immutable; no repair needed from these checks |
| Missing camera/site/event provenance | HIGH | CONFIRMED | No such fields in all 500 raw JSONs; no verified capture-time mapping in available metadata | Camera/site independence cannot be established | Request original camera/site/deployment/event mapping before camera-disjoint evaluation claims |
| Raw annotation geometry | MEDIUM | CONFIRMED | OOB=226; fully outside=0 | Boundary handling may affect later crops | Review magnitude/visible fractions; no automatic clipping/removal |
| Exact duplicate files / sampled RGB | MEDIUM | NO EVIDENCE FOUND | file pairs=0, cross-split sampled RGB pairs=0 | Content equality differs from shared background | Keep full-file versus sampled-frame conclusions separate |
| Cross-split perceptual similarity | MEDIUM | CANDIDATE | 3309 sampled pairs at Hamming <=6; 32 curated review pairs | Similar scenes may enable shortcuts, but pHash is not a duplicate or camera-ID verdict | Review pairs and obtain group provenance |
| Visual chimp recording overlap / adjacency | HIGH | CANDIDATE | PAIR028: Chimp-only PS15iS5Qt8 (train frame index 0) versus wHoVAwnlbt (test index 359): near-identical scene/subject placement, both displayed clocks 2014-07-12 11:30:11; pHash distance 2, exact RGB false. Strong content-overlap candidate, not confirmed full-video equality.; PAIR032: Chimp-only eq6EfKJejN (validation index 279) versus FcgS9JRzOl (train index 119): matching forest layout, displayed clocks 2013-02-07 09:11:37 versus 09:11:00, a 37-second difference; pHash distance 2, exact RGB false. These frame clocks are not verified clip-start/capture timestamps or camera IDs. | Possible overlapping or nearby source recordings across split roles | Inspect full clips and obtain recording provenance before an independence claim |
| Burned-in metadata in source pixels | MEDIUM | CONFIRMED | MEDIUM / CONFIRMED: burned-in Bushnell brand text and displayed date/time strings occur in reviewed source frames across train, validation and test, including chimp-only videos. HIGH / CANDIDATE: matching scene/content and source clocks in PAIR028 and PAIR032 warrant cross-split recording-overlap/adjacency review. These findings do not establish model reliance, verified camera IDs, or whole-video duplication. | Pixel text is potentially visible to an RGB learner, unlike unexposed container tags | Quantify overlays and consider a separately approved masking/ablation experiment later; no source changes |
| Technical split signatures | MEDIUM | NO EVIDENCE FOUND | 0 strong descriptive signature rows; see technical_split_bias.csv | Domain differences are not automatically direct metadata leakage | Separate raw-source/species composition from chimp-only technical distributions |
| Native class/frame dependence | HIGH | CONFIRMED | 140629 chimp instances; 1207 descriptive consecutive runs | Instance count is not independent event count | Report per-class video support, absent splits and uncertainty |
| Source preservation | INFORMATIONAL | CONFIRMED | PASS | All protected raw/derivative files compared | Only propose future derivatives after review |

## 2. Dataset Inventory

Actual roots: `data/PanAf500/videos/` for original MP4s; `data/PanAf500/annotations/{train,validation,test}/` for raw JSON; `data/PanAf500_chimp/annotations/` for filtered JSON; `data/PanAf500_chimp/manifests/` for inclusion/exclusion references and flags. The canonical native chimp table is `dataset_harmonisation/panaf500_chimp_annotations.csv`; the existing PanAf500-only mixed-frame table was protected as well. No harmonised common-action or cross-dataset comparison file was opened. Split membership comes from raw annotation directories, not filenames.

| Scope | Videos | Chimp instances | Gorilla instances |
|---|---|---|---|
| source | 500 | 140629 | 60801 |
| chimp derivative (JSON references + canonical CSV) | 359 | 140629 | 0 |

All **500 source MP4s** were fully sequentially decoded, not merely opened: **0 failures**. Raw JSON files=500; filtered JSON files=359. Source videos/annotations form a one-to-one ID match; missing/extra metadata-versus-annotation IDs cause a critical stop. Zero-byte protected files=0; unexpected media/annotation extensions=0. Case-folded duplicate source-video basenames={}; duplicate raw annotation basenames={}. Matching raw/filtered JSON basenames are deliberate lineage, not duplicate independent data. The derivative references original MP4s; it does not require a second physical video copy.

`dataset_inventory.csv` contains all **1370 protected files**, size, SHA-256 and roles. `video_metadata.csv` contains split, species counts, decoded/header frames, FPS, duration, geometry, codec, estimated whole-file bitrate, audio and verified video-ID grouping. Bitrate includes container/audio overhead. Raw and chimp-only technical summaries are separate. Empty finding tables retain headers.

## 3. Species Filtering / Chimp Derivative Integrity

**Major prerequisite gate: PASS.** Independently parsed every current raw detection. Species encoding is an instance-level literal string (`chimpanzee` or `gorilla`), not a numeric species ID. Recomputed video categories: **{'gorilla_only': 141, 'chimp_only': 359}**. Unknown species instances=**0**; mixed-species frames=**0**. These are annotation-metadata findings, not appearance-based species judgements.

The **359 filtered JSONs** were compared frame by frame against the raw ordered list restricted to exact `species == chimpanzee`. Species, action, track, box values and order were preserved. Full frame coverage, original video path, split directory, gorilla/unknown exclusion flags and filter metadata were checked. All 500 inclusion-manifest rows were independently checked for raw species counts, keep/exclude flags and source identity. Gorilla-only sources are preserved, not deleted.

Canonical CSV checks: **140629 rows checked**, **140629 exact lineage matches**; component failures **{'video': 0, 'split': 0, 'frame_id': 0, 'frame_index': 0, 'species': 0, 'action': 0, 'track_id': 0, 'bbox': 0, 'annotation_source': 0, 'source_video_path': 0, 'video_exists': 0, 'source_exists': 0, 'timestamp': 0, 'fps': 0, 'dataset': 0, 'gorilla_flags': 0, 'native_action_id': 0}**. Missing raw chimp keys=0, unexpected/gorilla keys=0, extra duplicate canonical rows=0. Key is `(split, video, raw frame_id, original detection index)`. Canonical frame index equals raw frame_id minus one; ape ID 0 is valid. Native strings and float XYXY boxes are compared directly. Timestamp is zero-based video-local frame/FPS with <=1e-8-second rounding tolerance; it is not a capture date/time. Native action ID is blank because source JSON supplies no numerical action ID.

`species_filter_verification.csv` covers every source video; `chimp_derivative_lineage_check.csv` covers every canonical row; `chimp_derivative_exclusions.csv` explains every omitted source video. All **141** excluded sources were recalculated as gorilla-only, not assumed. `mixed_species_frames.csv` has headers even when empty. If mixed frames are discovered later, excluded gorillas must remain explicitly flagged because an unlabelled ape is not automatically harmless detector background. No filter was changed.

## 4. Native Annotation Integrity

Raw schema verified across all files: root `video, annotations`; each frame `frame_id, detections`; each detection `bbox, ape_id, species, behaviour`. Exact observed schema counts are in `lineage_gate_summary.json`. There are **9 native behaviour strings**:

| native_action | native_numeric_id | native_value_type | ordering_note |
|---|---|---|---|
| camera_interaction |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| climbing_down |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| climbing_up |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| hanging |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| running |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| sitting |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| sitting_on_back |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| standing |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |
| walking |  | single string per instance | lexical audit ordering only; raw annotations supply no numeric action IDs/order |

Every detection stores **one string**, not an action list or multi-hot target. Several apes/actions can occur in one frame; that is not multi-label annotation of a single instance. A track may change action over time. There is no supplied numeric action-ID/class-order field; `audit_lexical_order` is only a stable report order, not a publisher ID. All labels, including camera_interaction and sitting_on_back, are retained literally. Semantic misspellings/label correctness cannot be ruled out solely from consistent observed strings; no external harmonised taxonomy was used as truth.

Raw frame IDs are **1-based** and converted only in audit references to index=ID-1. Fresh annotation issue rows: **0**, types **{}**. Numeric track IDs recur across videos/splits; they are only defensible as `(video, ape_id)` keys. `track_id_scope.csv` measures within-video continuity/gaps and cross-video reuse. Gaps can be occlusion/re-entry, not proved reassignment. Biological identity leakage **could not be assessed from available metadata**.

Boxes are original-pixel **[x1,y1,x2,y2]**. Continuous XYXY bounds are [0,width] and [0,height]. Fresh box counts: **{'total_boxes': 201430, 'nonchimp_boxes': 60801, 'strict_valid': 200971, 'chimp_boxes': 140629, 'huge_box': 233, 'partially_outside': 226, 'chimp_partially_outside': 225, 'mild_<=2px': 117, 'greater_than_2px': 109, 'chimp_huge_box': 122}**. Negative coordinates are distinct from negative/inverted extent. OOB records: **226**, fully outside **0**, maximum edge overshoot **10.00px**, maximum outside fraction **7.76%**. Mild overshoot is <=2px, not a usability verdict; tiny means min dimension <4px or area <16px²; huge means >90% of image area. Categories may overlap. `bbox_integrity_issues.csv` and `out_of_bounds_boxes.csv` retain raw geometry and source detection indices. No clipping, rounding, removal or correction occurred.

## 5. Split / Camera / Site Dependence

| split | source_videos | chimp_containing_videos | gorilla_only_videos | chimp_instances | gorilla_instances | unknown_instances |
|---|---|---|---|---|---|---|
| train | 400 | 301 | 99 | 112104 | 42609 | 0 |
| validation | 25 | 25 | 0 | 14744 | 0 | 0 |
| test | 75 | 33 | 42 | 13781 | 18192 | 0 |

The train/validation/test directories are the existing publisher/download split definitions. Current local metadata do not explain the split-generation method. Notably the raw validation set has no gorilla annotations; raw-source species composition must not be mistaken for chimp-only action performance. The derivative preserves the original split of every retained video/instance.

**HIGH / CONFIRMED limitation:** no verified camera/site/deployment/event/session/capture-time field exists in the current raw annotation schema, canonical native derivative or inclusion manifest. Video stems are opaque identifiers. Their lexicographic proximity and repository modification/download timestamps are not event adjacency or capture time. The highest verified key available is **source video ID**; it is not a camera or real-world recording-event identity. Do not fabricate a common `unknown` group, infer biological identity, or claim a camera-disjoint test.

`group_metadata_availability.csv` makes the missing structured metadata explicit for every video. `group_split_overlap.csv` has no verified camera/site overlap records; this means **unassessable**, not zero shared cameras. However, visual review found readable burned-in clocks in selected source pixels. `temporal_group_relationships.csv` records **2 visual candidates**, explicitly distinguished from verified group/event membership. These manual transcriptions are not trusted capture metadata: camera-clock accuracy, timezone, and synchronization are unverified. Same-event/adjacent-event/unrelated categories cannot be assigned across the complete dataset. Within-video source IDs are split-consistent, but that does not rule out repeated camera/background/event context across different IDs. Container movie creation fields are not promoted to recording timestamps. Request original camera/site/deployment/event/capture-time metadata before stronger independence claims.

| video_a | split_a | video_b | split_b | capture_time_a | capture_time_b | relationship | evidence | status |
|---|---|---|---|---|---|---|---|---|
| PS15iS5Qt8 | train | wHoVAwnlbt | test | 2014-07-12 11:30:11 | 2014-07-12 11:30:11 | possible overlapping source recording; visually inferred, unverified | visual_review/near_duplicates/pair_028.png; Chimp-only PS15iS5Qt8 (train frame index 0) versus wHoVAwnlbt (test index 359): near-identical scene/subject placement, both displayed clocks 2014-07-12 11:30:11; pHash distance 2, exact RGB false. Strong content-overlap candidate, not confirmed full-video equality. | CANDIDATE; manually read source-pixel clocks, not verified capture metadata |
| eq6EfKJejN | validation | FcgS9JRzOl | train | 2013-02-07 09:11:37 | 2013-02-07 09:11:00 | possible nearby recordings in same scene; visually inferred, unverified | visual_review/near_duplicates/pair_032.png; Chimp-only eq6EfKJejN (validation index 279) versus FcgS9JRzOl (train index 119): matching forest layout, displayed clocks 2013-02-07 09:11:37 versus 09:11:00, a 37-second difference; pHash distance 2, exact RGB false. These frame clocks are not verified clip-start/capture timestamps or camera IDs. | CANDIDATE; manually read source-pixel clocks, not verified capture metadata |

## 6. Exact Duplicates

Full SHA-256 for every source MP4: **0 exact file pairs**, **0 cross-split pairs**. Reused hashes from this run's complete pre-audit snapshot, not a prior download conclusion. `exact_duplicate_videos.csv` is independent of filenames.

Ten deterministic uniform frame positions per source video, up to the number of unique valid positions: **5000 samples**. Full decoded RGB plus shape was hashed before any contact-sheet resizing. Raw samples are lossless PNGs. Exact sampled frame pairs **0**, of which cross-split **0**; see `exact_duplicate_frames.csv`. Equal pixels in one sampled frame are not proof of identical full video. No match in 10 samples does not certify all-frame uniqueness. Same camera-looking background with different pixels is distinct evidence.

## 7. Near-Duplicate Candidates

**MEDIUM / CANDIDATE.** 32x32 grayscale DCT pHash, low 8x8 coefficients, DC bit suppressed, Hamming **<=6**. Radius-complete seven-block index, then exact Hamming check; compared different split roles only. Indexed cross-split candidate comparisons **100698**; **3309 radius-qualified pairs exported in full**, no nearest-neighbour truncation. Video/group, split, frame, local time, species, exact equality and actual frame action sets are recorded. `same_camera_site` and `same_event` remain **unknown**, not false. All raw species are included in this source audit; chimp-only lineage is checked separately.

Curated **32** distinct video pairs prioritise exact matches if present, pHash 0, lowest nonzero distances and scene/context review, with a per-video display cap to reduce redundancy. No verified camera/event metadata exists to rank by those identities. Individual pair sheets under `visual_review/near_duplicates/` are lossless, unscaled source panels with visibly added AUDIT margins/captions; `visual_review_pair_index.csv` contains blank human decision fields. Low pHash can be driven by static background, darkness or similar coarse layouts and is not automatically confirmed duplicate footage, species mislabelling or LEAKAGE.

## 8. Visual Leakage / Shortcut Cues

MEDIUM / CONFIRMED: burned-in Bushnell brand text and displayed date/time strings occur in reviewed source frames across train, validation and test, including chimp-only videos. HIGH / CANDIDATE: matching scene/content and source clocks in PAIR028 and PAIR032 warrant cross-split recording-overlap/adjacency review. These findings do not establish model reliance, verified camera IDs, or whole-video duplication.

The four contact sheets show daylight colour and monochrome/night-like footage, strong exposure differences, forest-floor/trunk layouts and static-looking backgrounds. Multiple curated pairs show closely matching trunk, leaf and ground layouts despite subject changes: BACKGROUND_SHORTCUT_RISK / CANDIDATE, not a causal model finding. Burned-in text is digital source-pixel content, distinct from physical environmental features and from grey AUDIT captions outside source panels. No obvious source behaviour labels, bounding-box overlays, filenames, enclosure identifiers or physical site signs were identified in this reviewed sample; no dataset-wide absence is claimed. Bushnell is a brand, not a unique camera ID. PAIR028 shows the same displayed second and near-matching chimp position across train/test; PAIR032 shows matching scenery and displayed times 37 seconds apart across validation/train. Camera clocks and recording provenance remain unverified. None of these observations authorises automatic grouping, deletion, cropping or split changes. A whole-frame or padded chimp crop might expose source text depending on later preprocessing; actual loader exposure was not inspected.

| video | split | frame_index | observation | image |
|---|---|---|---|---|
| PS15iS5Qt8 | train | 319 | Chimp-only video: white Bushnell text bottom-left and displayed 2014-07-12 11:30:24 bottom-right. | sampled_frames/PS15iS5Qt8__f000319.png |
| YXflpGCuxe | validation | 159 | Chimp-only video: white Bushnell text and displayed 2013-01-20 15:34:42 along the bottom edge. | sampled_frames/YXflpGCuxe__f000159.png |
| U1mji7aAOu | test | 199 | Chimp-only video: white Bushnell text bottom-left and displayed 2013-03-17 16:28:50 bottom-right. | sampled_frames/U1mji7aAOu__f000199.png |
| ulvCGuZerd | train | 0 | Gorilla-only source video (excluded from chimp derivative): prominent central red 60S and 10-03-2012 10:16 text. Included here only as original-source evidence, not a chimp-subset claim. | sampled_frames/ulvCGuZerd__f000000.png |

| pair_id | observation |
|---|---|
| PAIR028 | Chimp-only PS15iS5Qt8 (train frame index 0) versus wHoVAwnlbt (test index 359): near-identical scene/subject placement, both displayed clocks 2014-07-12 11:30:11; pHash distance 2, exact RGB false. Strong content-overlap candidate, not confirmed full-video equality. |
| PAIR032 | Chimp-only eq6EfKJejN (validation index 279) versus FcgS9JRzOl (train index 119): matching forest layout, displayed clocks 2013-02-07 09:11:37 versus 09:11:00, a 37-second difference; pHash distance 2, exact RGB false. These frame clocks are not verified clip-start/capture timestamps or camera IDs. |

Contact sheets are stratified within splits for distinct videos, observed action sets, species composition and resolution where available. Camera/site stratification is impossible without IDs. Train/validation/test each select up to 24 distinct source videos. `visual_contact_sample_index.csv` makes the selection reproducible; corners contain TL/TR/BL/BR patches from 8 videos per split. Contact sheets are resized/lossy views; individual source/pair PNGs remain lossless. AUDIT text and margins are presentation, not source cues.

`group_action_distribution.csv` and `class_distribution_by_group.csv` use only verified **source-video IDs**. A label share >=90% with >=100 chimp-instance annotations is flagged as descriptive **GROUP_LABEL_CORRELATION at video level**. This is not a discovered camera/site correlation, and temporal label runs can explain it. Whole-frame 64x64 grayscale sampled-pixel stability (median absolute deviation <=5 intensity units) is only a static-image proxy, without foreground masking; static apes, illumination and camera movement can affect it. It is not a verified background/camera identity estimator. Potential BACKGROUND_SHORTCUT_RISK is not a causal model claim; no model was run.

## 9. Metadata / Technical Bias

`technical_properties_by_split.csv` reports both all-source and chimp-only properties, so source species differences are not silently transferred to the project subset. Joint resolution, codec, audio and encoder category differences use total variation; numeric bitrate/duration/frame-count/FPS mean shifts use difference divided by sqrt(mean within-split population variance). Descriptive thresholds: numeric >=0.5 moderate, >=0.8 strong; categorical >=0.25 moderate, >=0.5 strong. These are transparent heuristics, not hypothesis tests or proof of leakage. Strong candidate rows:

| scope | split_a | split_b | property | measure | effect | interpretation |
|---|---|---|---|---|---|---|


All measured rows, including zero/weak differences, are in `technical_split_bias.csv`. Audio presence: **{'yes': 453, 'no': 47}**. Accessible container keys: **['moov/udta/meta/ilst/©too', 'movie_creation_time']**. `container_metadata.csv` records brands/encoder/movie time/custom accessible tags. ffprobe was not installed; a limited native ISO-BMFF reader skipped media payload and read known atom/tag structures. Camera/GPS/private-tag absence is not certified. Zero movie creation values are unspecified, not dates. Encoder software tags and repository timestamps are not animal identity or capture time.

**Stored metadata is not automatically model input.** No downstream training loader was inspected in this dataset-only audit. If a later loader decodes RGB only, container tags/audio/filenames are not direct inputs; digital text visible in pixels can be. If audio/metadata are later used, audit their exposure separately. Observed technical differences are domain shift/technical split bias candidates, not automatically direct label leakage.

## 10. Class Distribution

| native_action | chimp_instances | supporting_videos | supporting_cameras_sites | largest_video | largest_video_share | training_positives | validation_positives | test_positives | rare_flag |
|---|---|---|---|---|---|---|---|---|---|
| camera_interaction | 878 | 5 |  | qizqy9ct0h | 0.4157175398633257 | 680 | 150 | 48 | LIMITED_VIDEO_SUPPORT |
| climbing_down | 1324 | 20 |  | 3O7eNQKWZC | 0.14350453172205438 | 1097 | 82 | 145 | BROADER_VIDEO_SUPPORT |
| climbing_up | 3805 | 49 |  | ICIHqd95OX | 0.08409986859395532 | 3398 | 103 | 304 | BROADER_VIDEO_SUPPORT |
| hanging | 8546 | 41 |  | S1912Zcbeo | 0.05546454481628832 | 7034 | 470 | 1042 | BROADER_VIDEO_SUPPORT |
| running | 1778 | 19 |  | 9uIpm1xLeI | 0.2829021372328459 | 1444 | 34 | 300 | LIMITED_VIDEO_SUPPORT |
| sitting | 49780 | 132 |  | fTsHMGBZk4 | 0.028786661309762956 | 39430 | 6072 | 4278 | BROADER_VIDEO_SUPPORT |
| sitting_on_back | 2048 | 18 |  | aC3JvZbYFO | 0.17431640625 | 1729 | 319 | 0 | LIMITED_VIDEO_SUPPORT |
| standing | 27249 | 152 |  | D6LRSIcPNI | 0.03879041432713127 | 21179 | 2530 | 3540 | BROADER_VIDEO_SUPPORT |
| walking | 45221 | 226 |  | V6AED4afRp | 0.04986621260034055 | 36113 | 4984 | 4124 | BROADER_VIDEO_SUPPORT |

Missing chimp classes by split: **{'train': [], 'validation': [], 'test': ['sitting_on_back']}**. Camera/site support and largest camera share are **unavailable**, not zero. Verified video-group count/share equals source-video count/share here and is labelled accordingly. Support flags are descriptive: <5 videos VERY_LIMITED, <20 LIMITED, otherwise BROADER_VIDEO_SUPPORT; no universal statistical-power claim. These are per-frame chimp-instance positives, not unique animals, clips or independent events. No rare native label was dropped or mapped to another action.

## 11. Temporal Dependence

**179957 annotated frame records**, **31886 with empty detection lists**, **37306 containing multiple apes**, maximum **8 apes/frame. Empty detections are not a labelled resting action. `temporal_annotation_summary.csv` checks annotation cadence against actual FPS and counts frame/track support; `track_action_runs.csv` contains **1679** consecutive same-track/same-action runs across all species, **1207** for chimps. Gaps or action/species changes break a run. These are descriptive contiguous annotation spans, not independently verified behavioural events.

Therefore **140,629 annotated chimp instances do not imply 140,629 independent behavioural events**. Neighbouring frames can repeat the same ape/action/background. No effective sample-size estimate was invented. Cross-video camera/day/event adjacency and biological-identity recurrence cannot be assessed comprehensively from available machine-readable provenance. The two readable-clock scene candidates in Section 5 are partial visual evidence requiring confirmation, not a complete event grouping.

## 12. Cleanlab Readiness

Not run. Native schema is **single-label per chimp instance**. A later per-chimp action pipeline needs stable derivative sample IDs, reviewed species-filter lineage, fixed explicit nine-class order (raw data have no numeric IDs), and an N x 9 aligned probability matrix from genuinely out-of-sample predictions. If the later target is a different sample unit, e.g. track windows, its aggregation/label policy must be specified first rather than treating all frame instances as independent. Multi-instance frame action sets do not silently turn an individual target into multi-label classification.

Prefer camera/site/event-aware OOF once that provenance is obtained. Video-grouped OOF is a weaker available baseline, not proof of unseen-camera testing. Never fill OOF gaps with predictions on training examples. Feature/preprocessing fitting and model selection must stay in training groups. Later Cleanlab can help flag suspicious labels, hard/outlier instances and possible missing/spurious labels; embedding-assisted duplicate-like review is deferred. It does not solve camera/site grouping, species contamination, bbox geometry, exact video duplication or watermark absence. No corrections or inference were executed.

## 13. Prioritised Recommendations

1. **HIGH:** Obtain verified camera/site/deployment/event/capture-time provenance before asserting leakage-resistant location/event generalisation. Keep group fields missing rather than inventing them from opaque filenames or pHash.
2. **HIGH:** Review PAIR028 (train/test) and PAIR032 (validation/train) first, then the remaining curated pairs. Confirm displayed-clock/content relationships against full clips and original recording provenance. Quantify burned-in text exposure and propose any later derivative masking/ablation separately; no automatic deletion, source edits or split redesign.
3. **HIGH:** Report chimp-only per-class video support, absent validation/test classes and frame correlation alongside any future aggregate metric. Do not drop rare native behaviours.
4. **MEDIUM:** Review raw OOB magnitudes and later propose derivative crop handling, never change source annotations automatically. All chimp lineage checks passed; preserve that traceability.
5. Keep native splits and species sources immutable. The supplied chimp-only derivative is consistent with raw records in these checks; no regeneration is required by a detected lineage mismatch. Any future training/Cleanlab phase requires separate approval and truly OOS probabilities.

### Reproducibility and preservation

Code `scripts/audit_panaf500_individual.py`; tests `tests/test_audit_panaf500_individual.py`. Phases: snapshot -> lineage critical gate -> media -> analysis -> finalize. Output writers reject raw/derivative paths. Snapshot/media refuse silent overwrite of existing stages. Source preservation status **PASS**, changed files recorded in `SOURCE_INTEGRITY.json`; comparison includes SHA-256, size, mtime and file membership for all 1370 native/derivative/canonical files. Every existing video, species/action field, box, split, manifest and canonical row remains unchanged. Other dataset roots/audits/code were not used. No cleaning, harmonisation, inference, model/embedding execution or Cleanlab.

Regression results: **{'tests': 58, 'failures': 0, 'errors': 0, 'skipped': 0}**. Runtime/package versions and SHA-256 of this new audit script and its tests are recorded in `audit_runtime.json`; full test evidence is `test_results.xml`. Lossless RGB sample verification count: **5000**; source pixels in every curated pair panel were compared against the sampled PNGs. Human decision fields remain blank in both review CSVs. Visual findings are sample-limited, not an exhaustive source-pixel text/clock census.

The default `--phase all` intentionally stops after generating analysis artifacts for visual review; record real observations in `visual_inspection.json`, then run `--phase finalize`. Do not rerun snapshot over existing output. Existing completed analysis can be inspected without redecoding videos. This run used only local dependencies and did not download tools or models.
