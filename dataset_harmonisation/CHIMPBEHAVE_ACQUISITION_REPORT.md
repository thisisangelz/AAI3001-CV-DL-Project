# ChimpBehave acquisition and schema report

Created: 2026-10-22T12:09:31.133919+00:00

## Sources and preservation

Official repository: https://github.com/MitchFuchs/ChimpBehave. Pinned commit: `911d0ea38b74be2365aa8661329df69d650763d3`. README, LICENSE, official extraction tool, and all cross-validation metadata were copied byte-for-byte and verified against Git blob hashes. The tool was inspected, never executed. No dependency was installed; requests handles the Drive confirmation form, streamed transfer, HTTP byte-range resume, retries and exponential backoff.

Citation supplied by README: Fuchs, M., Genty, E., Bangerter, A., Zuberbuehler, K., and Cotofrei, P. (2024). From Forest to Zoo: Great Ape Behavior Recognition with ChimpBehave. arXiv:2405.20025. Exact citation/BibTeX is preserved in official_metadata/README.md.

The repository has an MIT software licence. The README does not explicitly assign a licence to the separately hosted videos/annotations. Dataset redistribution permission remains unverified; do not treat the code licence as a dataset licence.

All 7,806 pre-existing files under ChimpACT, PanAf500, its chimp derivative, data_audit, and existing dataset_harmonisation outputs have unchanged hashes, sizes, and modification times. No two-dataset report was overwritten. No labels harmonised, folds changed, sources cleaned, classes renamed, clips generated, or models trained.

## Archive provenance

| Archive | Drive source | Bytes | SHA256 | Extracted files |
|---|---|---:|---|---:|
| chimpbehave.tar | [official download](https://drive.google.com/file/d/1KwdALFX7lRnFD8nQq_qIIzIWAK0sO4Jw/view) | 9,598,289,920 | `e37606920eb1191454429e1951c384f88100f29a3f39bb8d8dc3e5ac778e2c20` | 10,209 |
| bboxes.tar.xz | [official download](https://drive.google.com/file/d/1RYp11Gj1jdU9KssIqqT8GBzX9lrCITuT/view) | 5,873,712 | `9c3767bcbf1b465342ebd76ebcd50991644553014f8b624193963f169124a6f1` | 1,022 |

Archives remain in data/chimpbehave/downloads for provenance/resuming; they have not been deleted. download_manifest.csv records transfers/extraction. Archive-member manifests and source_file_fingerprints.csv record extracted byte hashes. chimpbehave.tar.unmaterialized_links.csv records external Linux bbox links; only the separate official bbox archive provides local bbox bytes. Integrity is local and against HTTP sizes/Git blobs, not an unpublished publisher checksum.

## Packaging discrepancies

- Main archive supplies miniclips already; README says they will be generated later. None generated in this task.
- Main archive contains 1,021 absolute Linux bbox symlinks to the author's machine. These were never followed or created. Real matching JSON bytes come exclusively from the official separate bbox archive; original link targets are recorded separately and remain in the retained tar.
- labels.csv uses climbing_up/climbing_down, whereas README example headings use spaces.
- labels.csv contains two duplicate sequence rows; preserved unchanged.
- BBox archive includes one notebook-checkpoint JSON, preserved as ancillary source, not a separate sequence.
- Official OOD text files use ../cropped_chimpBehave/ path prefixes. Those paths are preserved unchanged; existence and parent-sequence joins use the exact basename against the supplied local miniclips directory.

## Inventory

- Original sequence MP4s: 1,021.
- Supplied miniclips: 9,187; generated here: 0.
- Original duration: 7,734.880 seconds (2.1486 hours). Miniclip duration is not added, since these reuse sequence content.
- Original frames: 193,372; fully sequentially decoded: 193,372.
- Active sequence bbox JSONs: 1,021; all JSONs including checkpoint: 1,022.
- labels.csv: 1,023 rows, 1,021 unique sequence filenames.
- Extracted/official source size: 9,665,383,145 bytes; retained archive size: 9,604,163,632 bytes. Sum: 19,269,546,777 bytes. Generated audit records are additional small overhead.
- FPS distribution (sequence counts): `{"25.0": 1021}`.
- Resolutions (sequence counts): `{"1920x1080": 1021}`.

## Exact native taxonomy

| Original class_id | Exact labels.csv class | Unique original sequences | Raw CSV rows |
|---:|---|---:|---:|
| 0 | sitting | 455 | 456 |
| 1 | standing | 154 | 154 |
| 2 | walking | 326 | 327 |
| 3 | hanging | 24 | 24 |
| 4 | climbing_up | 27 | 27 |
| 5 | climbing_down | 21 | 21 |
| 6 | running | 14 | 14 |

Counts are sequence counts, not frame/instance counts. The inventory has one row per original sequence; identical duplicate CSV rows are flagged without altering the original CSV or choosing between conflicting actions. No harmonised class column exists.

ChimpBehave appears to use the same seven locomotion/posture label names as seven PanAf500 labels: sitting, standing, walking, hanging, climbing_up, climbing_down, running. This is a lexical observation only, not verified operational equivalence. PanAf500 additionally has sitting_on_back and camera_interaction. No cross-dataset mapping was applied.

## Native annotation schema

labels.csv is comma-separated UTF-8 with header `new_filename_with_ext,class,class_id`. The filename including .mp4 is the exact original-sequence join key. There is one categorical action and explicit numeric class ID per source row, assigned to the entire sequence. It is not per-frame or per-individual behaviour annotation. The two repeated rows have identical labels, not simultaneous actions.

Each primary JSON is named `<original video stem>_bboxes.json`. Root is a list of frame records, each with `frame_id` and `track_bboxes`. Local frame IDs are contiguous zero-based `0..N-1`. `track_bboxes` has one outer group; each track row has six numeric values: `[track_id, x1, y1, x2, y2, extra_value]`. The official extraction tool uses columns 1..4 as pixel XYXY corners and column 0 as local individual/track ID. Coordinates are floating-point pixel coordinates, not XYWH or normalised fractions. The sixth value looks score-like but its semantics are not documented in the reviewed source; it is not a behaviour ID.

Observed 193,372 primary JSON frames and 193,372 box rows. Maximum annotated boxes per frame: 1; observed track IDs: [0.0]. Thus annotations describe one focal track, not exhaustive multi-chimp instance labelling. Other chimps may be visible but cannot be inferred from these labels. No global biological identity field is supplied. Filename name/session prefixes must not be promoted to verified cross-video identities.

The official tool selects track ID 0 and attaches the sequence action when making 20-frame cropped miniclips. Behaviour-to-bbox linkage is therefore sequence-level action plus local focal-track boxes, not an independently labelled action for every visible chimp. There is no species column, no per-instance action list, and no multi-label representation in the inspected native files. Original source-recording frame ranges suggested by names are not substituted for local video-frame indices.

Boxes outside original video bounds: 1693. They are flagged only, never clipped or edited.

## Official cross-validation metadata

Preserved 47 official repository files, including 22 ChimpBehave annotation text files. There are CB_train_cv1..5 and CB_test_cv1..5 files, matching head_cls_balanced variants, and CB_OOD_all_cls / CB_OOD_head_cls. The neighbouring panaf directory is official comparison metadata only; it was not applied to this project's PanAf dataset.

Each nonblank text line contains a supplied miniclip path/filename and integer class ID. OOD files use the author's ../cropped_chimpBehave/ prefix; those literal directories are not recreated. All source text is unchanged. Local existence checks resolve the exact preserved basename under miniclips/ and record original prefix counts in official_fold_validation.json. These are miniclip-level memberships, not one permanent train/validation/test designation for an original sequence. The inventory's JSON list preserves all official file memberships per parent sequence. No new fold was inferred or generated. There is no separately named validation partition in these files. Balanced/OOD alternatives are preserved but not activated.

| ChimpBehave annotation file | Rows | Unique parent sequences | Missing supplied clips | Label disagreements |
|---|---:|---:|---:|---:|
| CB_OOD_all_cls.txt | 9187 | 895 | 0 | 0 |
| CB_OOD_head_cls.txt | 8990 | 830 | 0 | 0 |
| CB_test_cv1.txt | 1835 | 211 | 0 | 0 |
| CB_test_cv1_head_cls_balanced.txt | 543 | 147 | 0 | 0 |
| CB_test_cv2.txt | 1835 | 215 | 0 | 0 |
| CB_test_cv2_head_cls_balanced.txt | 543 | 146 | 0 | 0 |
| CB_test_cv3.txt | 1835 | 174 | 0 | 0 |
| CB_test_cv3_head_cls_balanced.txt | 543 | 133 | 0 | 0 |
| CB_test_cv4.txt | 1835 | 123 | 0 | 0 |
| CB_test_cv4_head_cls_balanced.txt | 543 | 91 | 0 | 0 |
| CB_test_cv5.txt | 1835 | 189 | 0 | 0 |
| CB_test_cv5_head_cls_balanced.txt | 543 | 134 | 0 | 0 |
| CB_train_cv1.txt | 7352 | 688 | 0 | 0 |
| CB_train_cv1_head_cls_balanced.txt | 2178 | 507 | 0 | 0 |
| CB_train_cv2.txt | 7352 | 690 | 0 | 0 |
| CB_train_cv2_head_cls_balanced.txt | 2178 | 494 | 0 | 0 |
| CB_train_cv3.txt | 7352 | 731 | 0 | 0 |
| CB_train_cv3_head_cls_balanced.txt | 2178 | 523 | 0 | 0 |
| CB_train_cv4.txt | 7352 | 783 | 0 | 0 |
| CB_train_cv4_head_cls_balanced.txt | 2178 | 558 | 0 | 0 |
| CB_train_cv5.txt | 7352 | 715 | 0 | 0 |
| CB_train_cv5_head_cls_balanced.txt | 2178 | 516 | 0 | 0 |

## Missing, duplicate, malformed and ambiguous source records

- Videos without bbox: `[]`.
- Primary bbox files without video: `[]`.
- Labels without video: `[]`.
- Videos without label: `[]`.
- Duplicate raw label keys: `{"Kume5_428_628.mp4": 2, "Kume5_75_91.mp4": 2}`.
- Duplicate original video filenames: `{}`.
- Duplicate supplied miniclip filenames: `{}`.
- Malformed/empty bbox JSONs: `[]`.
- Corrupt/empty or decode-failed originals: `[]`.
- Sample-decode-failed supplied miniclips: `[]`.
- Fold parsing errors: `[]`.
- Bbox structural/frame-count issue records: 0; details in bbox_schema_validation.json.
- Missing supplied-miniclip references across official ChimpBehave lists: 0 (references, not unique clips).
- Official fold/native-label disagreements: 0. Details in official_fold_validation.json.

Originals were fully decoded sequentially with OpenCV, comparing decoded count with container metadata. This detects unreadable/truncated streams but is not a semantic assessment of every frame or a publisher checksum. Supplied miniclips were checked only at first/middle/last frames; unobserved corruption remains possible. Native sources, including ancillary notebook checkpoints and duplicate CSV rows, were preserved without cleaning.

## Readiness and next boundary

Acquisition and schema evidence is available for later harmonisation, subject to review of reported source anomalies, dataset usage rights, focal-track limitations, official fold-reference coverage, and label-definition equivalence. Machine-readable checks are in acquisition_validation.json. Do not treat this as approval to harmonise, rebalance, change splits, or train. No full multi-dataset audit was run.
