# PanAf500 targeted post-audit report

Generated 2026-10-23T11:59:10.465009+00:00. PanAf500 only. Uses existing immutable `data_audit/panaf500_individual/` results; **full audit NOT rerun**. No other dataset was inspected or used. No native source, derivative, split, annotation or prior-audit file was changed. Preservation status: **PASS**.

## 1. Executive Summary

| finding | severity | status | evidence |
|---|---|---|---|
| Chimp derivative lineage | INFORMATIONAL | CONFIRMED | First audit PASS reused; current sources match its final integrity snapshot; no re-filtering |
| PAIR028 | HIGH | CANDIDATE | CANDIDATE adjacency / possible sub-second boundary overlap, not full-clip duplication |
| PAIR032 | HIGH | CANDIDATE | CANDIDATE nearby recordings in a matching scene; temporal overlap not supported by displayed ranges |
| Burned-in overlays | MEDIUM | CONFIRMED | 359 videos screened; Bushnell visible 138; date/time 134; 67 with some type uncertainty |
| Crop exposure | MEDIUM | CANDIDATE | Conservative estimated-band intersections rise with context; no model reliance tested |
| OOB geometry | MEDIUM | CONFIRMED | 226 reused rows, 225 chimp; buckets {'MILD': 117, 'MODERATE': 65, 'SEVERE': 44}; no fully outside cases |
| Clip only derivative crops | LOW | PROPOSAL ONLY | Explicit boundary handling proposed; no source annotations/crops changed |
| sitting_on_back test support | HIGH | CONFIRMED | Zero chimp test positives; positive-class test metric unsupported |
| Camera/site/event independence | HIGH | UNASSESSABLE | Verified provenance unavailable; no synthetic grouping/split created |

## 2. Full-Video Recording-Pair Review

### PAIR028: train PS15iS5Qt8 versus test wHoVAwnlbt

wHoVAwnlbt (test) displays 11:29:56 to 11:30:11; PS15iS5Qt8 (train) displays 11:30:11 to 11:30:26 on the same displayed date. Strongest tested pixel-descriptor match is train first frame versus test last frame, not a long matching interior sequence. These integer-second display ranges touch at one shown second. This supports adjacent segments or possible short boundary overlap of a source recording; it does not establish a positive-duration overlap, common verified camera ID or identical complete videos.

### PAIR032: validation eq6EfKJejN versus train FcgS9JRzOl

FcgS9JRzOl (train) displays 09:10:55 to 09:11:10; eq6EfKJejN (validation) displays 09:11:25 to 09:11:40 on the same displayed date. The nearest displayed endpoints differ by 15 seconds, unlike the original 37-second difference between two interior sampled frames. The raw displayed intervals do not overlap. Matching scenery plus nearby displayed clocks supports nearby-recording/session context as a candidate, not verified camera/session/event identity. No exact RGB frame pairs or sustained near-identical tested sequence were found.

Each of the four clips decoded to 360 frames at 24 FPS, 15.0 seconds, 720x404. Every frame was hashed; **zero exact RGB cross-video frame matches in either pair**. Coarse stride-4 pHash voting followed by selected offset refinement checks sequence consistency without unrestricted full-resolution all-pairs pixels. Source clocks were manually transcribed at five full-clip positions per video, plus the original reviewed interior frames where applicable, not read by new OCR. These are displayed pixel strings, not verified capture metadata. Short boundary matches, matched static scenery and synchronized-looking clocks do not establish verified camera/session/event identities. Both pair reports retain strongest descriptor matches, offset counts, errors, operational thresholds, and limitations. Untranscribed clock fields stay blank; no clocks are fabricated or promoted to grouping truth. See `PAIR028_FULL_VIDEO_ANALYSIS.md`, `PAIR032_FULL_VIDEO_ANALYSIS.md` and lossless `full_video_pair_review/` PNGs.

## 3. Burned-In Overlay Exposure

**359 chimp-containing videos / 1,795 previously saved lossless source samples**. Deterministic selection takes indices [0,2,5,7,9] from each video's original ten uniform samples (approximately beginning, 22%, 56%, 78%, end). The exact frame/local-time references are in `overlay_sample_heuristics.csv`. No full-set video decode or frame-hash audit was repeated. Existing canonical rows provide only native species, bbox, action and sample provenance for geometry.

Fifteen contact sheets show two source bottom-strip views per video: middle selected sample and the strongest brand-heuristic sample (or first if identical). **All 359 videos' displayed strip views were visually screened**, exceeding a representative-only check; the remaining three samples per video were measured heuristically, not claimed as individually read. No OCR executable/package was available and no OCR dependency/model was installed. A Bushnell high-pass template and regular bright small-component date heuristic are recorded for reproducibility, but final counts use visual judgements: `overlay_heuristic_agreement.csv` exposes false positives/negatives. These diagnostic agreements are not independent detector validation. Unknown/washed-out regions are not turned into confident negatives.

| split | chimp_videos | Bushnell | date_time | no_obvious | uncertain_any_type | uncertain_no_identified_type |
|---|---|---|---|---|---|---|
| train | 301 | 116 (38.5%) | 111 (36.9%) | 140 | 52 | 43 |
| validation | 25 | 10 (40.0%) | 10 (40.0%) | 10 | 5 | 5 |
| test | 33 | 12 (36.4%) | 13 (39.4%) | 11 | 10 | 9 |
| ALL | 359 | 138 (38.4%) | 134 (37.3%) | 161 | 67 | 57 |

At least one identified type occurs in **141 reviewed videos**. Counts for logo/date and uncertainty overlap: **10 positive videos have uncertainty about the other type**. The disjoint video-level categories are identified type=141, no obvious sampled bottom overlay=161, and uncertain with neither type identified=57. These are sample-limited findings, not an exhaustive prevalence census of every frame or every digital-overlay location. No obvious OTHER_DIGITAL_OVERLAY was identified in the reviewed bottom strips; central/top overlays were not exhaustively screened. Bushnell branding is not a unique camera identifier. A false negative remains possible among no-obvious samples or unsampled times.

| measure | largest_split_rate_difference_percentage_points | descriptive_flag | limitation |
|---|---|---|---|
| bushnell_videos_fraction | 3.636 | no >=20-percentage-point difference among observed rates | 20pp is a descriptive screening threshold, not a significance/independence test; sample-limited labels and uncertainty differ |
| date_time_videos_fraction | 3.123 | no >=20-percentage-point difference among observed rates | 20pp is a descriptive screening threshold, not a significance/independence test; sample-limited labels and uncertainty differ |
| uncertain_status_videos_fraction | 13.027 | no >=20-percentage-point difference among observed rates | 20pp is a descriptive screening threshold, not a significance/independence test; sample-limited labels and uncertainty differ |

Confirmed presence rates are similar across split roles under this descriptive comparison; uncertainty and no-obvious rates differ. This does **not** prove no split association or no leakage: visible style/layout/background or rare classes can still correlate. Identified logo/date layouts use bottom-left/bottom-right regions across the reviewed positive cases; exact per-frame glyph coordinates were not measured. No camera IDs were inferred.

### Does a chimp crop include the overlay region?

Screened **all 140,629 canonical chimp instances**. Of these, **62,288 are in videos with at least one identified overlay region**; other cases retain no-obvious or uncertain labels, not proved absence. Each applicable annotation is evaluated with exact raw bbox, +10% and +25% context. Padding adds the stated fraction of the **raw width/height on each side**, making total width/height 1.20x or 1.50x before clipping. Hypothetical visible crops are clipped in memory to source dimensions; no source annotation or training crop was altered.

The estimated bands are Bushnell [0,0.88H,0.20W,H] and date/time [0.40W,0.88H,W,H]. These intentionally broad, disjoint bands include real pixels around glyphs; exposure is a geometric **scenario**, not a precise text segmentation. Identified sampled layouts are projected across annotated frames as a temporal-persistence assumption. Unknown types, transient occlusion, different layouts and unsampled text can be missed; broad bands can overestimate glyph contact. Thus overall percentages are neither guaranteed dataset-wide upper nor lower bounds. A positive intersection need not contain legible text.

| policy | instances | with_identified_regions | intersecting_instances | fraction_all_screened | fraction_conditional_identified |
|---|---|---|---|---|---|
| context_10pct_each_side | 140629 | 62288 | 18681 | 13.28% | 29.99% |
| context_25pct_each_side | 140629 | 62288 | 23193 | 16.49% | 37.24% |
| exact_bbox | 140629 | 62288 | 15588 | 11.08% | 25.03% |

`overlay_crop_intersection.csv`: one row per chimp-instance/policy/identified overlay type, with stable sample ID, original box, action, intersection area (pixels²) and crop fraction. Cases lacking an identified region do not get invented zero-area text masks. `overlay_crop_exposure_summary.csv` includes all-screened and conditional denominators, per split/action/policy, and counts of uncertain/no-obvious video membership. It counts each instance once for either band, avoiding double-counting logo+date. No PanAf500 model-facing crop policy has been validated in this dataset-only follow-up; these three policies are simulations, not a claim about an unrelated legacy loader. Resizing, centre cropping, random crops, legibility and actual model attention were not simulated.

## 4. Overlay Policy Options

`OVERLAY_POLICY_OPTIONS.md` compares original pixels, fixed-region masking in separately generated inputs, chimp-only crops, and matched original-versus-masked ablation. **A later approved ablation is the preferred way to test whether the cue matters.** Fixed masks need reviewed layout and occlusion handling and can remove chimp pixels or create artificial edges. Crops reduce but do not guarantee zero exposure. No masking, training or inference was performed.

## 5. Bounding-Box Review

Existing OOB records reused: **226 total / 225 chimp / 1 gorilla**. Buckets **{'MILD': 117, 'MODERATE': 65, 'SEVERE': 44}**; chimp buckets **{'MILD': 116, 'MODERATE': 65, 'SEVERE': 44}**. Fully outside **0**. Maximum overshoot **10.0px**; maximum outside fraction **7.76%**. Splits **{'train': 159, 'validation': 67}**; no test OOB case was present to sample. Native actions **{'sitting': 191, 'running': 1, 'standing': 31, 'walking': 3}**. No all-annotation integrity scan was rerun.

Transparent precedence: outside area >=5% -> SEVERE; otherwise maximum overshoot <=2px -> MILD; otherwise MODERATE. These dataset-specific descriptive labels are not automatic removal decisions. Twenty-five lossless visuals cover maximum overshoot, maximum outside fraction, every represented split/species/action/severity and distinct video cases where available. Red denotes the **unclipped raw box**; cyan denotes the image boundary, with grey added margin. `BBOX_OOB_REVIEW.csv` keeps reviewer_decision/reviewer_notes blank. **Future crop-time clipping while preserving raw coordinates (Option B) is the preferred proposal**, not an implemented cleaning step. No corrected box was saved. See `BBOX_POLICY_OPTIONS.md` for rounding/invalid-box/context requirements.

## 6. Class Feasibility

| native_action | chimp_instances | supporting_videos | training_positives | validation_positives | test_positives | largest_video_share | consecutive_action_runs | evaluation_feasibility |
|---|---|---|---|---|---|---|---|---|
| camera_interaction | 878 | 5 | 680 | 150 | 48 | 0.4157175398633257 | 18 | VERY_LIMITED |
| climbing_down | 1324 | 20 | 1097 | 82 | 145 | 0.14350453172205438 | 33 | VERY_LIMITED |
| climbing_up | 3805 | 49 | 3398 | 103 | 304 | 0.08409986859395532 | 76 | LIMITED |
| hanging | 8546 | 41 | 7034 | 470 | 1042 | 0.05546454481628832 | 48 | LIMITED |
| running | 1778 | 19 | 1444 | 34 | 300 | 0.2829021372328459 | 28 | VERY_LIMITED |
| sitting | 49780 | 132 | 39430 | 6072 | 4278 | 0.028786661309762956 | 194 | ADEQUATE |
| sitting_on_back | 2048 | 18 | 1729 | 319 | 0 | 0.17431640625 | 22 | NO_POSITIVE_TEST_SUPPORT |
| standing | 27249 | 152 | 21179 | 2530 | 3540 | 0.03879041432713127 | 243 | ADEQUATE |
| walking | 45221 | 226 | 36113 | 4984 | 4124 | 0.04986621260034055 | 545 | ADEQUATE |

`CLASS_FEASIBILITY_REPORT.md` documents descriptive category boundaries and split-level video/run support. Zero validation/test positives override numerical support categories. **sitting_on_back has zero chimp test positives**; it may be learned from training data, but positive-class test metrics cannot be meaningfully estimated. Do not drop or remap it, invent positives or silently present a fully supported nine-class macro metric. camera_interaction, climbing_down and running have only one validation video each; climbing_up/hanging only two. Even ADEQUATE is not proof of camera independence or statistical power.

**Annotated-instance count != independent behavioural-event count.** The first audit's consecutive same-track/action runs are reused, not relabelled as independent events; no effective sample size was invented.

## 7. Missing Provenance

**HIGH / UNASSESSABLE.** Camera, site/location, deployment, event/parent-recording, capture-time calibration and sequence/segment relations remain unavailable. `MISSING_PROVENANCE_REQUIREMENTS.md` explains the questions each field would resolve. Opaque video stems, displayed clocks, matching scenery and pHash do not suffice for a defensible grouped protocol. **Only native train/validation/test roles remain in use**, with unknown camera/site/event independence. No group IDs or grouped split were created. Local seconds, displayed source clocks and verified capture time remain separate.

## 8. Recommendations Before Training

1. Request original recording/segment and camera/deployment/event provenance. Inspect complete PAIR028/032 playback alongside the documented boundary/range evidence before declaring overlap or adjacency confirmed. Keep native split roles unchanged pending a separately authorised protocol decision.
2. Review uncertain overlay cases and approve a versioned model-facing crop/overlay policy. Treat broad-band intersection percentages as screening estimates. Plan an original-vs-masked ablation later, with no test-driven policy tuning.
3. Approve explicit derivative-only bbox expansion/clipping/rounding/invalid-box handling, preserving raw coordinates and stable lineage. Do not drop severe cases automatically.
4. Report native per-class support and temporal dependence; disclose unsupported sitting_on_back positive-class test metrics and limited single-video validation support.
5. Only after separate approval consider single-label modelling and genuinely OOS N x 9 probabilities. `NEXT_STEP_CLEANLAB.md` preserves this prerequisite, fixed class order and weaker video-grouped OOF caveat. Cleanlab remains deferred.

### Reproducibility and preservation

New standalone code `scripts/post_audit_panaf500.py` and targeted tests `tests/test_post_audit_panaf500.py`. Seed 42; no heavyweight dependency/model download. New scientific CSVs keep raw units, identifiers, missing/uncertain values and source references explicit. The first audit and all source/derivative/canonical files were snapshotted before work and compared at completion using SHA-256, size, mtime and membership. **Integrity: PASS**, details `SOURCE_INTEGRITY.json`. This checks preservation, not a rerun of filtering or the full audit. Original and first-audit files remain unchanged; new visuals/tables/reports are only in this new post-audit directory. No training data cleaning, grouped split, model training/inference, Cleanlab or other dataset was used.

Targeted regression results: **{'tests': 49, 'errors': 0, 'failures': 0, 'skipped': 0}**. `test_results.xml` contains the detailed run; `post_audit_runtime.json` records dependency versions and SHA-256 of the new script/tests. Comparison source panels were checked against the original full-decode frame RGB hashes: **24 panels**. All OOB and pair human decision fields remain blank. `visual_qa.json` records the actual visual checks; contact/overview sheets are resized presentation aids, while the individual pair PNG source panels are unscaled/lossless. No large videos were copied into the new folder.
