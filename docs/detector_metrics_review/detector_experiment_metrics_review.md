# Detector experiment metrics review for README planning

Reviewed 28 November 2026. Scope: the first supervised detector baseline, **E04**, through the final augmentation analysis, **E25**. Grounding DINO and earlier classifier explorations sit outside this detector-training baseline.

The detector work established useful accuracy, association, efficiency and failure-analysis results. It did **not** establish that every successive experiment improved the model. A README should explain the question each experiment answered, the appropriate metrics, the trade-offs, and the resulting decision.

The professor's feedback changes the emphasis: **a better AP score alone does not establish a better operating detector**. Soft-NMS is the clearest example. It improved equal-source AP50:95 by 0.97 points, but at confidence 0.05 ChimpACT recall rose by 2.90 points while false positives per frame more than doubled. At confidence 0.50, the saved TP/FP/FN counts were unchanged. Both findings belong beside the AP result.

This review uses saved notebook outputs and report files. No model was retrained and no new detector predictions were generated. The metric checklist below is a retrospective assessment; it should not be presented as though every criterion was specified before the experiments. The budget experiment's ChimpACT safeguard was specified in its protocol.

## How to read the numbers

- **AP50:95** is the current main detection metric: average precision across IoU thresholds 0.50 to 0.95. It tests confidence ranking and localization together. **AP50**, **AP75**, and the historically reported **AP50:75** answer different questions and are not interchangeable.
- **Recall50 at confidence 0.50** counts ground-truth animals recovered under a fixed operating cutoff and one-to-one matching at IoU 0.50. It is not AR100. **AR100** averages recall across IoU thresholds with a per-image detection limit, under the evaluator's candidate policy.
- **Precision = TP / (TP + FP)**; **recall = TP / (TP + FN)**; **FP/frame = FP / evaluated frames**. Here FP means unmatched under that report's ground truth and matching rules. If annotations are incomplete, unmatched predictions are not automatically verified real-world false alarms. Background, duplicate-animal and poorly localized detections can all contribute.
- A **geometric opportunity** asks whether candidates can be matched to ground truth without applying the normal score decision. It is a mechanism diagnostic, not AP, normal detector recall, or a deployable oracle.
- All AP, precision, recall, AR and tracking quality scores below use a **0–100 scale**, unless stated otherwise. A change from 46.11 to 47.07 is **+0.97 percentage points**, not +0.97 percent relative. Throughput and runtime changes use relative percentages.
- **Equal-source macro AP** averages ChimpACT and PanAf AP with equal weight. **Pooled counts** sum animals across frames; **mean-recording AP** gives recordings equal weight. These summaries have different denominators. In particular, 20,144 PanAf validation frames should not silently outweigh 1,900 ChimpACT frames when the intended setting is zoo-like.
- Historical stages used different splits, frame pools, recipes and thresholds. Do not plot all their AP values as one cumulative improvement curve. Use matched within-experiment comparisons. Unsupported COCO size bins reported as −1 mean unavailable, not negative accuracy.
- Confidence changes, score calibration and postprocessing can change the FP rate. Compare the same numeric cutoff **and**, where possible, recall at a matched FP budget. Choose that operating policy using development data before a final independent evaluation.
- Adjacent video frames are correlated. Group uncertainty estimates by recording/component, retain the source breakdown, and distinguish recording-sampling uncertainty from variation across training seeds. Most training comparisons here are single-seed comparisons with a historical control.

## Which metrics fit which question

| Experiment question | Main evidence | Safeguards and reason |
| --- | --- | --- |
| First detector baseline | Recall, precision, FP/frame, complete-frame recovery | Show what is missed and what is falsely passed downstream; establish detector versus tracker errors. |
| Detector or input-resolution selection | AP50:95, AP75, fixed-cutoff recall; common-machine latency | Precision/FP, source-specific results and memory prevent choosing an expensive or noisy detector from one accuracy score. |
| Tracker selection | HOTA, AssA, IDF1, ID switches and fragmentation | DetA, MOTA, tracked FP/FN expose whether stronger association comes from retaining more wrong tracks. |
| Scores, NMS, or loss changes | AP/AP75, score ordering, accurate-candidate survival | Precision, FP/frame and recall at matched FP budgets test whether extra boxes are useful. Include latency for extra heads/postprocessing. |
| Generalisation | Same-checkpoint train/validation gap and reviewed external performance | Matched conditions, recording variation and source coverage; a gap is not proof that training longer caused overfitting. |
| Sampling or training efficiency | AP/recall retained per optimizer update and measured time | Source-specific safeguards, coverage, validation overhead and hardware/runtime conditions; fewer draws are not necessarily fewer elapsed hours. |
| Domain augmentation | Overall AP plus real intended-case hit counts/recall and AP | Ordinary-case regression, FP/precision, source breakdown and synthetic donor/host separation guard against learning only the synthetic task. |

## Decisions supported by the evidence

| Finding | Appropriate README conclusion |
| --- | --- |
| RF-DETR won the early detector comparison and remained much stronger on v3 AP | The later MobileNet focus was an efficiency and experimentation choice, not an AP victory over RF-DETR. |
| Resolution and broader training recovered more animals but added FPs | Describe coverage gains together with their precision and cost trade-offs. |
| Soft-NMS improved AP, with strongly cutoff-dependent FP costs | Treat it as an operating-policy candidate, not an unconditional detector upgrade. |
| Quality loss, ranking loss and recording balancing did not establish reliable overall gains | Retain their diagnostic findings without describing them as successful fixes for generalisation. |
| Informed reduced-budget sampling beat its random comparator but missed the ChimpACT safeguard | It is a partial efficiency result, not demonstrated equivalence to the full-budget model. |
| Augmentation improved selected difficult cases but overall AP barely changed or regressed | Claim targeted evidence, identify source and ordinary-case trade-offs, and avoid a general robustness claim. |

The sections below retain the E04–E25 audit labels so each result can be traced to its original experiment. They need not all become separate README headings.

<a id="e04"></a>

## E04 First supervised detector baseline

**Purpose and setup.** Establish how well a project-trained detector works and separate detection failures from tracking association failures. This was an exploration, not a formal intervention hypothesis. A COCO-pretrained Faster R-CNN ResNet-50/FPN used a 2,000-frame fast training subset and a simple IoU tracker, with recording-group splits.

**Metrics and why.** Precision, recall and FP/frame expose the coverage/noise trade-off. Complete-frame recovery matters because downstream per-chimp analysis needs every visible animal. Tracking coverage and identity errors help locate the bottleneck.
| Saved population | Cutoff | TP / FP / FN | Precision | Recall | F1 | FP/frame |
| --- | --- | --- | --- | --- | --- | --- |
| Validation, 372 frames | 0.85 | 432 / 453 / 338 | 48.81 | 56.10 | 52.21 | 1.218 |
| Historical test, 400 frames | 0.85 | 945 / 403 / 530 | 70.10 | 64.07 | 66.95 | 1.008 |

Only 17.47% of validation positive frames contained all chimps recovered. In the custom tracker diagnostic, ground-truth boxes gave observation coverage 1.000 versus 0.561 with detector boxes; missed observations rose from 0 to 338 and identity switches from 7 to 24.

**Finding and decision.** Missing and noisy boxes were a substantial upstream bottleneck. Compare detector/tracker alternatives next, instead of attributing all failures to association. Ground-truth-box tracking is diagnostic rather than attainable deployed performance. These early custom tracking measures are not interchangeable with later TrackEval scores.

**Reporting boundary.** E04 did not save a full COCO AP50:95 baseline. Do not invent one or compare its confidence-0.85 recall directly to later confidence-0.50 recall. The historical test result belongs to this early protocol; it is not the final v3 test result. Saved notebook cells 21 and 30 contain the numbers above.

**Evidence:** [chimp_detector_tracker_baseline](../../notebooks/chimp_detector_tracker_baseline.ipynb).

<a id="e05"></a>

## E05 Three detectors and three trackers

**Purpose and hypothesis.** Determine whether a stronger detector or tracker addresses the E04 bottleneck. Three detectors were paired with IoU, ByteTrack and OC-SORT on shared cached validation frames. True test evaluation remained disabled.

**Metrics and why.** Use AP50:95 and operating recall/FP to choose detector quality. Use HOTA, AssA, IDF1 and identity switches to assess association; check MOTA and tracked FP/FN because maintaining extra tracks can improve association while adding noise.
| Detector, 579 validation frames | AP50:95 | Recall at 0.50 | Precision | FP/frame |
| --- | --- | --- | --- | --- |
| Faster R-CNN ResNet | 28.52 | 71.20 | 38.56 | 2.865 |
| YOLO26m | 23.92 | 46.24 | 79.06 | 0.309 |
| RF-DETR Small | 54.94 | 68.26 | 87.09 | 0.256 |

| RF-DETR tracker | HOTA | AssA | IDF1 | MOTA | ID switches | Tracked FP / FN |
| --- | --- | --- | --- | --- | --- | --- |
| bytetrack | 52.49 | 56.54 | 58.88 | 48.56 | 28 | 279 / 445 |
| iou | 52.41 | 49.62 | 55.52 | 52.60 | 81 | 148 / 464 |
| ocsort | 49.94 | 52.03 | 56.32 | 53.90 | 34 | 115 / 525 |

**Finding and decision.** RF-DETR Small was a clear detector-quality improvement on this pilot. ByteTrack reduced identity switches from 81 to 28 and improved association compared with IoU tracking, but tracked FPs increased from 148 to 279 and MOTA decreased from 52.60 to 48.56. Its HOTA advantage was only 0.08 points. It was an association trade-off, not a win on every tracking metric.

Carry RF-DETR forward for detector development and retain the tracker trade-off explicitly. Tracker CLR_FP counts follow tracker lifecycle/low-score policies and are not automatically the same as detector FPs. The detector table is in saved cell 41; the disabled-test boundary is in cell 55.

**Evidence:** [chimp_detector_tracker_comparison](../../notebooks/chimp_detector_tracker_comparison.ipynb); [e05_tracking](evidence/e05_tracking.csv).

<a id="e06"></a>

## E06 RF-DETR with the full eligible ChimpACT pool

**Purpose and hypothesis.** Test whether expanding beyond the pilot training subset improves animal coverage. Re-evaluate the pilot and the full-pool model on the same 1,671 validation frames.

**Metrics and why.** AP50:95 summarizes detection quality; recall and complete-frame recovery test the coverage hypothesis. Precision, FP counts and AP75 check whether the extra coverage brings noise or weaker localization.
| Model | AP50:95 | AP75 | Recall at 0.50 | Precision | TP / FP / FN |
| --- | --- | --- | --- | --- | --- |
| pilot | 44.82 | 43.93 | 63.29 | 86.20 | 2,336 / 374 / 1,355 |
| full_baseline | 45.11 | 43.08 | 68.95 | 85.37 | 2,545 / 436 / 1,146 |

**Finding and decision.** Recall rose 5.66 points and complete-positive-frame recovery rose from 33.27% to 45.47%, while AP50:95 rose only 0.29 points. The model added 209 TPs and 62 FPs; precision fell 0.83 points and AP75 fell 0.85 points. This supports better coverage, with a measurable trade-off. The selected full-pool checkpoint was epoch 5; longer exposure was not automatically better.

Retain the fuller training pool and investigate geometry/resolution. Mean matched IoU fell from 0.821 to 0.810, but the matched animal set changed: recovering harder animals can lower this conditional average without proving the previously detected boxes worsened.

**Evidence:** [chimp_rfdetr_tuning](../../notebooks/chimp_rfdetr_tuning.ipynb); [e06_full_training](evidence/e06_full_training.csv).

<a id="e07"></a>

## E07 RF-DETR input resolution from 512 to 640

**Purpose and hypothesis.** Higher resolution may recover animals whose geometry is difficult at 512. Fresh initialization and the training recipe were held consistent; both selected models were evaluated on the same 1,671 frames.

**Metrics and why.** AP75 and AP50:95 address box precision; recall/FN address recovered animals. FP/precision and measured call time determine whether that gain is practical.
| Resolution | AP50:95 | AP75 | Recall | Precision | FP / FN | Mean call ms |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 45.11 | 43.08 | 68.95 | 85.37 | 436 / 1,146 | 28.98 |
| 640 | 47.09 | 45.50 | 76.21 | 84.25 | 526 / 878 | 34.20 |

**Finding and decision.** AP50:95 improved 1.97 points and recall improved 7.26 points, with 268 additional TPs. FPs rose by 90, precision fell 1.13 points, and mean detector-call time increased about 18.0%. AR100 fell slightly, 71.78 to 71.38, despite the fixed-cutoff recall gain; those recall definitions answer different questions.

Keep 640 as a measured accuracy/cost option. The subsequent merged-data baseline returned to 512 for its own comparison protocol; it did not inherit every earlier intervention. Call time is not end-to-end video pipeline FPS.

**Evidence:** [chimp_rfdetr_tuning](../../notebooks/chimp_rfdetr_tuning.ipynb); [e07_resolution](evidence/e07_resolution.csv).

<a id="e08"></a>

## E08 Task-aware dataset audit and rebuild

**Purpose and hypothesis.** Improve dataset validity and source coverage before judging model generalisation. Preserve native labels, unknown-versus-negative semantics and provenance; group known recording relationships to reduce leakage.

**Metrics and why.** This is a data-validity intervention. Source counts, eligible labels, component splits, duplicate/exposure checks and reproducible rebuilds are the relevant evidence. An AP change across a rebuilt split cannot isolate the effect of merging.
| Frozen v3 detector pool | ChimpACT | PanAf | Total |
| --- | --- | --- | --- |
| Training frames | 11,362 | 8,964 | 20,326 |
| Validation frames | 1,900 | 20,144 | 22,044 |
| Training components | 16 | 121 | 137 |
| Validation components | 3 | 26 | 29 |

**Finding and decision.** The master dataset covered 1,543 videos. Native ChimpBehave focal-animal boxes were unsuitable as complete-scene training labels; later external evaluation used separately human-reviewed exports. ChimpACT labels roughly one frame in ten whereas PanAf labels every frame, so raw frame count and video duration do not represent equivalent temporal diversity. The frozen detector training view already temporally thinned PanAf with a **0.4-second minimum gap**, selecting **8,964 of 89,628 eligible training frames**. Validation retained all eligible native frames. This is part of the training-data recipe, not evidence of an attributable accuracy gain.

Crucially, the old 640 checkpoint had trained on 900 frames now belonging to the 1,900-frame v3 ChimpACT validation pool. It could not serve as a clean v3 control. Train the merged 512 baseline from fresh generic initialization. The grouping audit addresses known hashes, parents and reviewed recording relationships; it does not certify unseen biological identities or entirely unseen sites.

**Evidence:** [e08_v3_dataset](evidence/e08_v3_dataset.md); [e08_merge_design](evidence/e08_merge_design.md); [e12_control_provenance](evidence/e12_control_provenance.json).

<a id="e09"></a>

## E09 Fresh merged RF-DETR baseline and fit gap

**Purpose and hypothesis.** Establish a valid v3 RF-DETR baseline, then test whether it generalises similarly across sources. The 512 recipe used equal-source replacement sampling and 15,264 presentations per epoch; the selected checkpoint was epoch 12.

**Metrics and why.** Equal-source AP and source-specific recall/FP prevent the larger PanAf validation pool from dominating. Compare train and validation performance under matched conditions to test whether a gap persists beyond simple condition composition.
| Source | AP50:95 | Recall at 0.50 | Precision | TP / FP / FN |
| --- | --- | --- | --- | --- |
| ChimpACT | 68.03 | 83.33 | 94.23 | 5,799 / 355 / 1,160 |
| PanAf | 69.49 | 91.98 | 91.04 | 20,068 / 1,975 / 1,750 |

Equal-source AP50:95 was **68.76**. The condition-matched fit diagnostic gave ChimpACT AP 89.28 on training versus 68.10 on validation, a **21.17-point gap**; PanAf was 75.35 versus 68.82, a **6.54-point gap**. These diagnostic samples are distinct from the full-validation table.

**Finding and decision.** Good pooled performance did not remove a source-specific generalisation problem. Retain ChimpACT-specific reporting and examine efficiency and difficult geometries before assuming more epochs are the solution. The merged baseline is not directly comparable with E06/E07 AP because the validation dataset changed.

**Evidence:** [chimp_rfdetr_merged_training](../../notebooks/chimp_rfdetr_merged_training.ipynb); [e09_merged_rf](evidence/e09_merged_rf.csv); [e09_rf_gap](evidence/e09_rf_gap.csv).

<a id="e10"></a>

## E10 RF-DETR training efficiency screens

**Purpose and hypothesis.** Increase experiment throughput without changing the learning problem. Separate short batching/freezing probes from full accuracy experiments and cloud projections.

**Metrics and why.** Measure images/sec, time per optimizer update, memory and resume correctness; preserve effective batch and training behavior. Final validation AP is still needed before claiming a change preserves accuracy. A short throughput test is not a full-epoch benchmark.
| Local batching probe | Training images/sec | Validation images/sec | Peak allocated training GiB |
| --- | --- | --- | --- |
| Batch 2, accumulation 8, eval 2; two baselines averaged | 10.90 | 22.66 | 2.10 |
| Batch 4, accumulation 4, eval 8 | 12.64 | 36.62 | 3.46 |

Training throughput improved **16.1%** and validation throughput **61.6%** in this short native probe. For equal image counts, that corresponds to about **13.8% less training compute time** and **38.1% less validation compute time**, excluding fixed overhead. These are derived probe estimates, not measured full-epoch savings.

Freezing embeddings plus two early encoder blocks reduced mean update time from about **1.207 to 1.173 seconds**, only **2.8%**; the saved whole-epoch estimate was about **1.69%** if validation stayed unchanged. Trainable parameters fell from 31.79M to 27.55M. No final AP result established an acceptable accuracy trade-off for freezing.

**Finding and decision.** Larger tested batches offered a useful engineering direction. Freezing offered little demonstrated wall-time benefit. Cloud smoke/resume checks passed, but projected 30-epoch times of 25.94 versus 23.24 hours were not a matched complete training experiment. Do not report those projections as a measured cloud speed-up or claim AP was preserved by the screens.

**Evidence:** [chimp_rfdetr_merged_training](../../notebooks/chimp_rfdetr_merged_training.ipynb); [e10_batch_probe](evidence/e10_batch_probe.json); [e10_freezing](evidence/e10_freezing.csv); [e10_cloud_projection](evidence/e10_cloud_projection.json); [e10_cloud_verification](evidence/e10_cloud_verification.json).

<a id="e11"></a>

## E11 RF-DETR targeted context crops

**Purpose and hypothesis.** Give small animals and overlap groups more useful scale/context variation without truncating other annotated animals. Attempt targeted crops on 20% of training draws, with rejection/fallback to native augmentation. Compare fresh selected checkpoints on the same v3 pool.

**Metrics and why.** Source AP and AP75 test geometry; recall and FP expose whether tighter context preserves whole-scene detection, especially on zoo-like ChimpACT. Attempt probability is not the actual successful-crop rate.
| Model/source | AP50:95 | Recall | TP / FP / FN |
| --- | --- | --- | --- |
| Baseline / ChimpACT | 68.03 | 83.33 | 5,799 / 355 / 1,160 |
| Context crop / ChimpACT | 67.53 | 82.94 | 5,772 / 402 / 1,187 |
| Baseline / PanAf | 69.49 | 91.98 | 20,068 / 1,975 / 1,750 |
| Context crop / PanAf | 70.54 | 93.14 | 20,321 / 2,001 / 1,497 |

**Finding and decision.** Equal-source AP increased only **0.28 points**, 68.76 to 69.04. PanAf gained 1.05 points while ChimpACT lost 0.50 points and gained 47 FPs. Pooled across sources, 226 extra TPs came with 73 extra FPs. This is not a uniform improvement for the intended environment.

The crop-trained RF-DETR model became a reference in the seven-recipe comparison, with its distinct training recipe stated. Later MobileNet experiments began from MobileNet's original pretrained initialization; the RF-DETR crop intervention was not inherited by them. The saved call-FPS columns in this comparison use different timing contexts and should not be treated as a controlled crop latency benchmark.

**Evidence:** [chimp_rfdetr_merged_training](../../notebooks/chimp_rfdetr_merged_training.ipynb); [e11_context_crop](evidence/e11_context_crop.csv).

<a id="e12"></a>

## E12 Seven detector recipes and the MobileNet pivot

**Purpose and hypothesis.** Reassess the accuracy/cost choices before investing in more training. Seven detector recipes were evaluated on frozen v3 validation; latency used a common machine, FP32 and batch size one.

**Metrics and why.** Use source-macro AP, source AP, recall at a stated FP budget, latency and memory. This is a recipe comparison, not a pure architecture ablation: RF-DETR Small includes its prior crop/EMA recipe and training hardware differed between runs.
| Detector | Macro AP50:95 | ChimpACT AP | PanAf AP | Median call ms |
| --- | --- | --- | --- | --- |
| YOLO26n | 45.31 | 34.59 | 56.03 | 22.24 |
| YOLO26s | 44.03 | 34.78 | 53.29 | 22.01 |
| YOLO26m | 38.53 | 29.50 | 47.55 | 25.05 |
| Faster R-CNN MobileNetV3-Large FPN | 46.11 | 38.55 | 53.66 | 20.07 |
| Faster R-CNN ResNet-50 FPN | 56.23 | 50.88 | 61.58 | 76.29 |
| RF-DETR Nano | 66.86 | 64.31 | 69.42 | 24.69 |
| RF-DETR Small | 69.14 | 67.73 | 70.55 | 26.09 |

The saved validation threshold sweep used an example **source-mean FP/frame budget of 0.20**. Achieved rates matter, rather than only quoting that upper limit:

| Detector | Selected cutoff | Macro recall at selected cutoff | Actual source-mean FP/frame |
| --- | --- | --- | --- |
| YOLO26n | 0.50 | 62.83 | 0.168 |
| YOLO26s | 0.55 | 54.86 | 0.199 |
| YOLO26m | 0.50 | 45.98 | 0.198 |
| Faster R-CNN MobileNetV3-Large FPN | 0.90 | 62.99 | 0.191 |
| Faster R-CNN ResNet-50 FPN | 0.97 | 75.38 | 0.187 |
| RF-DETR Nano | 0.55 | 86.05 | 0.155 |
| RF-DETR Small | 0.45 | 88.96 | 0.177 |

**Finding and decision.** MobileNet was a fast two-stage detector with useful pipeline access for diagnosing scores and NMS. It was not the accuracy winner. RF-DETR Nano provided **20.76 more AP points for about 4.62 ms additional median call time**; RF-DETR Small remained strongest on AP. MobileNet became the efficiency/experimentation path, while the stronger RF-DETR reference remained relevant for deployment choice.

The 0.20 FP/frame allowance was a development example, not an established deployment requirement. Thresholds were chosen on these validation data and need independent confirmation; source-mean FP can also conceal worse behavior on one source. Common-machine inference timings support this comparison. Cross-GPU training hours do not support an architecture-only training-speed ranking. The RF-DETR numbers differ slightly from E11's standalone report because this table belongs to the later common evaluation protocol.

**Evidence:** [detector_model_comparison](../../notebooks/detector_model_comparison.ipynb); [e12_seven_detectors](evidence/e12_seven_detectors.csv); [e12_operating_points](evidence/e12_operating_points.csv).

<a id="e13"></a>

## E13 Trace where accurate MobileNet candidates disappear

**Purpose and hypothesis.** Determine whether errors arise because no accurate candidate exists, refinement fails, confidence ranks it badly, or NMS removes it. Start with 104 diagnostic frames, then broaden to 128 representative validation frames per source plus separate stress cases. Normal-forward parity checked that tracing reproduced native outputs.

**Metrics and why.** Track one-to-one geometric opportunity at each stage and the quality/score ordering of competitors. AP alone cannot locate a pipeline failure. Use representative samples for rates and reviewed stress cases for mechanisms.
| Representative weighted diagnostic | Refined candidates at IoU 0.75 | Final native output at IoU 0.75 |
| --- | --- | --- |
| ChimpACT | 73.46% | 48.76% |
| PanAf | 76.61% | 63.88% |

**Finding and decision.** Useful geometry often existed before final output, supporting tests of score ordering and suppression. Other animals lacked accurate candidates and cannot be rescued by score ranking alone. These percentages are geometric diagnostic opportunities, not AP or deployable oracle performance. The stage difference should not all be attributed to NMS without the per-target score/filter/suppressor trace.

Test postprocessing and box-quality supervision, while retaining candidate-generation/refinement limitations as a separate future direction.

**Evidence:** [detector_model_comparison](../../notebooks/detector_model_comparison.ipynb); [mobilenet_boxquality](../../notebooks/mobilenet_boxquality.ipynb).

<a id="e14"></a>

## E14 Soft NMS and the false positive trade off

**Purpose and hypothesis.** Preserve overlapping accurate boxes by decaying competitors' scores rather than deleting them, using the same trained weights. Sampled replays were followed by a complete 22,044-frame linear Soft-NMS evaluation.

**Metrics and why.** AP/AP75 measure the ranked-detection outcome. Fixed-cutoff recall **must** be paired with precision, TP/FP/FN and FP/frame, because retaining more candidates can generate many duplicates or other unmatched predictions. Compare matched-FP operating points before deciding deployment utility.

Equal-source **AP50:95 rose 46.11 → 47.07 (+0.97 points)** and AP75 rose 46.69 → 49.14 (+2.45), while AP50 fell 78.35 → 77.78 (−0.56). The operating-point results show why that is not the whole conclusion:
| Source | Cutoff | NMS | Recall | Precision | FP/frame | TP / FP / FN |
| --- | --- | --- | --- | --- | --- | --- |
| ChimpACT | 0.05 | Hard | 76.56 | 52.85 | 2.502 | 5,328 / 4,754 / 1,631 |
| ChimpACT | 0.05 | Soft | 79.47 | 33.50 | 5.777 | 5,530 / 10,976 / 1,429 |
| ChimpACT | 0.50 | Hard | 64.88 | 74.25 | 0.824 | 4,515 / 1,566 / 2,444 |
| ChimpACT | 0.50 | Soft | 64.88 | 74.25 | 0.824 | 4,515 / 1,566 / 2,444 |
| PanAf | 0.05 | Hard | 86.38 | 72.77 | 0.350 | 18,846 / 7,052 / 2,972 |
| PanAf | 0.05 | Soft | 87.30 | 42.89 | 1.259 | 19,048 / 25,359 / 2,770 |
| PanAf | 0.50 | Hard | 80.91 | 89.52 | 0.103 | 17,653 / 2,067 / 4,165 |
| PanAf | 0.50 | Soft | 80.91 | 89.52 | 0.103 | 17,653 / 2,067 / 4,165 |

![Recall versus false positives at saved confidence cutoffs](figures/soft_nms_recall_fp.png)

**Finding and decision.** At confidence 0.05, pooled TPs increased **24,174 → 24,578**, recovering 404 additional animals, while FPs increased **11,806 → 36,335**, adding 24,529 unmatched predictions. These are derived sums of the two source rows, not source-macro metrics. At confidence 0.50, the report's TP/FP/FN counts were identical for hard and linear Soft-NMS in both sources. In this implementation, linear decay applies when box overlap exceeds 0.50 and multiplies score by `1 − IoU`; a decayed probability is therefore below 0.50. Its rescued competitors enter the lower-confidence region, which explains why the low-cutoff trade-off is central.

The saved coarse matched-FP sweep also gives identical hard/linear recall, **62.99%**, at cutoff 0.90 and source-mean FP/frame **0.191**. It does not demonstrate an operating recall win at that FP budget. A finer independently assessed operating curve could change the choice, but is not established by these saved points.

**README-safe conclusion:** Soft-NMS improved ranked AP and low-score candidate recovery, with a strong cutoff-dependent FP cost and no count improvement at the saved 0.50 cutoff. Do not describe it as a free recall improvement. Its extra runtime and final detector/tracker threshold policy also need a matched measurement before a deployment recommendation.

**Evidence:** [detector_model_comparison](../../notebooks/detector_model_comparison.ipynb); [detector_box_quality_head](../../notebooks/detector_box_quality_head.ipynb); [e14_e15_full_validation](evidence/e14_e15_full_validation.csv); [e14_confidence_sweep](evidence/e14_confidence_sweep.csv); [e15_matched_fp](evidence/e15_matched_fp.csv); [e14_soft_nms_code](../../notebooks/video_pipeline/detector_soft_nms.py).

<a id="e15"></a>

## E15 Frozen detector box quality head

**Purpose and hypothesis.** Learn a cheap box-quality signal without retraining the backbone. A head used frozen features from 4,096 training frames and a 256-frame monitor; selected epoch 5. Quality-led suppression chose boxes, then either retained each selected box's native class score (`quality_keep_score`) or used the maximum native class score in its suppressed overlap cluster (`quality_cluster_score`). Predicted IoU was not directly substituted for detection confidence.

**Metrics and why.** A correlation with IoU is a surrogate, not the end result. Evaluate full AP, matched-FP recall and added latency to see whether the head helps actual detection at an acceptable cost.
| Method | Macro AP50:95 | AP75 | AR100 |
| --- | --- | --- | --- |
| native_hard_nms | 46.11 | 46.69 | 54.18 |
| soft_linear | 47.07 | 49.14 | 60.64 |
| quality_keep_score | 43.85 | 43.78 | 54.97 |
| quality_cluster_score | 46.32 | 47.17 | 54.97 |

At the saved source-mean FP/frame budget near 0.191, native recall was **62.99%**, quality selection with the chosen box's own score **57.20%**, and cluster-score selection **63.17%**. Their thresholds differed; matching only numeric confidence would be misleading.

**Finding and decision.** Cluster-score selection gained just **0.21 AP points**, while keeping the quality-selected box's own class score lost **2.25**. In its same-session benchmark, cluster-score selection increased median call time **22.76 → 28.87 ms**, about **26.9%**. A 0.18-point matched-budget recall increase does not establish a worthwhile accuracy/cost improvement from this one sweep. Do not promote the extra head as a successful final upgrade; use the finding to motivate a training-time quality objective. This latency session is distinct from E12's benchmark.

**Evidence:** [detector_box_quality_head](../../notebooks/detector_box_quality_head.ipynb); [e14_e15_full_validation](evidence/e14_e15_full_validation.csv); [e15_matched_fp](evidence/e15_matched_fp.csv); [e15_head_latency](evidence/e15_head_latency.csv); [e15_postprocessing_code](../../notebooks/video_pipeline/box_quality_evaluation.py).

<a id="e16"></a>

## E16 Quality aware classification targets

**Purpose and hypothesis.** Align chimp confidence with refined-box quality. Retrain from the original generic initialization using the original sampler/settings, replacing hard foreground classification targets with detached IoU-derived soft targets while retaining native box objectives.

**Metrics and why.** AP and AP75 test whether score-quality alignment improves final detection; AR and source results check for lost candidate coverage. Foreground/background score distributions, precision/FP and actual RoI eligibility are mechanism safeguards.
| Method | Macro AP50:95 | AP75 | AR100 |
| --- | --- | --- | --- |
| reference | 46.11 | 46.69 | 54.18 |
| quality_ce | 45.93 | 46.55 | 54.08 |

**Finding and decision.** AP fell **0.18 points** overall, with ChimpACT −0.09 and PanAf −0.27. No final AP improvement was demonstrated. Lower soft targets can also weaken foreground confidence; the subsequent sampler/target probes were relevant to that mechanism, but did not prove a unique cause of the result.

Retain native classification pressure in the next loss test and add a bounded ranking term instead of replacing its targets. Fresh 16-batch training-mode RoI probes describe sampled behavior at the audited checkpoint; they are not a replay of all historical training RoIs. The AP table alone cannot establish that FP/precision was preserved.

**Evidence:** [mobilenet_boxquality](../../notebooks/mobilenet_boxquality.ipynb); [e16_quality_ce](evidence/e16_quality_ce.csv).

<a id="e17"></a>

## E17 External evaluation and a larger generalisation check

**Purpose and hypothesis.** Test frozen MobileNet performance beyond familiar recordings and check that the train/validation gap is not an artifact of a tiny sample. Human reviewers confirmed every visible chimp was checked in the external exports.

**Metrics and why.** Report external AP together with recall, precision and FP, grouped by parent recording. For the train/validation comparison, use the same checkpoint, preprocessing, metrics and recording coverage; compare similar conditions and bootstrap recordings rather than adjacent frames.
| Population | Frames | AP50:95 | Recall at 0.50 | Precision | TP / FP / FN |
| --- | --- | --- | --- | --- | --- |
| ChimpACT validation | 1,900 | 38.55 | 64.88 | 74.25 | 4,515 / 1,566 / 2,444 |
| PanAf validation | 20,144 | 53.66 | 80.91 | 89.52 | 17,653 / 2,067 / 4,165 |
| Reviewed external, pooled | 46,604 | 28.12 | 54.75 | 65.15 | 43,914 / 23,487 / 36,288 |

| 512-frame/source/split recording diagnostic | Mean training-recording AP | Mean validation-recording AP | Gap and recording-bootstrap 95% interval |
| --- | --- | --- | --- |
| ChimpACT; 16 train / 3 validation components | 79.16 | 38.58 | 40.57 [35.08, 46.43] |
| PanAf; 116 sampled train / 26 validation components | 71.71 | 52.26 | 19.45 [10.04, 29.39] |

**Finding and decision.** A substantial generalisation gap was supported, especially on ChimpACT. The external score also demonstrates deployment-relevant difficulty, but a pooled external AP of 28.12 and equal-source validation AP of 46.11 are different populations, not a controlled estimate of overfitting caused by epoch count.

Original validation loss was not saved across the 25 training epochs. The training-loss curve plus validation AP did not show a clear late-epoch validation collapse. New fixed-checkpoint loss measurements cannot reconstruct that missing progression. It is defensible to describe a generalisation gap and investigate its causes; it is not necessary to claim definitive epoch-wise overfitting.

Recording intervals are conditional on these samples/checkpoints and do not measure seed uncertainty; three ChimpACT validation components limit generality. Once external failures were inspected to guide development, this set ceased to be an untouched final test. Use it transparently as external development evidence and reserve a new final holdout if making a final unbiased generalisation claim. Saved cell 21 supplies the external table.

**Evidence:** [mobilenet_external_evaluation](../../notebooks/mobilenet_external_evaluation.ipynb); [mobilenet_experiment_rankingloss](../../notebooks/mobilenet_experiment_rankingloss.ipynb); [e17_recording_gaps](evidence/e17_recording_gaps.csv).

<a id="e18"></a>

## E18 Recording balanced exposure and postmortem

**Purpose and hypothesis.** Reduce domination by recordings contributing many frames. Retain equal source probability, but choose components uniformly within each source and then frames uniformly within a component. Compare the balanced run with the original checkpoint at the same completed epoch 12.

**Metrics and why.** Matched-epoch source AP, AR and recording-level fit gaps test the generalisation hypothesis. Exposure counts check what changed. Candidate availability and NMS traces help distinguish geometry failure from ordering failure when performance regresses.
| Epoch-12 result | Original sampler | Recording balanced | Change |
| --- | --- | --- | --- |
| Macro AP50:95 | 45.24 | 42.07 | −3.18 points |
| ChimpACT AP50:95 | 38.36 | 31.45 | −6.91 points |
| PanAf AP50:95 | 52.12 | 52.69 | +0.56 points |
| Macro AR100 | 53.49 | 52.16 | −1.33 points |
| ChimpACT recording fit gap | 38.12 | 46.09 | +7.96 points, worse |

**Finding and decision.** This recipe did not reduce the target gap and substantially worsened ChimpACT. It should not replace the original sampler. Balancing components changes the image/scene mixture; it does not guarantee greater useful diversity. Reconstructed expected exposure to ChimpACT box-overlap frames actually rose from **41.60% to 45.14%**, so a simple lack-of-overlap explanation is unsupported.

In the diagnostic ChimpACT sample, pre-NMS IoU-0.75 opportunity stayed near **69.96% → 70.46%**, while native final opportunity fell **44.33% → 39.55%**. A ground-truth oracle replay recovered about 70%, implicating score/suppression decisions for part of this sample's loss. It is not a usable postprocessor or proof of the cause across all validation frames. This postmortem uses a distinct enriched sample from E13. Test score ranking directly while restoring the original sampler.

**Evidence:** [mobilenet_experiment_sampling](../../notebooks/mobilenet_experiment_sampling.ipynb); [e18_sampling_oracle](evidence/e18_sampling_oracle.csv).

<a id="e19"></a>

## E19 Promotion only ranking supervision

**Purpose and hypothesis.** Promote tighter boxes above poorer competing boxes without weakening native foreground classification. Start from original pretrained initialization, keep native losses/sampler/augmentation, and add a scheduled small hinge ranking term on eligible same-animal foreground pairs. Full validation ran each epoch for 25 epochs; selected epoch 20.

**Metrics and why.** Final AP/AP75 establish actual utility; AR alone does not. Source scores guard the intended environment. Mechanism checks must establish improved ordering and survival at the FP budget, rather than merely a nonzero auxiliary loss.
| Method | Macro AP50:95 | AP50 | AP75 | AR100 |
| --- | --- | --- | --- | --- |
| historical_control | 46.11 | 78.35 | 46.69 | 54.18 |
| ranking | 46.16 | 78.16 | 46.59 | 54.74 |

**Finding and decision.** AP50:95 changed **+0.06 points**, AP50 **−0.19**, AP75 **−0.10**, and AR100 **+0.56**. ChimpACT AP changed only **+0.005 points**. This does not establish a useful overall improvement or a fixed generalisation gap. Keep the original control as reference and investigate what the term actually changed before changing its strength or training longer.

The eligibility gates required a tight box IoU ≥0.75, both candidates IoU ≥0.50, a quality gap ≥0.10, shared assigned animal, RPN-origin candidates and sufficient mutual overlap. Those gates protect unrelated examples but can omit harmful competitors.

**Evidence:** [mobilenet_experiment_rankingloss](../../notebooks/mobilenet_experiment_rankingloss.ipynb); [e19_ranking](evidence/e19_ranking.csv).

<a id="e20"></a>

## E20 Comparable conditions and the ranking mechanism audit

**Purpose and hypothesis.** Separate source composition from genuine failure modes, then check whether ranking improved its intended mechanism. Use single/chimp-count, size, edge and overlap strata with ordinary controls; distinguish visible physical overlap/obstruction from box-overlap proxies. Compare 64 matched training and 64 matched validation images, plus selected illustrations.

**Metrics and why.** Measure accurate-candidate existence, score ordering on shared comparable targets, survival through NMS, suppressor eligibility and the auxiliary/native gradient scale. Use training versus validation to test transfer. Conditional mechanism rates need their own denominators; they are not whole-dataset AP.

**Source comparison.** The original control's PanAf advantage shrank after matching available frame conditions, but persisted. Chimp count/size/edge and box-overlap matching does not control all visibility, annotation or recording differences.
| Control comparison | ChimpACT frames / components | ChimpACT AP50:95 | PanAf frames / components | PanAf AP50:95 |
| --- | --- | --- | --- | --- |
| Temporally spaced, all | 1,900 / 3 | 38.55 | 2,016 / 26 | 53.79 |
| Strict common support, all | 352 / 2 | 44.14 | 352 / 17 | 51.92 |
| Strict, single animal | 158 / 2 | 50.95 | 158 / 17 | 54.01 |
| Strict, substantial box overlap | 44 / 2 | 32.64 | 44 / 7 | 37.78 |

The control gap was **15.24 points** in the spaced pool and **7.78 points** in strict common support. Three prediction-blind strict frame selections gave gaps **6.96–7.78 points**; these are selection sensitivity checks, not confidence intervals or different training seeds. Strict separated-crowd support had only **nine frames/source**, including one ChimpACT component, so that control cannot settle all crowding questions. Box overlap is not itself proof of physical occlusion; the reviewed frames separate genuine overlap from posts, vegetation, truncation and incomplete scene labels.

**Ranking mechanism.** On targets with comparable candidates shared by the control and ranking checkpoints:
| Shared comparable targets | Targets | Correct ordering: control | Correct ordering: ranking |
| --- | --- | --- | --- |
| Training / ChimpACT | 64 | 71.88% | 67.19% |
| Training / PanAf | 43 | 60.47% | 55.81% |
| Validation / ChimpACT | 75 | 36.00% | 34.67% |
| Validation / PanAf | 38 | 52.63% | 55.26% |

**Finding.** There was no consistent training-ordering improvement to transfer. A fresh eight-batch no-update gradient probe had six nonzero ranking batches; among active batches the median ranking/native classification-head gradient-norm ratio was **13.1%**. The term was active, but activity does not prove it corrected relevant mistakes. In the ranking validation audit, **42** targets lost accurate boxes; only **20** had an inference-time pair satisfying the reconstructed loss-scope rules. These are hypothetical checkpoint-time eligibility checks, not evidence that the same pairs were sampled during historical training. Other targets lacked accurate candidates: ranking cannot promote a box that does not exist.

The audit also replayed postprocessing on the sampled checkpoints. Examples below use **32 validation frames per source**, not full validation. Here “recall at score 0.5” follows the report's `score05` field.
| Checkpoint / source | Postprocess | AP50:95 | Recall at 0.50 | FP/frame at 0.50 |
| --- | --- | --- | --- | --- |
| original_control / ChimpACT | native | 43.57 | 71.43 | 0.688 |
| original_control / ChimpACT | linear | 44.20 | 71.43 | 0.688 |
| original_control / PanAf | native | 42.49 | 70.15 | 0.125 |
| original_control / PanAf | linear | 42.77 | 70.15 | 0.125 |
| ranking / ChimpACT | native | 43.73 | 70.48 | 0.812 |
| ranking / ChimpACT | linear | 44.45 | 70.48 | 0.812 |
| ranking / PanAf | native | 42.87 | 73.13 | 0.125 |
| ranking / PanAf | linear | 43.61 | 73.13 | 0.125 |

**Decision.** Do not assume a stronger version of the same ranking loss will fix the bottleneck. Broader pair coverage, candidate/refinement robustness, or domain augmentation are separate hypotheses. Soft-NMS was already replayed with the ranking checkpoint on this sample; a **full-validation evaluation of Soft-NMS with the final augmentation model** was not established here. The direction moved toward data efficiency and realistic augmentation rather than longer training with an unverified mechanism.

**Evidence:** [mobilenet_experiment_rankingloss](../../notebooks/mobilenet_experiment_rankingloss.ipynb); [e20_condition_metrics](evidence/e20_condition_metrics.csv); [e20_matching_sensitivity](evidence/e20_matching_sensitivity.csv); [e20_postprocessing_replay](evidence/e20_postprocessing_replay.csv).

<a id="e21"></a>

## E21 Training frame redundancy inventory

**Purpose and hypothesis.** Check whether many adjacent training frames offer little additional information, so a smaller per-epoch budget could preserve performance. Build an inexpensive training-only appearance/geometry inventory with temporal locality; no detector inference or optimization.

**Metrics and why.** Inventory coverage, similarity-gate sensitivity, visual retained/omitted checks and preparation cost decide whether a budget experiment is plausible. Similarity percentages are not model-performance measurements or certificates that frames can be discarded safely.
| Candidate redundancy gate | ChimpACT | PanAf |
| --- | --- | --- |
| Strict | 14.8% | 30.7% |
| Balanced | 28.0% | 38.8% |
| Exploratory | 38.8% | 43.6% |

**Finding and decision.** The inventory covered **20,326 frames, 137 components and 364 clips**. CPU image-feature extraction took about **3.4 minutes**, with the complete core inventory about **19.3 minutes**. Fourteen visual checks still showed changes in heads/limbs among similar frames. This supported a controlled trial, not permanent deletion.

Compare reduced-budget random and informed sampling under shared quotas, refresh selection over epochs, and include preparation/selection time in cost reporting. Account for the sources' different annotation cadence rather than choosing frames solely from video duration or raw frame count.

**Evidence:** [mobilenet_training_redundancy_inventory](../../notebooks/mobilenet_training_redundancy_inventory.ipynb); [e21_inventory_decision](evidence/e21_inventory_decision.json).

<a id="e22"></a>

## E22 Reduced budget random versus informed sampling

**Purpose and hypothesis.** Determine whether informed frame selection preserves more performance than random selection at the same reduced update budget. Both new arms kept common source/recording/condition/size/edge quotas. Informed selection combined fresh strict visual groups with exploration; selection refreshed each epoch.

**Metrics and why.** AP per source, AR and the predeclared ChimpACT safeguard assess retained performance. Updates, presentations and frame/component coverage establish the actual budget. The full-budget run is a historical reference; the strongest direct comparison is informed versus random.
| Selected checkpoint | Macro AP50:95 | ChimpACT AP | PanAf AP | AR100 | Selected epoch |
| --- | --- | --- | --- | --- | --- |
| historical_control | 46.11 | 38.55 | 53.66 | 54.18 | 20 |
| budget_random | 44.40 | 35.71 | 53.09 | 52.75 | 18 |
| budget_informed | 45.76 | 37.58 | 53.93 | 54.06 | 13 |

All runs completed 25 epochs. Full budget used **15,264 presentations / 954 updates per epoch**, versus **11,440 / 715** in each reduced arm: **23,850 → 17,875 updates**, about **25.1% fewer**. Full validation still ran every epoch, so total time should not be expected to fall by 25% automatically.

**Finding and decision.** Informed selection improved AP **+1.36 points versus random** and was **−0.35 versus the full reference**. However ChimpACT remained **−0.97 points**, exceeding the predeclared maximum tolerated 0.50-point drop. It recovered much of random sampling's loss but did not meet the full acceptance condition. AP75 improved **+1.02 points** against the historical control while AP50:95 remained lower; this is another reason not to cherry-pick one IoU metric.

All 16 ChimpACT and 121 PanAf training components were seen in every arm. Informed sampling left just two ChimpACT frame IDs unseen across the completed run; fewer repeated presentations, rather than wholesale omission of videos, drove most of the exposure reduction. Fewer updates also change how much optimization occurs before epoch-based learning-rate changes, so this does not isolate frame content from schedule/update volume. Treat it as a partial result, not statistical equivalence or a demonstrated fix for generalisation.

**Evidence:** [mobilenet_experiment_budget](../../notebooks/mobilenet_experiment_budget.ipynb); [e22_budget_accuracy](evidence/e22_budget_accuracy.csv); [e22_budget_exposure](evidence/e22_budget_exposure.csv).

<a id="e23"></a>

## E23 Why the informed budget run was not faster in elapsed work time

**Purpose and hypothesis.** Investigate why fewer draws appeared to take almost as long as the full run. Audit saved update counts, selection cost, validation shards, CPU scoring and disposable matched timing probes, without changing production weights.

**Metrics and why.** Separate compute volume, seconds/update, validation cost, selection overhead and recorded active work from calendar time. Otherwise a machine slowdown can be misdiagnosed as a poor sampling algorithm.
| 25-epoch run | Recorded training hours | Recorded validation hours | Combined work hours |
| --- | --- | --- | --- |
| Historical full budget | 4.95 | 3.64 | 8.60 |
| Reduced random | 2.47 | 1.74 | 4.22 |
| Reduced informed | 4.97 | 3.51 | 8.48 |

**Finding and decision.** The informed run genuinely used fewer updates. Its selection cost was only about **9.54 seconds in total**, versus 0.73 seconds for random. Its slow stretch showed roughly **4.80×** slower training, **4.82×** slower validation chunks and **4.90×** slower CPU-only scoring. Current matched probes were about **0.372 seconds/update for both reduced arms**, close to the historical fast rate of 0.373.

The evidence supports a broad runtime/environment slowdown, not expensive informed selection as the crux. The precise trigger remained unresolved; screen-off, throttling or another program should not be asserted as the cause. Report actual work hours honestly, plus the update reduction and matched probe. Do not promise a 25% end-to-end speed-up from these logs. Recorded training/validation work excludes pauses; it is not total calendar duration.

**Evidence:** [mobilenet_experiment_budget](../../notebooks/mobilenet_experiment_budget.ipynb); [e23_budget_runtime](evidence/e23_budget_runtime.csv); [e23_timing_diagnosis](evidence/e23_timing_diagnosis.json).

<a id="e24"></a>

## E24 Three domain specific augmentation runs

**Purpose and hypothesis.** Improve deployment-relevant obstruction, lighting and chimp-overlap robustness without increasing the training budget. Three people used the same portable training notebook, original pretrained initialization, original sampler/native losses and 25 epochs with full validation each epoch. Runs used obstruction, lighting, or overlap plus appearance augmentation; the last included eight reviewed training-derived chimp cutouts.

**Metrics and why.** Report overall and source-specific AP, fixed-cutoff TP/FP/FN/precision/recall, real difficulty-specific performance, ordinary-case regression and actual augmentation exposure. Synthetic success alone cannot establish transfer. Use recording-level uncertainty and keep GPU/runtime differences separate from augmentation effects.
| Model | Macro AP50:95 | Change | ChimpACT AP | PanAf AP |
| --- | --- | --- | --- | --- |
| original_control | 46.11 | 0.00 | 38.55 | 53.66 |
| obstruction | 45.61 | -0.49 | 38.08 | 53.15 |
| lighting | 46.14 | 0.03 | 38.19 | 54.09 |
| chimp_overlap | 46.18 | 0.07 | 39.13 | 53.23 |

**Fixed-cutoff safeguards.** The following counts are newly aggregated from the already saved per-frame cache, retaining `target=all` once per method/frame. Matching is at IoU 0.50 and confidence 0.50; no new model inference was required. The cache's matching differs by one PanAf TP from earlier reports, so compare **within this table**, not across evaluators.
| Model / source | TP / FP / FN | Recall | Precision | FP/frame |
| --- | --- | --- | --- | --- |
| original_control / ChimpACT | 4,515 / 1,566 / 2,444 | 64.88 | 74.25 | 0.824 |
| original_control / PanAf | 17,652 / 2,068 / 4,166 | 80.91 | 89.51 | 0.103 |
| obstruction / ChimpACT | 4,451 / 1,653 / 2,508 | 63.96 | 72.92 | 0.870 |
| obstruction / PanAf | 17,588 / 1,253 / 4,230 | 80.61 | 93.35 | 0.062 |
| lighting / ChimpACT | 4,605 / 1,624 / 2,354 | 66.17 | 73.93 | 0.855 |
| lighting / PanAf | 17,616 / 1,663 / 4,202 | 80.74 | 91.37 | 0.083 |
| chimp_overlap / ChimpACT | 4,540 / 1,562 / 2,419 | 65.24 | 74.40 | 0.822 |
| chimp_overlap / PanAf | 17,338 / 1,952 / 4,480 | 79.47 | 89.88 | 0.097 |

**Finding.** Obstruction lost **0.49 overall AP points**. It reduced pooled FPs from 3,634 to 2,906, but also lost TPs; on ChimpACT alone, FPs **increased 1,566 → 1,653** and TPs **fell 4,515 → 4,451**. A pooled FP reduction is not a zoo-domain win. Lighting was **+0.03 AP points** overall; ChimpACT recall rose 1.29 points with FPs rising 1,566 → 1,624. Overlap plus appearance was **+0.07 AP points** overall, improving ChimpACT AP by 0.58 while reducing PanAf AP by 0.43 and PanAf recall by 1.44 points. These models changed operating behavior; none established a clear overall AP improvement.

PanAf dim-image frames showed a lighting AP gain of **2.42 points** across **2,540 frames / 11 recordings**, versus **−1.41 points** on 6,725 bright frames. The brightness proxy contained no ChimpACT dim cohort, so it cannot establish the same zoo-lighting benefit. Rectangle-overlap subsets are useful broad proxies, but physical overlap and heavy obstruction require the reviewed examples in E25.

**Uncertainty.** Saved paired recording-bootstrap intervals exist for recall, not a completed AP bootstrap. All-animal ChimpACT recall changes and 95% intervals were obstruction **−0.92 [−1.82, +0.89]**, lighting **+1.29 [−0.31, +2.92]**, and overlap **+0.36 [−0.71, +1.04]** points. They include zero and rely on only three validation components. They do not measure training-seed variation or prove equivalence.

**Exposure and cost.** Actual application was **23.67%** for obstruction, **29.98%** for lighting, and **40.33% any augmentation** in the overlap arm, including **14.82% paste** and **29.99% appearance** (categories overlap). All runs used **381,600 presentations / 23,850 updates**; selected epochs were obstruction 17, lighting 20, overlap 20. The RTX 3060, desktop 4060 and laptop 4060 runs cannot supply a controlled augmentation-speed ranking.

**Decision.** Retain overlap plus appearance as a demonstrated domain-focused variant, with its source trade-off, rather than label it the statistically superior detector. Report lighting's conditional benefit and obstruction's mixed result. Decide final deployment by the intended environment and FP/recall/latency requirements; keep the control visible. The combined overlap/appearance arm cannot attribute effects uniquely to copy-paste.

**Evidence:** [mobilenet_augmentation](../../notebooks/mobilenet_augmentation.ipynb); [mobilenet_augmentation_comparison](../../notebooks/mobilenet_augmentation_comparison.ipynb); [e24_augmentation_ap](evidence/e24_augmentation_ap.csv); [e24_derived_counts](evidence/e24_derived_counts.csv); [e24_recall_uncertainty](evidence/e24_recall_uncertainty.csv); [e24_run_audit](evidence/e24_run_audit.csv); [e24_actual_augmentation](evidence/e24_actual_augmentation.csv); [e24_lighting_proxy](evidence/e24_lighting_proxy.csv); [e24_training_times](evidence/e24_training_times.csv).

<a id="e25"></a>

## E25 Real versus synthetic difficult case evaluation

**Purpose and hypothesis.** Check whether each augmentation learned real difficult cases, rather than only recognizable pasted donors or synthetic artifacts. Freeze reviewed panels before this new four-model inference; preserve native ground truth. Count affected original animals separately from all-frame AP and donor detections.

**Metrics and why.** Target hit counts directly answer whether the obscured/dim/overlapping original chimp was recovered. Whole-frame AP measures the complete frame and must not be called AP for only those affected targets. IoU 0.75 checks tighter geometry; ordinary examples and FPs are regression safeguards.

Counts below require confidence ≥0.50 and one-to-one IoU ≥0.50. Each row compares the intended augmentation model with the control on the same panel.
| Augmentation | Real affected animals detected | Real whole-frame AP50:95 | Synthetic original animals detected | Synthetic whole-frame AP50:95 |
| --- | --- | --- | --- | --- |
| obstruction | 7 → 9 / 20 | 41.58 → 42.26 (+0.67) | 34 → 38 / 40 | 59.01 → 69.71 (+10.70) |
| lighting | 7 → 9 / 16 | 36.70 → 41.51 (+4.81) | 34 → 35 / 41 | 58.76 → 59.47 (+0.71) |
| chimp_overlap | 15 → 16 / 31 | 31.95 → 33.60 (+1.65) | 31 → 35 / 39 | 28.35 → 53.19 (+24.84) |

Real panels contained **18 obstruction frames / 20 affected animals**, **11 lighting frames / 16 animals**, and **17 overlap frames / 31 animals**. They were selected reviewed panels spanning seven recording components per difficulty, not a representative prevalence estimate. The difficulty review was an assistant visual assessment, not independent new expert annotation; some cases mix obstruction, truncation and other difficulties.

**Finding and decision.** Each intended model recovered a few more real affected animals at IoU 0.50. These are concrete targeted examples, not evidence that normal performance was preserved or all severe cases were fixed. Real overlap recovery at IoU 0.75 remained **4/31 → 4/31**. A reviewed ordinary example regressed **4/4 → 3/4** at IoU 0.50 and **2/4 → 1/4** at IoU 0.75.

Synthetic overlap showed a large whole-frame AP gain, but donor detections rose **2/39 → 33/39**. Donors accounted for 31 of the 35 net extra matched animals, while affected original hosts improved only **31/39 → 35/39**. This is a count decomposition, not a decomposition of AP. It is misleading to present the +24.84 synthetic AP points as a solved real overlap problem.

Use the real annotated examples as illustrations alongside counts and full-validation safeguards. Do not assign a frame-level FP count separately to every target and sum it repeatedly. Larger representative difficulty cohorts and a final untouched evaluation remain future evidence needs, rather than completed successes.

![Selected real examples with fixed display thresholds; illustrations rather than a representative sample](evidence/e25_visual_examples.png)

**Evidence:** [mobilenet_augmentation_comparison](../../notebooks/mobilenet_augmentation_comparison.ipynb); [e25_real_synthetic](evidence/e25_real_synthetic.csv); [e25_visual_examples](evidence/e25_visual_examples.png).

<a id="readme"></a>

## What to carry into the README

Use a few stages in the main narrative and keep the detailed experiment table linked as supporting evidence:

1. **Establish the detector bottleneck.** E04's 56.10% validation recall and the ground-truth-box tracking comparison motivated a detector/tracker reassessment. State the early split and cutoff.
2. **Choose a stronger supervised detector.** E05 favored RF-DETR Small; ByteTrack improved association with an FP/MOTA trade-off. E06/E07 demonstrated coverage gains from fuller training and higher resolution, with added FPs and runtime.
3. **Build a valid multi-source benchmark.** E08/E09 repaired task views and split provenance, reset the baseline where the old model had seen new validation frames, and exposed a source-specific fit gap. Treat this as a new benchmark stage.
4. **Reassess accuracy and efficiency.** E10/E12 quantified compute options. RF-DETR remained the AP leader; Faster R-CNN MobileNetV3-Large FPN became the efficient diagnostic and experimental path. State both facts.
5. **Diagnose and test the bottlenecks.** E13–E20 showed that candidate absence, score ordering and suppression are distinct. Soft-NMS improved AP but had cutoff-dependent FP costs; the frozen head, quality classification, balanced sampling and ranking loss did not establish reliable general improvements. Negative results helped reject simple fixes.
6. **Test a smaller training budget.** E21–E23 showed informative selection beat random at the same reduced budget, but missed the ChimpACT safeguard. Separate update savings from runtime instability.
7. **Test domain-specific robustness.** E24/E25 showed small, inspectable real-case gains and strong synthetic gains in some conditions, with overall and source trade-offs. Avoid claiming the deployed augmentation variant is a proven universal winner.

### Suggested result wording

“We evaluated interventions against the specific problem they targeted. Alongside AP50:95, we used operating recall, false positives, precision, association metrics, recording-level generalisation checks and measured compute cost. Improvements were conditional: higher resolution improved coverage with more false positives and latency; Soft-NMS improved AP but its low-cutoff recall gain added many unmatched detections. Informed sampling recovered much of the performance lost by reduced random sampling, while domain augmentation improved selected real difficult cases without a clear overall AP gain. These findings guided model and deployment choices rather than supporting a claim of continuous accuracy improvement.”

### Claims to avoid

- “All experiments improved the detector” or one continuous AP progression across changed datasets.
- “We solved overfitting” from a tiny AP change, AR gain or missing historical validation-loss curve.
- “Soft-NMS gives free recall” without its cutoff, FP/precision and latency evidence.
- “RF-DETR was worse than MobileNet” when the switch prioritized efficiency and investigation.
- “25% fewer draws saved 25% wall time” or cross-GPU augmentation hours prove a method is faster.
- “Augmentation improved overlap by 24.84 AP points” without identifying the synthetic panel, donor contribution and real overlap result.
- “No regression” or “equivalent performance” from a single seed or an interval that includes zero.

## Evidence gaps that matter for a final result

These are follow-up evidence priorities, not a request to rerun every experiment before documenting the project.

| Priority | Missing or limited evidence | Why it matters and a bounded next check |
| --- | --- | --- |
| High | Final deployed detector/postprocessor operating policy | Compare candidate final models at the deployment cutoff and matched FP budgets on a locked development pool. Include TP/FP/FN, precision, recall and same-machine latency; then evaluate the chosen policy on a reserved holdout. |
| High | Soft-NMS with final augmentation model on complete validation | E14's full result belongs to control weights; E20's later replay is sampled ranking data. Reuse cached candidates where available, measure FP/recall and runtime, and do not transfer the control's AP gain automatically. |
| High | FP categories and tracking effects | Visually review a recording-stratified sample of extra unmatched predictions: duplicate chimps, background and localization errors. Quantify downstream false tracks and ID errors at fixed tracker settings. The current FP totals do not identify those categories. |
| High | Representative real difficulty cohorts | The selected real panels show mechanisms, not difficulty prevalence. Build a fixed reviewed validation inventory, include ordinary cases and source/recording denominators, and keep any genuinely independent final set untouched. |
| Medium | AP uncertainty and repeat-training variability | Paired recording-bootstrap recall is available for augmentation; a completed AP bootstrap and multiple independent training seeds are not. These would help assess small changes. Do not label current 0.03–0.07 AP gains significant. |
| Medium | Controlled runtime comparison | Normalize hardware, precision, image size, batch and warm-up. Record training, validation, selection and preparation separately. The budget anomaly and cross-GPU augmentation logs do not support a clean total-time ranking. |
| Historical boundary | E04 AP and original epoch-wise validation loss | They were not saved. Clearly report the metrics that exist. Re-evaluating a saved checkpoint can add present-day AP, but cannot reconstruct historical per-epoch validation loss or turn it into a pre-existing baseline. |

## A compact template for each README experiment

**Problem and hypothesis:** what failure or cost was targeted? **Change and controls:** what changed, and what initialization/data/selection policy stayed shared? **Primary metric and population:** AP, operating recall, association or time, with source and frame/recording counts. **Safeguards:** FP/precision, ordinary cases, source trade-offs, memory and latency as appropriate. **Measured result:** before → after and the correct unit. **Decision:** accept, retain as conditional option, reject, or investigate further. **Limit:** single seed, historical comparator, selected cases, incomplete labels or changed protocol where it affects interpretation. **Evidence:** notebook section and saved report.

## Source and calculation notes

The companion `source_manifest.json` records original paths and SHA-256 hashes. Small primary reports are copied into `evidence/` so the key tables remain inspectable if ignored working caches are absent. The complete current saved-output extraction is `notebook_evidence.json`; compact baseline/external excerpts are in `evidence/saved_output_excerpts.json`. All 14 reviewed notebook hashes matched the prior journey audit at review time; this review adds metric selection and trade-off analysis rather than treating old narrative conclusions as new measurements.

New calculations are restricted to arithmetic on saved evidence: throughput/time ratios, source sums, AP deltas, the Soft-NMS plot, and augmentation fixed-cutoff aggregation. For the last, the source was `notebooks/work2/aug_compare/9bb01cde4d41/frame_detection_counts.csv`, filtered to `target=all` exactly once per method/sample ID; sums use `hit50`, `hit75` and `unmatched_predictions`. The original large cache is not duplicated. The derived CSV and its recipe are retained. No new bootstrap, training or detector forward pass was run for this review.

Small numerical discrepancies across older reports reflect their evaluators and matching implementations. For example, the historical PanAf control count is 17,653 TPs in the external/Soft-NMS report and 17,652 in the augmentation cache. Keep each comparison within its own evaluator instead of mixing its counts. The same care applies to standalone versus later seven-recipe RF-DETR AP.

### Evidence index

| Evidence | Original project path | Retained report |
| --- | --- | --- |
| e05_tracking | `notebooks/work/chimp_detector_tracker_comparison_artifacts/pilot_10ep/metrics/validation_nine_combinations.csv` | [Open evidence](evidence/e05_tracking.csv) |
| e06_full_training | `notebooks/work/chimp_rfdetr_tuning_artifacts/full_baseline_v1/metrics/full_validation_detector_comparison.csv` | [Open evidence](evidence/e06_full_training.csv) |
| e07_resolution | `notebooks/work/chimp_rfdetr_tuning_artifacts/resolution640_v1/metrics/resolution_comparison.csv` | [Open evidence](evidence/e07_resolution.csv) |
| e08_v3_dataset | `data/chimp_merge_v3/PROTOCOL.md` | [Open evidence](evidence/e08_v3_dataset.md) |
| e08_merge_design | `docs/primate_merge_design/source_design.md` | [Open evidence](evidence/e08_merge_design.md) |
| e09_merged_rf | `notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/metrics/validation_detectors.csv` | [Open evidence](evidence/e09_merged_rf.csv) |
| e09_rf_gap | `notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/fit_gap/0bc45b1a73015ece/gaps.csv` | [Open evidence](evidence/e09_rf_gap.csv) |
| e10_batch_probe | `notebooks/work/chimp_rfdetr_merged_training_artifacts/local_batch_probe_v2/report.json` | [Open evidence](evidence/e10_batch_probe.json) |
| e10_freezing | `notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1/diagnostics/freeze_speed/1606b91073d99efb/trial_summary.csv` | [Open evidence](evidence/e10_freezing.csv) |
| e10_cloud_projection | `notebooks/work/chimp_rfdetr_merged_training_artifacts/runpod_downloads/local_vs_runpod_estimate.json` | [Open evidence](evidence/e10_cloud_projection.json) |
| e10_cloud_verification | `notebooks/work/chimp_rfdetr_merged_training_artifacts/runpod_downloads/smoke_speed_backup_verification.json` | [Open evidence](evidence/e10_cloud_verification.json) |
| e11_context_crop | `notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_contextcrop20_v1/metrics/validation_detectors.csv` | [Open evidence](evidence/e11_context_crop.csv) |
| e12_seven_detectors | `notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/comparison.csv` | [Open evidence](evidence/e12_seven_detectors.csv) |
| e12_operating_points | `notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/operating_points.csv` | [Open evidence](evidence/e12_operating_points.csv) |
| e14_e15_full_validation | `notebooks/work/detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/evaluation/full_validation_e116f4838cc9/comparison.csv` | [Open evidence](evidence/e14_e15_full_validation.csv) |
| e14_confidence_sweep | `notebooks/work/detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/evaluation/full_validation_e116f4838cc9/confidence_sweep_by_source.csv` | [Open evidence](evidence/e14_confidence_sweep.csv) |
| e15_matched_fp | `notebooks/work/detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/evaluation/full_validation_e116f4838cc9/matched_FP_operating_points.csv` | [Open evidence](evidence/e15_matched_fp.csv) |
| e15_head_latency | `notebooks/work/detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/latency/c5f2fb6f6ea2/summary.csv` | [Open evidence](evidence/e15_head_latency.csv) |
| e12_control_provenance | `notebooks/work/detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/provenance.json` | [Open evidence](evidence/e12_control_provenance.json) |
| e16_quality_ce | `notebooks/work/mobilenet_boxquality_artifacts/quality_loss_epoch0_seed42_v1/runs/850a0270ef9e423c/ranking_investigation/615f6ba6f2b45424/full_validation_AP.csv` | [Open evidence](evidence/e16_quality_ce.csv) |
| e17_recording_gaps | `notebooks/work/mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1/recording_gap_check/21a6694df68454a3/gaps.csv` | [Open evidence](evidence/e17_recording_gaps.csv) |
| e18_sampling_oracle | `notebooks/work/mobilenet_experiment_sampling_artifacts/recording_balance_seed42_v1/pilot/runs/9aff61c73fec5e73/sampling_postmortem/9db552e55f40b1eb/oracle_nms_summary.csv` | [Open evidence](evidence/e18_sampling_oracle.csv) |
| e19_ranking | `notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/full_validation/comparison.csv` | [Open evidence](evidence/e19_ranking.csv) |
| e20_postprocessing_replay | `notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/ranking_pipeline_audit/3cd4f3993d6172ea/postprocessing_replay.csv` | [Open evidence](evidence/e20_postprocessing_replay.csv) |
| e20_condition_metrics | `notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/condition_comparison/c3109afc1744eff9/metrics.csv` | [Open evidence](evidence/e20_condition_metrics.csv) |
| e20_matching_sensitivity | `notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/condition_comparison/c3109afc1744eff9/matching_sensitivity.csv` | [Open evidence](evidence/e20_matching_sensitivity.csv) |
| e21_inventory_decision | `notebooks/video_pipeline/mobilenet_redundancy_decision.json` | [Open evidence](evidence/e21_inventory_decision.json) |
| e22_budget_accuracy | `notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/reports/completed_budget_analysis/3cbde4459ef7a6fb/selected_checkpoint_metrics.csv` | [Open evidence](evidence/e22_budget_accuracy.csv) |
| e22_budget_exposure | `notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/reports/completed_budget_analysis/3cbde4459ef7a6fb/exposure_summary.csv` | [Open evidence](evidence/e22_budget_exposure.csv) |
| e23_budget_runtime | `notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/reports/completed_budget_analysis/3cbde4459ef7a6fb/actual_runtime.csv` | [Open evidence](evidence/e23_budget_runtime.csv) |
| e23_timing_diagnosis | `notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/reports/timing_diagnosis/b97e259785dd83c7/conclusions.json` | [Open evidence](evidence/e23_timing_diagnosis.json) |
| e24_augmentation_ap | `notebooks/work2/aug_compare/9bb01cde4d41/overall_metrics.csv` | [Open evidence](evidence/e24_augmentation_ap.csv) |
| e24_run_audit | `notebooks/work2/aug_compare/9bb01cde4d41/run_audit.csv` | [Open evidence](evidence/e24_run_audit.csv) |
| e24_actual_augmentation | `notebooks/work2/aug_compare/9bb01cde4d41/augmentation_exposure.csv` | [Open evidence](evidence/e24_actual_augmentation.csv) |
| e24_lighting_proxy | `notebooks/work2/aug_compare/9bb01cde4d41/lighting_proxy_metrics.csv` | [Open evidence](evidence/e24_lighting_proxy.csv) |
| e24_recall_uncertainty | `notebooks/work2/aug_compare/9bb01cde4d41/target_recall.csv` | [Open evidence](evidence/e24_recall_uncertainty.csv) |
| e24_training_times | `notebooks/work2/aug_compare/9bb01cde4d41/timing.csv` | [Open evidence](evidence/e24_training_times.csv) |
| e24_derived_counts | `docs/detector_metrics_review/augmentation_operating_points.csv` | [Open evidence](evidence/e24_derived_counts.csv) |
| e25_real_synthetic | `notebooks/work2/aug_test/aba6c64a63/requested_table.csv` | [Open evidence](evidence/e25_real_synthetic.csv) |
| e25_visual_examples | `notebooks/work2/aug_test/aba6c64a63/documentation/compact_real_case_evidence.png` | [Open evidence](evidence/e25_visual_examples.png) |
