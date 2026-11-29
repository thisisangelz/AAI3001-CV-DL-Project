# Canopy — chimpanzee behaviour review from zoo video

AAI3001 Computer Vision and Deep Learning team project.

Canopy helps a reviewer locate chimpanzees in recorded zoo footage, follow anonymous tracks, inspect predicted behaviours and export summaries. We investigate three connected problems: missed or poorly fitted chimp boxes, unstable tracks, and behaviour recognition that changes substantially between recordings. The objective is to support video review; this research prototype is not an automated animal-welfare diagnosis.

The application accepts a video and independently selected detector and classifier. It displays frame-aligned boxes and track IDs, a behaviour timeline, per-track statistics and CSV exports. Our experiments compare quality with computation cost and examine vegetation, posts, overlapping animals and low light.

![Configured pipeline: video, detection, IoU tracking, individual chimp clips, classification, within-track smoothing and review dashboard](docs/readme_assets/pipeline.svg)

**Draft status, 29 November 2026:** content is being consolidated before repository reorganisation. `TODO_VERIFY` marks information still requiring confirmation. The live URL and model names are checked below; exact checkpoint hashes, local integration and contributor names still need consolidation. See [submission checks](docs/SUBMISSION_CHECKLIST.md).

## Contents

- [Access the application](#access-the-application)
- [System and model choices](#system-and-model-choices)
- [Data and evaluation integrity](#data-and-evaluation-integrity)
- [Detector development](#detector-development)
- [Classifier development](#classifier-development)
- [Local setup and usage](#local-setup-and-usage)
- [Repository and reproducibility](#repository-and-reproducibility)
- [Individual contributions](#individual-contributions)
- [Limitations and future work](#limitations-and-future-work)
- [Credits](#credits)

## Access the application

**[Open the Canopy cloud demo](https://yanggss-cvdl.hf.space/).** On 29 November 2026, read-only checks of its homepage, `/healthz` and `/api/config` returned HTTP 200. Its public configuration reports the model entries below as ready. This verifies web/configuration access, not a new inference or accuracy test. [Recorded check](docs/readme_support/cloud_status.json) · [hosting code](deployment/space/README.md).

Upload a short H.264 MP4, choose a detector and classifier, run analysis, inspect a track's boxes and timeline, then export the CSV. An absent box means no displayed detection on that frame. Track IDs are anonymous association segments, not verified individual chimp identities.

The optional built-in **annotation demo displays ground truth** from its known ChimpACT video, not model predictions. Uploaded videos use inference. [Local instructions](#local-setup-and-usage) and [verification status](docs/REPRODUCIBILITY.md#what-has-been-verified) distinguish application checks from measured accuracy.

## System and model choices

### How the application works

Canopy analyses uploaded videos to locate chimpanzees, associate detections across frames and predict behaviour for each tracked chimp. Users select the detector and behaviour classifier independently, allowing different model combinations to be explored through the same interface. Local and cloud use share the model lineup documented below.

```text
Upload video and select models
            ↓
Detect chimps and associate detections across frames
            ↓
Extract a short video crop for each tracked chimp
            ↓
Predict behaviour and smooth predictions over time
            ↓
Inspect video overlays, per-track summaries and exports
```

| Stage | Implemented behaviour |
| --- | --- |
| Video upload | The application checks the video and prepares browser-compatible playback where necessary. |
| Detection and tracking | The selected detector produces chimp bounding boxes. A shared IoU tracker associates detections across frames and assigns track IDs. Boxes come from frame-specific detections; missed detections are not filled with interpolated boxes. |
| Clip preparation | For each classified observation, the v3 pipeline extracts 16 frames over a 0.8-second window. One fixed square crop encloses the target chimp's tracked boxes across that window, with 15% padding per side, and is resized to 224 × 224. |
| Behaviour classification | The selected classifier produces probabilities for 16 behaviours. The highest-probability behaviour becomes the predicted label. The combined PriVi–VideoMAE option averages the two models' probabilities before smoothing. |
| Temporal smoothing | Probabilities from neighbouring observations of the same track are averaged before selecting the final label. Default `smoothing_seconds=8.4` uses approximately four seconds on either side. It can average across a short detection gap within that track. |
| Results and export | Users inspect bounding boxes and behaviour labels during playback, review per-track summaries, and export results as CSV or JSON. Behaviour durations are estimates derived from predictions. |

The configured full-video workflow detects, tracks and classifies on every frame without a sample cap. Processing runs as a background task with progress updates. Training/evaluation windows were spaced 0.4 seconds apart, so application cadence and predicted-track quality differ from the classifier's benchmark inputs.

Track IDs represent associations within the video, not verified biological identities or an exact count of unique animals. Detection failures and identity switches can affect classification crops, smoothing and summaries. The centred smoothing uses future observations, making this a recorded-video workflow rather than causal streaming; its accuracy trade-offs are reported in [classifier development](#classifier-development).

### Available models

The following lineup is used for both local and cloud operation. Display names follow the [recorded cloud configuration check](docs/readme_support/cloud_status.json).

| Task | Available models |
| --- | --- |
| Chimp detection | **Faster R-CNN Fast**, **Faster R-CNN MobileNet 2**, **YOLO26n** and **RF-DETR Small**. The team identifies MobileNet 2 as the appearance-plus-overlap augmentation variant. |
| Behaviour classification | Frozen **PriVi + logistic regression**; **fine-tuned VideoMAE-B**; an equal-weight average of **PriVi and VideoMAE-B** probabilities; and frozen **MobileNetV3-Large + logistic regression**. The MobileNet classifier and MobileNet detector are separate models. |
| Tracking | A shared **IoU tracker** across detector choices. ByteTrack and OC-SORT were evaluated in experiments but are not enabled by this application adapter. |

These alternatives expose different accuracy and computational trade-offs. Their measured results and the experiments informing their use are documented in [detector development](#detector-development) and [classifier development](#classifier-development). Availability in the application does not establish that a model won every benchmark.

**Model provenance:** Grounding DINO belongs to early exploration and is not deployed. MobileNet 2's augmentation lineage is team-confirmed; checkpoint hashes have not been independently verified. The Fast entry's exact mapping to the E04 checkpoint and the deployed RF-DETR training recipe still need recording. E04 remains the report's detector evaluation baseline regardless of dropdown naming.

### Application architecture

A browser interface built with HTML, CSS and JavaScript communicates with a FastAPI backend. The backend manages uploads, inference jobs, saved results and exports. Local execution and the Docker-based Hugging Face deployment use shared application code. See the [pipeline adapter](UI/model_adapter.py), [detector adapters](UI/detector_runtime.py), [classifier implementation](UI/v3_classifier.py) and [deployment instructions](deployment/space/README.md).

The current v3 classifier uses RGB video crops, without explicit pose, object-count or proximity features, joint group classification, or enforced grooming/being-groomed pairs. These are separate from the [historical exploration](docs/EXPLORATION_INDEX.md). Soft-NMS was evaluated experimentally but is not enabled in the inspected inference adapter.

## Data and evaluation integrity

| Data | Use and provenance |
| --- | --- |
| **ChimpACT** | Zoo footage with native boxes, tracks, keypoints and behaviour annotations. Main classifier source; also detector training/validation. Approximately every tenth source frame is labelled. |
| **Chimp-only PanAf500** | Additional detector footage with different recording conditions and denser native annotations. Frozen detector training applies a 0.4-second temporal gap; validation retains eligible native frames. Its behaviour labels do not supply invented ChimpACT social labels. |
| **ChimpBehave** | Native focal-animal labels do not establish complete-scene detector GT. Separate collaborator-reviewed exports, confirmed to cover every visible chimp, provided external detector evaluation. |

The [v3 builder/protocol](data/chimp_merge_v3/README.md) preserve source records, task eligibility, label masks and provenance. Known recording parents, exact duplicate hashes and reviewed camera/viewpoint relationships are grouped before splitting. The 70/15/15 target is **by component count**, not necessarily frame count. This controls known relationships; it does not certify unseen biological identities, sites or every re-encoded overlap.

- **Detector benchmark:** 20,326 frozen training frames; **22,044 validation frames: 1,900 ChimpACT / 20,144 PanAf**, containing 6,959 / 21,818 annotated animals. Source-macro AP gives sources equal weight. This historical detector pool has its own frozen export identity.
- **Classifier v3:** approved ChimpACT windows from its pinned v3 build. After the [single-label rule](docs/v3_single_label_rule.md), CV uses **39,395 windows / 19 train-validation recordings**; test reports use **7,067 windows / four separate recordings**. Native multilabel annotations remain preserved. The priority chooses a target for each animal/window, not a constraint pairing two animals' predictions.

An older RF-DETR model had seen 900 frames subsequently assigned to v3 validation, so the valid merged baseline used fresh generic initialization. Old classifier outputs affected by the raw-zero-based versus one-based action-ID error are excluded here; see [corrected-label boundaries](docs/PROJECT_EVIDENCE.md).

Training fits weights; validation/CV selects settings. Classifier test recordings remain outside fitting but were inspected in several development/reporting stages, including before the recording-CV reassessment: they are not a pristine one-shot final test. The **46,604 reviewed external detector frames** also informed later investigations after initial evaluation, so they are external development evidence, not an untouched final holdout. Adjacent frames do not replace independent recordings.

## Detector development

The [early joint feasibility work](docs/EXPLORATION_INDEX.md) already used detectors, including prompted Grounding DINO for chimps/enrichment objects, and contained pose-training code. **E04 starts the focused detector evaluation narrative; it is not claimed to be the first detector use or first-ever training.**

### Establishing the bottleneck and selecting a detector

E04 explored Faster R-CNN ResNet with IoU tracking. On 372 validation frames at confidence 0.85, precision was **48.81%**, recall **56.10%**, FP/frame **1.218**. Ground-truth-box versus predicted-box tracking identified an upstream detection limitation. Full AP50:95 was not saved for E04.

The next comparison tested whether stronger detectors/association helped. On the **same 579 validation frames**, confidence 0.50 and match IoU 0.50:

| Detector | AP50:95 | Operating recall | Precision | FP/frame |
| --- | ---: | ---: | ---: | ---: |
| Faster R-CNN ResNet | 28.52 | 71.20 | 38.56 | 2.865 |
| YOLO26m | 23.92 | 46.24 | 79.06 | 0.309 |
| RF-DETR Small | **54.94** | 68.26 | **87.09** | **0.256** |

RF-DETR was carried into focused training. ByteTrack improved association over IoU with this detector—ID switches **81 → 28**, IDF1 **55.52 → 58.88**—but tracked FPs increased **148 → 279** and MOTA fell **52.60 → 48.56**. This was a trade-off, not a universal tracker win. [Baseline](notebooks/chimp_detector_tracker_baseline.ipynb), [comparison](notebooks/chimp_detector_tracker_comparison.ipynb), [tracking evidence](docs/detector_metrics_review/evidence/e05_tracking.csv).

### RF-DETR coverage, data and cost

The full eligible ChimpACT pool improved matched-validation recall **63.29 → 68.95**, but AP50:95 only **44.82 → 45.11**, with FPs **374 → 436**. Resolution then tested whether more image detail helped geometry:

| Same 1,671 validation frames | AP50:95 | AP75 | Recall at 0.50 | FP | Mean call ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR 512 | 45.11 | 43.08 | 68.95 | 436 | 28.98 |
| RF-DETR 640 | **47.09** | **45.50** | **76.21** | 526 | 34.20 |

640 improved coverage/localization, with 90 extra FPs and about **18% more call time**. The fresh merged baseline established a new data protocol rather than extending that score curve. Targeted context crops changed merged macro AP **68.76 → 69.04**, but **ChimpACT lost 0.50 points while PanAf gained 1.05**: a conditional option. Batching probes helped throughput; freezing early blocks saved only about 2.8% per update without establishing final accuracy retention. [Tuning](notebooks/chimp_rfdetr_tuning.ipynb), [512/640 report](docs/detector_metrics_review/evidence/e07_resolution.csv), [merged/crop experiments](notebooks/chimp_rfdetr_merged_training.ipynb).

### Why investigate MobileNet when RF-DETR was more accurate?

A seven-recipe reassessment measured accuracy on v3 validation and common-machine FP32, batch-one latency:

| Selected benchmark reference | Macro AP50:95 | ChimpACT AP | PanAf AP | Median call ms |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n | 45.31 | 34.59 | 56.03 | 22.24 |
| Faster R-CNN MobileNetV3-Large FPN control | 46.11 | 38.55 | 53.66 | **20.07** |
| RF-DETR Nano | 66.86 | 64.31 | 69.42 | 24.69 |
| RF-DETR Small reference | **69.14** | **67.73** | **70.55** | 26.09 |

MobileNet became the efficient two-stage diagnostic/experimental path; RF-DETR remained the AP leader. Nano offered substantial extra accuracy for only about 4.62 ms more than MobileNet. These are **recipe comparisons**, with family-specific training and an existing RF-DETR crop/EMA reference, not architecture-only ablations or verified scores of live deployed assets. [Notebook](notebooks/detector_model_comparison.ipynb), [full results](docs/detector_metrics_review/evidence/e12_seven_detectors.csv), [achieved FP-budget points](docs/detector_metrics_review/evidence/e12_operating_points.csv).

### Diagnosing generalisation and suppression

Larger same-checkpoint samples supported a train/validation gap: mean-recording AP gaps **40.57 points on ChimpACT / 19.45 on PanAf**, using 512 frames per source/split and recording coverage. External pooled AP was **28.12** on 46,604 reviewed frames. These show generalisation difficulty, not proof that late epochs caused overfitting; the original epoch-wise validation loss was not saved. [External/gap notebook](notebooks/mobilenet_external_evaluation.ipynb).

Traces showed some accurate boxes existed before score filtering/NMS, while other animals lacked accurate candidates. NMS (non-maximum suppression) chooses among overlapping boxes. Linear Soft-NMS decays competitors' scores instead of deleting them, testing a rescue hypothesis **without retraining**:

| Full validation; same frozen weights | Hard NMS | Linear Soft-NMS |
| --- | ---: | ---: |
| Macro AP50:95 | 46.11 | **47.07** |
| ChimpACT recall: confidence 0.05, IoU 0.50 | 76.56 | **79.47** |
| ChimpACT precision at that cutoff | **52.85** | 33.50 |
| ChimpACT FP/frame at that cutoff | **2.502** | 5.777 |
| ChimpACT TP / FP: confidence 0.50 | 4,515 / 1,566 | 4,515 / 1,566 |

The **+0.97 AP-point** gain had a large low-confidence FP cost and no saved count improvement at confidence 0.50. Across sources at cutoff 0.05, 404 extra TPs came with **24,529 extra unmatched predictions**. This was not an unconditional deployment upgrade. [Full comparison](notebooks/detector_box_quality_head.ipynb), [sweep](docs/detector_metrics_review/evidence/e14_confidence_sweep.csv).

Related quality-head, quality-target and ranking experiments did not establish useful overall gains. Ranking retained native losses and added a small same-animal ordering penalty; AP changed only **+0.06 points**, without consistent ordering improvement in its sampled audit. Recording balancing worsened matched epoch-12 macro AP by **3.18 points**. These findings limited support for simply strengthening that loss or training longer; they did not disprove every loss/sampling strategy. [Ranking audit](notebooks/mobilenet_experiment_rankingloss.ipynb), [sampling investigation](notebooks/mobilenet_experiment_sampling.ipynb), [full E04–E25 history](docs/detector_metrics_review/detector_experiment_metrics_review.md).

### Can fewer presentations retain performance?

A training-only redundancy inventory motivated reduced-budget random/informed selection. The hypothesis was that informative selection would retain more performance than random selection at the same reduced update budget. All arms completed 25 epochs; full budget is a historical control. Scores use selected checkpoints on the same v3 validation pool. Work hours sum recorded training/validation, excluding pauses.

| Run | Optimizer updates | Macro AP50:95 | ChimpACT AP | Work hours |
| --- | ---: | ---: | ---: | ---: |
| Full control | 23,850 | **46.11** | **38.55** | 8.60 |
| Reduced random | 17,875 | 44.40 | 35.71 | **4.22** |
| Reduced informed | 17,875 | 45.76 | 37.58 | 8.48 |

Informed selection recovered **1.36 AP points versus random**, but missed the predeclared ChimpACT safeguard: its **0.97-point loss** exceeded the allowed 0.50. A broad slowdown affected training, validation and CPU scoring; selection cost only 9.54 seconds overall. Later matched probes gave about 0.372 seconds/update for both reduced arms. **25.1% fewer updates was demonstrated; comparable wall-time savings for the informed run was not.** [Experiment](notebooks/mobilenet_experiment_budget.ipynb), [scores](docs/detector_metrics_review/evidence/e22_budget_accuracy.csv), [timing diagnosis](docs/detector_metrics_review/evidence/e23_timing_diagnosis.json).

### Domain augmentation: targeted benefits without a general win

Three fresh-initialization runs kept the original sampler, native losses and 25-epoch budget, changing obstruction, lighting, or appearance-plus-chimp-paste augmentation. Cutouts came from reviewed training data. The hypothesis was improved real difficult-case performance without ordinary-case regression.

| Augmentation | Macro AP change | ChimpACT change | PanAf change | Intended real targets detected: control → variant |
| --- | ---: | ---: | ---: | --- |
| Obstruction | −0.49 pp | −0.47 pp | −0.51 pp | 7 → 9 / 20 |
| Lighting | +0.03 pp | −0.36 pp | +0.43 pp | 7 → 9 / 16 |
| Overlap + appearance | +0.07 pp | +0.58 pp | −0.43 pp | 15 → 16 / 31 |

Full-validation AP50:95 changes are relative to the control above. Target counts use **selected real panels**, respectively 18 / 11 / 17 frames, confidence ≥0.50 and one-to-one IoU ≥0.50. These small panels illustrate targeted effects, not representative effect sizes or established overall improvements. Synthetic overlap gains were largely donor recovery: pasted chimps **2/39 → 33/39**, affected original chimps only **31/39 → 35/39**. Real overlap recovery at IoU 0.75 stayed **4/31 → 4/31**.

![Selected real validation examples: paired control and augmentation predictions against the same target ground truth, with two gains and an overlap/log regression](docs/readme_assets/augmentation_real_cases.png)

*Same frame/crop within each column, unchanged exposure. Orange: target GT; dashed green: qualifying prediction; grey: retained box below confidence 0.50, not a counted detection. Scores/IoUs are labelled. Matching uses all native GT, although only the focus target is drawn. Outcome-selected illustrations include confounds—post plus frame edge; overlap plus log—and do not estimate frequency.* [Comparison notebook](notebooks/mobilenet_augmentation_comparison.ipynb), [full-validation AP](docs/detector_metrics_review/evidence/e24_augmentation_ap.csv), [real/synthetic counts](docs/detector_metrics_review/evidence/e25_real_synthetic.csv).

**Deployment role:** the team confirms this overlap/appearance variant is live MobileNet 2. A retrospective rationale for keeping it available is its zoo-like ChimpACT point gain at MobileNet's practical cost. That does not establish a universal winner: PanAf regressed, overall AP was approximately unchanged and RF-DETR remains the stronger AP reference.

## Classifier development

### From feasibility to one behaviour per chimp

Joint feasibility work explored whole-video predictions, pose/object fusion and inferred social context. Later experiments used individual RGB clips, testing heads, layers and local-plus-global visual context. Early count/proximity features and later full-scene visual features revisited context differently; neither is a current classifier input. Without valid comparative evidence, earlier approaches are **not carried forward**, not experimentally disproven.

The first per-chimp/original attention outputs have corrected-label notices and are excluded. The [corrected attention rerun](notebooks/privi_baseline_attentive_head_v2.ipynb) did not establish a reliable overall attentive-head advantage on its fast, 23-class multilabel subset. Current classification instead uses 16 single-label behaviours and a defined track-union crop: its F1 is not directly comparable to early AP. [Classifier history/evidence boundaries](docs/PROJECT_EVIDENCE.md#classifier-history-and-result-boundaries).

### Recording-based selection, fine-tuning and combination

A backbone is the pretrained feature extractor; frozen means its weights stay unchanged while a small classifier head is fitted. Eight frozen backbones with logistic-regression/MLP heads were compared. A three-recording validation ranking did not hold on test, motivating **four recording folds repeated over three partitions**. Out-of-fold predictions exclude that recording from fitting. Macro-F1 weights each behaviour equally rather than letting frequent resting examples dominate.

| Matched question/population | Control | Experiment | Finding and decision |
| --- | --- | --- | --- |
| Eight frozen backbones; 19-recording, three-partition CV | PriVi/logreg: **24.9 macro-F1**, recording-bootstrap 95% interval [17.0, 29.3] | Best alternatives ranged from 14.8 to 20.4 | Highest point estimate; paired advantage over MViT-v2-S remained uncertain. Retain a simple pooled-feature head. |
| VideoMAE tuning; partition 1, four held-out folds | Frozen VideoMAE: **19.3** | Fine-tuned: **24.0** | **+4.7 pp**, interval [+2.1, +8.0]. Improves its own backbone, not established superiority to matched PriVi (**25.5**). |
| Equal probability averaging; same partition 1 | PriVi: **25.5** | PriVi + fine-tuned VideoMAE: **26.7** | **+1.2 pp**, interval [−0.8, +4.0]. Offer the combination; retain PriVi as the source-configured default. |

24.9 averages three partitions; 25.5 is the matched partition-1 result. Settings were selected using CV, so these are development estimates. [CV](notebooks/classifier_v3_phase_a_cv_recordings.ipynb), [fine-tuning comparison](notebooks/classifier_v3_phase_a2_finetune_test.ipynb), [final test](notebooks/classifier_v3_final_test.ipynb), [detailed report](docs/CLASSIFIER_V3.md).

### Smoother labels are not necessarily more accurate

Smoothing addressed flicker. The combination's development-CV macro-F1 rose **26.7 → 28.7** at its selected 21-sample window, with switches **25.29 → 3.15 per chimp-minute**. A common nominal 8.4-second setting was then reported on the four test recordings:

| Final model; 7,067 test windows | Macro-F1 none | Macro-F1 smoothed | Switches/chimp-minute, before → after |
| --- | ---: | ---: | ---: |
| PriVi/logreg | **15.7** | 12.8 | 29.35 → 3.75 |
| Fine-tuned VideoMAE-B | **18.3** | 15.2 | 21.74 → 2.82 |
| Equal-weight combination | **18.1** | 15.8 | 21.56 → 2.50 |

Flicker fell, but the development macro-F1 benefit did **not** transfer to these test models. PriVi's behaviour macro AP rose **20.5 → 28.0** while macro-F1 fell: ranking AP cannot replace the chosen-label metric. The app still applies smoothing; this README does not change it or present unsmoothed scores as postprocessed accuracy.

These component results use annotated crops/tracks at 0.4-second cadence; the app uses predicted tracks and every-frame anchors. This is **not measured end-to-end application F1**. Test intervals resample 128 chimp-tracks in four recordings, not training runs. Smoothing was selected on existing CV predictions, not nested evaluation. [Smoothing development](notebooks/classifier_v3_temporal_smoothing.ipynb), [smoothed test](notebooks/classifier_v3_final_test_smoothed.ipynb), [runtime](UI/v3_classifier.py).

## Local setup and usage

Use **Python 3.12** and a fresh environment; existing virtual environments are machine-specific. These are intended instructions, **not a verified clean install/full inference on this checkout**:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r UI/requirements.txt
python -B UI/app.py
```

The CUDA command targets compatible NVIDIA systems; choose the CPU wheel index for CPU-only use. Optional comparison detectors need their additional packages from [requirements-detector-model-comparison.txt](requirements-detector-model-comparison.txt). See [reproduction instructions](docs/REPRODUCIBILITY.md) for platform and verification boundaries.

Open **http://127.0.0.1:8000**, upload a short MP4, select ready models and run analysis. No Node/npm build is needed. Readiness checks establish file presence, not complete compatibility/inference. Generated uploads/results go under `UI/runtime/`.

Obtain authorised weights from **`TODO_VERIFY_ASSET_DOWNLOAD_LOCATION`**, then place them as the local registry expects:

| Asset | Path from repository root |
| --- | --- |
| Pose-trained integration detector | `data/chimpact_pose_stage1_augmented.pth` |
| Prepared PriVi backbone | `notebooks/work/shared_privi/privi_original_with_epoch.pth` |
| Final PriVi head | `notebooks/work/v3_final_models/privi_logreg.pt` |
| Optional fine-tuned VideoMAE-B | `notebooks/work/v3_final_models/videomae_b_finetuned_all.pt` |
| Optional MobileNet behaviour head | `notebooks/work/v3_final_models/mobilenet_v3_large_logreg.pt` |

**`TODO_VERIFY_LOCAL_INFERENCE_HELPER`:** the adapter imports `notebooks/predict_privi_raw_video.py`, absent from this checkout. Cloud staging retrieves it from a pinned historical commit. Restore/update the local dependency and test it during consolidation. Required detector/final-head assets are also missing here. [Verification status](docs/REPRODUCIBILITY.md#what-has-been-verified) records actual checks rather than assuming a successful inference run.

Cloud assets use different filenames in the [cloud registry](deployment/space/models.json). Large weights, source videos and caches are not included in Git; some pretrained configuration/weights download on first use.

## Repository and reproducibility

```text
UI/                         Dashboard, registries and inference adapters
deployment/space/           Docker staging, Hub assets and hosting
data/chimp_merge_v3/        Task-aware builder, split policy and provenance
notebooks/exploration/     Early joint feasibility work
notebooks/                 Focused detector/classifier experiment notebooks
notebooks/video_pipeline/  Reusable data, model, audit and evaluation helpers
docs/                      Reports, protocols, evidence and usage guides
tests/                     Data/pipeline/experiment contract checks
tools/                     Analysis, verification and notebook-generation tools
```

- [Evaluation and retraining](docs/REPRODUCIBILITY.md): prerequisites, entry points, recovery and protocol boundaries.
- [Project evidence and classifier history](docs/PROJECT_EVIDENCE.md): claims, sources and obsolete-output notices.
- [Early exploration index](docs/EXPLORATION_INDEX.md): joint feasibility, implementation/evaluation status and LFS pointers.
- [Full detector review, E04–E25](docs/detector_metrics_review/detector_experiment_metrics_review.md): metrics, trade-offs and negative results.
- [Dataset protocol](data/chimp_merge_v3/README.md), [label rule](docs/v3_single_label_rule.md), [classifier results](docs/CLASSIFIER_V3.md), [UI guide](UI/README.md), [cloud guide](deployment/space/README.md).

**Metrics:** AP50:95 averages box AP at IoU thresholds 0.50–0.95; AP50/AP75 use one threshold. IoU measures overlap. Operating recall needs a score cutoff and match IoU; AR100 averages recall over IoUs with a detection limit. FP/frame counts unmatched predictions under that evaluator, not necessarily human-confirmed background alarms if labels are incomplete. Behaviour macro AP ranks classes, not boxes; macro-F1 balances class-wise precision/recall. AP/F1/precision/recall tables use **0–100**; confidence/IoU cutoffs use **0–1**. **pp = percentage points**, with deltas from unrounded values. Different data, tasks, panels and hardware are not one cumulative improvement curve.

Training scripts, completed evaluations and deployed functionality are recorded separately. A script is not a completed run, an inventory is not accuracy, and upload/export success is an integration check. Supporting documents track exact evidence and unresolved items before final path cleanup.

## Individual contributions

Names/responsibility boundaries are **`TODO_VERIFY_WITH_TEAM`**. This describes deliverables without inferring ownership from commit or line counts.

| Work package | Substantial deliverables | Member(s) |
| --- | --- | --- |
| Early feasibility | Data/model loading, prompted detection, pose/object/social-feature exploration, initial inference/statistics | Joint; confirm contributors |
| Detector | E04 evaluation, detector/tracker comparisons, RF-DETR/MobileNet experiments, diagnostics, budget/augmentation analysis and annotated evidence | TODO_VERIFY name(s) |
| Classifier | Corrected-label comparisons, heads/layers/context, single-label task, backbone CV, fine-tuning, combination and smoothing | TODO_VERIFY name(s) |
| Dataset/annotation | Source audit, recording/viewpoint review, splits/builds, label-quality investigation and manual external annotation/verification | TODO_VERIFY name(s)/scope |
| Application/deployment | Dashboard, exports, adapters, assets, local/cloud integration and demonstration | TODO_VERIFY name(s) |

Our contributions are project-specific preparation, experiments, diagnostics, integration and evaluation. Pretrained models and source annotations are reused foundations credited below.

## Limitations and future work

| Observed bottleneck | Justified next step; not completed here |
| --- | --- |
| Missing accurate candidates, ordering mistakes and crowded suppression coexist | Test candidate/refinement robustness separately from ranking; assess any Soft-NMS policy at matched FP budgets, latency and downstream false tracks. |
| Selected augmentation gains did not establish overall robustness | Use a larger fixed real-difficulty cohort with ordinary-case safeguards and new recordings; separate donor recognition from host recovery. |
| Smoothing reduced flicker but hurt main-model test F1 | Evaluate shorter/adaptive or causal smoothing on development data, including short-action recall and gap/ID sensitivity; do not tune on the displayed test. |
| Strong recording effects and rare behaviours | Keep recording-based evaluation and per-class support; obtain an independently collected holdout before stronger generalisation claims. |
| Expensive every-frame inference and variable historical runtime | Benchmark cadence/batching with controlled hardware and end-to-end quality; reduced-update sampling remains a partial result. |
| Single in-process queue; potentially ephemeral cloud storage | Durable jobs, persistent storage and access controls are needed for a larger shared service. Model adapters are an extension point, not demonstrated multi-user scalability. |

Detector misses, fragmentation and identity swaps propagate into clips and behaviour summaries. Outputs do not establish biological identity, welfare state or verified interaction partners. Predicted labels and estimated durations require human review.

## Credits

Foundations include [PriVi](https://github.com/ecker-lab/privi), [V-JEPA](https://github.com/facebookresearch/jepa), [VideoMAE](https://github.com/MCG-NJU/VideoMAE), [TorchVision](https://github.com/pytorch/vision), [RF-DETR](https://github.com/roboflow/rf-detr), [Ultralytics](https://github.com/ultralytics/ultralytics) and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), plus the tracking/evaluation libraries recorded with experiments. ChimpACT, PanAf500 and ChimpBehave retain source attribution/terms; see [dataset provenance](docs/primate_merge_design/README.md).

`TODO_VERIFY` final bibliography, data/weight access links and project licence before publication. Credentials belong in environment/hosting secrets, never committed cells or this README.
