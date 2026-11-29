# Canopy — chimpanzee behaviour review from zoo video

AAI3001 Computer Vision and Deep Learning team project.

**Problem statement.** Zoo keepers need a consistent way to observe chimpanzee
behaviour over time. Periodic observations give brief snapshots, and manually
following each animal through recorded footage takes time. This makes it hard to
summarise how each chimp spends its time and spot changes worth investigating.

**Proposed solution.** Canopy detects and tracks chimps in recorded video,
predicts their behaviours, and presents timelines and per-track activity
summaries for keeper review. The original proposal also explored using sustained
changes in activity to inform enrichment decisions.
[See how the application works](#21-how-the-application-works).

![Configured pipeline: video, detection, IoU tracking, individual chimp clips, classification, within-track smoothing and review dashboard](docs/readme_assets/pipeline.svg)

**Draft status, 29 November 2026:** content is being consolidated before repository reorganisation. `TODO_VERIFY` marks information still requiring confirmation. The live URL and model names are checked below; exact checkpoint hashes, local integration and contributor names still need consolidation. Outstanding setup, asset, checkpoint-identity and contributor checks are stated in this README.

## Contents

- [1. Access the application](#1-access-the-application)
  - [1.1 Try a video analysis](#11-try-a-video-analysis)
  - [1.2 Read the results](#12-read-the-results)
- [2. System and model choices](#2-system-and-model-choices)
  - [2.1 How the application works](#21-how-the-application-works)
  - [2.2 Available models](#22-available-models)
  - [2.3 Application architecture](#23-application-architecture)
- [3. Data and evaluation integrity](#3-data-and-evaluation-integrity)
  - [3.1 Sources and what we received](#31-sources-and-what-we-received)
  - [3.2 How much usable data is there?](#32-how-much-usable-data-is-there)
  - [3.3 How we prepared and used each source](#33-how-we-prepared-and-used-each-source)
  - [3.4 ChimpBehave annotation review in Label Studio](#34-chimpbehave-annotation-review-in-label-studio)
  - [3.5 Cleanlab label-quality audit](#35-cleanlab-label-quality-audit)
  - [3.6 Splits, leakage precautions and evaluation roles](#36-splits-leakage-precautions-and-evaluation-roles)
- [4. Detector development](#4-detector-development)
  - [4.1 Establishing a baseline: can a trained detector support the pipeline?](#41-establishing-a-baseline-can-a-trained-detector-support-the-pipeline)
  - [4.2 Model selection: which detector works best with our trackers?](#42-model-selection-which-detector-works-best-with-our-trackers)
  - [4.3 Which difficult cases motivated further RF-DETR experiments?](#43-which-difficult-cases-motivated-further-rf-detr-experiments)
  - [4.4 RF-DETR: can more detail and targeted context justify their cost?](#44-rf-detr-can-more-detail-and-targeted-context-justify-their-cost)
  - [4.5 Reassessment: which detector is suitable for continued development?](#45-reassessment-which-detector-is-suitable-for-continued-development)
  - [4.6 Why can a high-confidence box be worse than a low-confidence box?](#46-why-can-a-high-confidence-box-be-worse-than-a-low-confidence-box)
  - [4.7 Can better box selection prioritise accurate detections?](#47-can-better-box-selection-prioritise-accurate-detections)
  - [4.8 Can informative frames preserve performance with less training?](#48-can-informative-frames-preserve-performance-with-less-training)
  - [4.9 Can domain-specific augmentation help difficult zoo scenes?](#49-can-domain-specific-augmentation-help-difficult-zoo-scenes)
  - [4.10 In the app: which detectors and why](#410-in-the-app-which-detectors-and-why)
  - [4.11 Extensions and future work](#411-extensions-and-future-work)
- [5. Classifier development](#5-classifier-development)
  - [5.1 Early exploration: input, layer and head](#51-early-exploration-input-layer-and-head)
  - [5.2 Classifier v3: one behaviour per 0.8-second clip](#52-classifier-v3-one-behaviour-per-08-second-clip)
  - [5.3 Choosing a backbone: three validation recordings were not enough](#53-choosing-a-backbone-three-validation-recordings-were-not-enough)
  - [5.4 Heads and time order: a linear head is enough](#54-heads-and-time-order-a-linear-head-is-enough)
  - [5.5 Fine-tuning and combining models](#55-fine-tuning-and-combining-models)
  - [5.6 Per behaviour: whole-body easy, hands and objects hard](#56-per-behaviour-whole-body-easy-hands-and-objects-hard)
  - [5.7 The test recordings](#57-the-test-recordings)
  - [5.8 Smoothing: steadier labels, lower test accuracy](#58-smoothing-steadier-labels-lower-test-accuracy)
  - [5.9 In the app: which classifiers and why](#59-in-the-app-which-classifiers-and-why)
  - [5.10 Extensions and future work](#510-extensions-and-future-work)
- [6. Local setup and usage](#6-local-setup-and-usage)
- [7. Repository and reproducibility](#7-repository-and-reproducibility)
- [8. Limitations and future work](#8-limitations-and-future-work)
- [9. Credits](#9-credits)

## 1. Access the application

**[Open the Canopy cloud demo](https://yanggss-cvdl.hf.space/)** · [Download the sample MP4](https://github.com/thisisangelz/AAI3001-CV-DL-Project/raw/refs/heads/main/data/external_videos/my_chimp_video.mp4)

### 1.1 Try a video analysis

1. Download the sample MP4 from the repository. The source clip is about 68 seconds long. For a quicker first run, trim a copy to 5–10 seconds around the chimps visible at 00:13.
2. Open Canopy, click **Upload video**, and select your clip.
3. Choose **Faster R-CNN ResNet-50 FPN (initial baseline)** as the detector and **Classifier v3 · PriVi + logistic regression** as the classifier, then click **Run analysis**. This pair demonstrates the project's initial detector and its primate-video behaviour classifier. You can change either model and rerun the same clip to compare results.
4. Play or scrub the video, or click a marker in the **Activity timeline** to jump to its source frame. Use **Export CSV** to download the behaviour summary.

![Canopy video workspace with model selectors, chimp detection boxes, and predicted behaviours](docs/readme_assets/demo/canopy-video-analysis.jpg)

*The sample video in Canopy on Hugging Face at 00:13. The selected detector and classifier are above the player, and the current frame's predictions appear beside it.*

### 1.2 Read the results

- **Boxes and track IDs.** A box marks a chimp detection in that frame. Track IDs follow detections within the clip and can change after a tracking break. A missing box indicates that the app has no detection to display at that frame.
- **Behaviour labels and timeline.** Labels are model predictions for each tracked chimp. The timeline shows when those predictions were recorded. Gaps are unobserved.
- **CSV summary.** Each row summarises one behaviour for one track and records the model choices, observation count and estimated duration in seconds.

![Canopy behaviour insights for Chimp K, including the timeline, track summary, and Export CSV button](docs/readme_assets/demo/canopy-behaviour-insights.jpg)

*The same run filtered to Chimp K. The timeline and track summary show the predicted behaviours and their estimated durations.*

A keeper reviewing a long recording could jump to predicted grooming or feeding events, check the footage, and use the CSV to support observation notes.

**Explore demo** opens the optional ChimpACT ground-truth preview when its source files are available. Upload the sample MP4 to try model inference. See [local setup and usage](#6-local-setup-and-usage) for the local workflow.

<details>
<summary>Demo access checks</summary>

On 29 November 2026, read-only checks of the cloud homepage, `/healthz` and `/api/config` returned HTTP 200. The check covered interface access and model configuration. [Recorded check](docs/readme_support/cloud_status.json).

</details>

[↑ Back to contents](#contents)

## 2. System and model choices

### 2.1 How the application works

Canopy analyses uploaded videos to locate chimpanzees, associate detections across frames and predict behaviour for each tracked chimp. Users select the detector and behaviour classifier independently, allowing different model combinations to be explored through the same interface. Local and cloud use share the model lineup documented below.

<details>
<summary>Processing settings and tracking limitations</summary>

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

Track IDs represent associations within the video, not verified biological identities or an exact count of unique animals. Detection failures and identity switches can affect classification crops, smoothing and summaries. The centred smoothing uses future observations, making this a recorded-video workflow rather than causal streaming; its accuracy trade-offs are reported in [classifier development](#5-classifier-development).

</details>

Track IDs are anonymous associations, and centred smoothing uses future observations. This is a recorded-video review workflow; detector/tracker errors can affect its summaries.

### 2.2 Available models

The following lineup is used for both local and cloud operation. Display names follow the [recorded cloud configuration check](docs/readme_support/cloud_status.json).

| Task | Available models |
| --- | --- |
| Chimp detection | **Faster R-CNN Fast**, **Faster R-CNN MobileNet 2**, **YOLO26n** and **RF-DETR Small**. The team identifies MobileNet 2 as the appearance-plus-overlap augmentation variant. |
| Behaviour classification | Frozen **PriVi + logistic regression**; **fine-tuned VideoMAE-B**; an equal-weight average of **PriVi and VideoMAE-B** probabilities; and frozen **MobileNetV3-Large + logistic regression**. The MobileNet classifier and MobileNet detector are separate models. |
| Tracking | A shared **IoU tracker** across detector choices. ByteTrack and OC-SORT were evaluated in experiments but are not enabled by this application adapter. |

These alternatives expose different accuracy and computational trade-offs. Their measured results and the experiments informing their use are documented in [detector development](#4-detector-development) and [classifier development](#5-classifier-development). Availability in the application does not establish that a model won every benchmark.

The MobileNet augmentation lineage is team-confirmed; exact deployed checkpoint hashes and some model mappings still need verification.

<details>
<summary>Model lineage and checkpoint checks</summary>

**Model provenance:** Grounding DINO belongs to early exploration and is not deployed. MobileNet 2's augmentation lineage is team-confirmed; checkpoint hashes have not been independently verified. The Fast entry's exact mapping to the E04 checkpoint and the deployed RF-DETR training recipe still need recording. E04 remains the report's detector evaluation baseline regardless of dropdown naming.

</details>

### 2.3 Application architecture

A browser interface built with HTML, CSS and JavaScript communicates with a FastAPI backend. The backend manages uploads, inference jobs, saved results and exports. Local execution and the Docker-based Hugging Face deployment use shared application code. See the [pipeline adapter](UI/model_adapter.py), [detector adapters](UI/detector_runtime.py), [classifier implementation](UI/v3_classifier.py) and the deployment package under `deployment/space/`.

The current v3 classifier uses RGB video crops, without explicit pose, object-count or proximity features, joint group classification, or enforced grooming/being-groomed pairs. These belong to earlier feasibility work, summarised in [classifier development](#5-classifier-development). Soft-NMS was evaluated experimentally but is not enabled in the inspected inference adapter.

[↑ Back to contents](#contents)

## 3. Data and evaluation integrity

We use three datasets with different environments and annotation scopes. **Having
an action label or a focal-animal box does not mean every chimp in the scene is
labelled.** Our preparation preserves those differences instead of treating the
sources as interchangeable.

### 3.1 Sources and what we received

| Dataset | Environment and native labels | Main project role |
| --- | --- | --- |
| [ChimpACT](https://shirleymaxx.github.io/ChimpACT/) | Zoo enclosure; multi-label actions, boxes and tracks | Detector development and the final 16-class behaviour classifier |
| [PanAf500 chimp subset](https://obrookes.github.io/panaf.github.io/) | Forest camera traps; single-label actions per animal/frame | Broaden detector training and evaluation |
| [ChimpBehave](https://github.com/MitchFuchs/ChimpBehave) | Indoor zoo; focal chimp only, single-label actions | Team-reviewed subset for external detector evaluation |

Native ChimpBehave boxes do not cover every visible chimp. The reviewed additions are separate from the frozen training build.

<details>
<summary>Source links, release scope and annotation fields</summary>

| Dataset and official source | Content and native annotations | Scope of our local copy |
| --- | --- | --- |
| **[ChimpACT](https://shirleymaxx.github.io/ChimpACT/)** — [paper](https://arxiv.org/html/2310.16447) | Leipzig Zoo footage focused on Azibo and his social group. Boxes, tracks/identity, **23 behaviours that can co-occur**, 16 body keypoints and visibility. | **163 clips**, matching the released benchmark's clip count. The benchmark was selected from roughly **405 hours** of focal footage. Our copy contains curated clips from this Azibo-focused release; the full recording archive is much larger. |
| **[PanAf500](https://obrookes.github.io/panaf.github.io/)** — [data download](https://data.bris.ac.uk/data/en_GB/dataset/1h73erszj3ckn2qjwm4sqmr2wt) | Wild camera-trap footage: dense boxes, within-video IDs, species and **nine basic actions**, one per animal/frame. | PanAf500 is the finely annotated 500-video part of the broader PanAf collection, which includes **chimpanzees and gorillas**. Our **359-video chimp derivative** excludes 141 gorilla-only clips; it is not the full PanAf500 or PanAf20K collection. |
| **[ChimpBehave](https://github.com/MitchFuchs/ChimpBehave)** — author repository and download instructions | Basel Zoo footage: a tracked **focal chimp**, boxes and one locomotion label per segment; **seven actions** in our files. | **1,021 segments** from 50 parent recordings. The [later journal version](https://link.springer.com/article/10.1007/s11263-025-02484-6) describes an expanded eight-class release; those larger totals do not describe our local package. |

</details>

#### 3.1.1 Native behaviour classes

The table lists the original classes in the releases used in this project.
ChimpACT labels appear in raw ID order (0 to 22). Raw ID 0 is `moving`.
The final 16-class ChimpACT classifier vocabulary is described in the
[dataset preparation section](#33-how-we-prepared-and-used-each-source).

| Dataset | Native behaviour classes |
| --- | --- |
| ChimpACT (23, multi-label) | moving, climbing, resting, sleeping, solitary object playing, eating, manipulating object, grooming, being groomed, aggressing, embracing, begging, being begged from, taking object, losing object, carrying, being carried, nursing, being nursed, playing, touching, erection, displaying |
| PanAf500 chimp subset (9, single-label per animal/frame) | `sitting`, `standing`, `walking`, `running`, `climbing_up`, `climbing_down`, `hanging`, `sitting_on_back`, `camera_interaction` |
| ChimpBehave local release (7, one focal label per segment) | `sitting`, `standing`, `walking`, `running`, `climbing_up`, `climbing_down`, `hanging` |

[Native label statistics](docs/dataset_review/native_statistics.json)

### 3.2 How much usable data is there?

These are **local native-file counts**, before task filtering, sampling or manual
additions. A box observation is one animal in one annotated frame, not a unique
chimp. Durations and encoded-frame totals come from MP4 headers; they are not
silently substituted for the publications' headline totals.

| Local dataset | Clips | Encoded frames | Frames with native annotation records | Box observations | Clip duration: mean / median |
| --- | ---: | ---: | ---: | ---: | ---: |
| ChimpACT | 163 | 161,980 | 16,052 | 56,324 | 35.46 / 40.00 s |
| Chimp-only PanAf500 | 359 | 129,203 | 129,203 | 140,629 | 15.00 / 15.00 s |
| ChimpBehave | 1,021 | 193,372 | 193,372 | 193,372 focal | 7.58 / 2.56 s |

**Why this affects the project:** ChimpACT labels roughly every tenth frame;
PanAf labels every frame, so equal video duration does not imply equal training
exposure. Nearby frames are highly repetitive, motivating temporal thinning and
the later training-budget experiments. ChimpBehave's many short segments make a
blanket minimum-length filter costly: **502 of 1,021 are shorter than 2.5 s**.
Its native focal boxes also cannot directly evaluate full-scene detection.
The [earlier ChimpBehave paper](https://arxiv.org/html/2405.20025v1) reports **1,121 segments**, while our local
package has **1,021**; the reason for this difference remains unverified. The
later expanded release also differs. We report the local measurements above.

<details open>
<summary>Dataset examples: environments and annotation differences</summary>

Each pair shows the **same source frame**, unannotated on the left and with
native boxes/actions on the right. Action labels sit beside their matching boxes;
multiple lines retain co-occurring actions for that individual. There
are no predictions, scores or keypoints. These selected examples illustrate the
annotation formats; they are not population-level performance evidence.

**ChimpACT — multi-label ground truth; outdoor zoo enclosure and heavy overlap.** Four chimps overlap tightly
in an outdoor hammock among logs and ropes. Native labels include `resting` + `touching`, `nursing` + `touching`,
`being nursed` and `touching`. These annotations illustrate how difficult assigning
actions to the correct individual can be. They retain the native labels rather
than applying our later single-label classifier rule.

![ChimpACT raw frame beside the same frame with native boxes and single or multiple action labels](docs/readme_assets/datasets/chimpact_native.png)

**PanAf500 chimp derivative — single-label ground truth; forest camera-trap environment.** Four smaller,
more distant chimps appear among trees, foliage and ground vegetation. Native
labels are `sitting` or `walking`, with one action per animal/frame.

![PanAf forest frame with four distant chimps, beside the same frame with native boxes and actions](docs/readme_assets/datasets/panaf500_chimp_native.png)

**ChimpBehave — focal chimp only, single-label ground truth; indoor zoo enclosure.** Two chimps
are clearly visible beside concrete walls, ropes and climbing structures, but
only the larger focal chimp has a native box and `sitting` label. The smaller
chimp beside it is visible but unlabelled in the original annotations. We chose
`Benga2_2275_2477`, zero-based frame 101, because Friend 2 added the missing box
during review; **the friend's added box is not shown here**. This illustrates why
native focal annotations cannot be treated as complete-scene detector labels.

![ChimpBehave indoor frame with two visible chimps but only the focal chimp boxed in the original annotations](docs/readme_assets/datasets/chimpbehave_native.png)

</details>

<details>
<summary>Dataset details: durations, frame rates and annotation coverage</summary>

Additional local measurements:

| Characteristic | ChimpACT | PanAf chimp | ChimpBehave |
| --- | --- | --- | --- |
| Total video duration | 96.32 minutes | 89.72 minutes | 128.91 minutes |
| Clip duration range | 20–40 s | 14.625–15 s | 0.08–284.68 s |
| Frame rate | 128 clips at 25 fps; 35 at 50 fps | 24 fps | All 25 fps |
| Resolution | 720×576 or 1280×720 | Mostly 720×404 | 1920×1080 |
| Additional characteristics | 23 parent recordings | **25,481 explicitly empty frames**; 25,440 frames with multiple boxes | 126 clips shorter than the 0.8 s classifier window |
| Implication for the project | Sample by time rather than assuming every clip is 25 fps. | Explicitly empty scenes provide detector negatives; missing annotations do not establish an empty scene. | Adjacent frames within a segment are not independent scenes; short clips can lack support for a full classifier window. |

See the [per-video inventory](docs/dataset_review/native_video_inventory.csv),
[label/count statistics](docs/dataset_review/native_statistics.json) and
[exact example provenance](docs/dataset_review/example_manifest.json).

</details>

### 3.3 How we prepared and used each source

The [Chimp Merge v3 protocol](data/chimp_merge_v3/PROTOCOL.md) brings the
three sources into a shared index by standardising frame references and
bounding-box coordinates. The build preserves native labels and provenance and
provides separate views for detection, tracking and behaviour. Detector training
combines ChimpACT and chimp-only PanAf500. The final behaviour classifier uses
ChimpACT with the 16-class single-label rule. Team-reviewed ChimpBehave frames
serve as external detector evaluation.

<details>
<summary>Cross-dataset behaviour mapping review</summary>

We reviewed 16 PanAf500 and ChimpBehave label relationships against the ChimpACT
ethogram to assess which actions could share supervision. In both sources,
`walking` and `running` map to `moving`, `sitting` and `standing` to `resting`,
and `climbing_up` and `climbing_down` to `climbing`. The review leaves `hanging`
unmapped. PanAf500's `sitting_on_back` maps to `being carried` only for the
passenger when the carrier transports it for more than two steps. The proposed
harmonised behaviour task excludes `camera_interaction` because the source class
also includes approaching or staring at the camera without contact.

A mapped positive establishes supervision for its target only. Unavailable
classes remain unknown. The mapping review informs cross-source task design.

</details>

<details>
<summary>Why the first dataset merge needed redesign</summary>

The audit of the initial export identified supervision/evaluation issues beyond
ordinary file merging. These are historical diagnostics, not final model scores.

| Problem | Evidence and implication | Approach retained in the project |
| --- | --- | --- |
| Pooling incompatible action supervision could reward source recognition | A rule using only dataset membership achieved **100% test AP for climbing** under the old pooled unknown-mask evaluator, without analysing behaviour. | Preserve native vocabularies and task-specific labels; report by source. External locomotion labels do not supply ChimpACT social-action negatives. |
| A large row count hid unsupported behaviours | Of 23 classes, the old validation export lacked positives for **10**, and test lacked positives for **11**. | Define an evaluable 16-class ChimpACT task and require supported windows in each v3 partition, keeping rare/excluded native labels in the master. |
| Numeric IDs could mix different appearances | ChimpACT numeric ID 23 was shared by distinct same-frame boxes; the original appearance UUIDs distinguished them. | Preserve appearance tracks separately from biological/source identity; do not manufacture identity or partner labels. |

The final classifier uses ChimpACT, rather than treating this old pooled AP as
evidence of successful behaviour transfer. Changing the data protocol is not
itself a measured model-performance improvement.
[Shortcut calculation](docs/merged_chimpwatch_audit/dataset_shortcut_baseline.csv).

</details>


<details>
<summary>Preparation: conversions, fixes and classifier windows</summary>

| Source | Transformation | Role in the project |
| --- | --- | --- |
| **ChimpACT** | Convert COCO `xywh` boxes to pixel `xyxy`; map sparse image numbers to decoded frames and native action IDs to explicit names. Preserve original labels, visibility, poses and track provenance. | Main behaviour-classification source and a detector training/validation source. The final classifier uses a documented **16-class single-label rule** derived from the native multilabel annotations. |
| **PanAf chimp** | Filter by species; convert one-based frame numbers to zero-based; preserve per-animal actions and video-local tracks. The frozen detector training view applies a **0.4 s minimum temporal gap**; validation retains eligible native frames. | Broaden detector training/evaluation beyond one zoo environment. Its nine actions are retained separately; they do not establish missing ChimpACT social-action negatives. |
| **ChimpBehave** | Read segment labels and native focal boxes; normalize geometry/frame references. Separately import collaborator-reviewed, full-scene box annotations for the declared external scope. | Native focal data are indexed for review and separate task views, but excluded from ordinary full-scene detector training. The reviewed subset supplies **external detector evaluation**, not training for the frozen control. It is not a training source for the final 16-class classifier. |

The [versioned builder notebook](data/chimp_merge_v3/build_merged_dataset.ipynb) retains raw annotations,
effective clipped boxes, label vocabularies and provenance. Boundary clipping
handles **225 PanAf / 1,693 ChimpBehave out-of-image boxes** without deleting the
original coordinates. Two identical ChimpBehave label rows are deduplicated.
ChimpACT's **148 missing expected annotation positions** are not labelled as empty
scenes; its four boxes with no actions retain unknown action supervision.

ChimpACT's 16-keypoint poses and visibility are retained in the master, but the
final detector and RGB-based classifier do not consume them. The other two local
packages lack comparable per-frame pose annotations. This explains the available
common input, rather than proving pose would not help. Later ChimpBehave research
includes additional sparse pose resources outside our local package.

For classifier clips, the builder supports 0.8 s windows, 16 time-aligned samples,
0.4 s stride and a track-union crop with 15% padding, excluding unsupported gaps
or boundaries. **Single-label conversion.** The final classifier predicts one behaviour per
chimp/window, while native ChimpACT allows co-occurring actions. A fixed priority
keeps a specific activity from being replaced by a concurrent posture or general
contact label. The 16 outputs and their priority are:

| Priority | Behaviour(s); roles remain separate classes |
| --- | --- |
| 1 | nursing / being nursed |
| 2 | grooming / being groomed |
| 3 | carrying / being carried |
| 4 | eating |
| 5 | embracing |
| 6 | playing |
| 7 | manipulating object |
| 8 | solitary object playing |
| 9 | touching |
| 10 | moving / climbing / sleeping / resting |

**How the order was set.** We listed every label combination that occurs: 6,713
windows (14.3%) fall into 55 combinations, and the ten most common cover 68% of
them, mostly a posture or touching alongside a more specific act (resting +
touching, solitary object playing + touching, sleeping + being groomed)
([combination counts](docs/classifier_review/evidence/c02_label_combinations.csv)).
The order follows one principle: a specific social act beats an object activity,
which beats general contact (touching); posture and movement are the background
state and come last. An uncertain pair was settled by watching its clips: in
eating + embracing, an infant clings to an eating adult, so eating takes priority
for the adult and the infant keeps its own label. This is a per-animal target
rule, not joint group classification or an enforced pair of outputs.

**516 training windows were excluded:** 422 with grooming and being groomed on
the same chimp, 93 containing only excluded labels, and one moving/resting
contradiction. Validation and test windows were unchanged by this exclusion.
The original multilabel annotations remain preserved.
[Target implementation](notebooks/video_pipeline/v3_windows.py).

</details>

### 3.4 ChimpBehave annotation review in Label Studio

ChimpBehave's native boxes follow a focal chimp. When other visible chimps lack
boxes, a valid detection can be counted as a false positive. We used Label Studio
and a patch-based review workflow on selected clips to add missing chimp boxes and
correct existing ones. We checked frame alignment, box geometry and track IDs
before using the reviewed annotations for external detector evaluation. The native
focal boxes came from a
[model-assisted tracking and manual-refinement workflow](https://arxiv.org/html/2405.20025v1).

**Friend 1 delivered 3,950 patches across 70 clips** (3,437 additions, 366 updates
and 147 coverage declarations); **Friend 2 delivered 40 unique reviewed clips**
with 100 rectangle tracks. Duplicate tasks in successive exports were removed
before counting. These are annotation operations/tracks, not accuracy scores or
counts of individually hand-drawn dense boxes.

<details>
<summary>Annotation workflow and validation checks</summary>

The optional [missing-chimp review notebook](data/chimp_merge_v2/chimpbehave_missing_detections.ipynb)
can compare full-frame detector proposals with native focal boxes to prioritise
suspected omissions. Proposals are review candidates, not ground truth or AP;
the focal animal's action must not be copied onto an added chimp.

The recorded missing-label pilot processed **245 frames in nine clips** and
flagged **135 candidate review frames**. These are suspicion counts, not verified
extra animals or detector accuracy; that pilot did not establish full-source
coverage. The collaborator deliveries below are separately reviewed annotations.

The reusable process is:

1. Inspect decoded video and overlays, including neighbouring frames, and edit or
   add visible chimps. Record uncertain actions as unknown rather than guessing.
2. Export review results with source/video identifiers. The patch workflow stores
   reviewer, reason, source hash and expected old values. The Label Studio import
   uses submitted results, converts percentage boxes to pixels and respects
   keyframe visibility/interpolation.
3. Check geometry, frame indexing, IDs and stale/conflicting edits; inspect decoded
   overlays. The audit identified and corrected the Label Studio delivery's
   one-based frame offset. **All 70 Friend 1 patch sets replayed without conflicts**;
   spot-check overlays support alignment but do not prove every annotation correct.
4. Record **alignment and full-scene completeness at the reviewed scope**. Version
   the accepted input and repeat the checks; preserve split assignments.

</details>

The original exports did not consistently record full-scene approval. The later
external-evaluation manifest explicitly records the owner's confirmation that
every visible chimp was checked in the intended scope. After removing repeated
parent-frame endpoints, that scope contains **46,604 frames / 80,202 boxes**.
The reviewed submissions remain separate from the frozen v3 training build;
the local `chimp_merge_v4` folder is not a completed merged release. See the
[submission-check record](docs/chimpbehave_review_audit/audit.json),
[external import](notebooks/video_pipeline/mobilenet_external_evaluation.py),
[review viewer](notebooks/video_viewer.ipynb) and
[correction implementation](data/chimp_merge_v3/merge_core.py).

### 3.5 Cleanlab label-quality audit

We used Cleanlab to flag possible behaviour-label errors in ChimpACT and
chimp-only PanAf500. We generated out-of-fold predictions on the respective
training populations. The classifier producing each prediction was fitted
without that example's group. We grouped ChimpACT by parent recording and PanAf500
by source video, keeping exact duplicates together.

In a blinded ChimpACT pilot, our manual reviews confirmed **2 of 29 adjudicable flags**
and found one additional case ambiguous. In a separate 27-case PanAf500 pilot,
manual review confirmed **2 flags**, rejected **20**, and left **5 unresolved**
(two ambiguous and three with insufficient evidence). These figures describe
selected review batches. We used Cleanlab to propose examples for human review
and made no automatic label corrections.

### 3.6 Splits, leakage precautions and evaluation roles

We created a **joint 70/15/15 train/validation/test protocol by independent
recording component count**, rather than reusing each source's supplied split.
The goal was consistent recording/viewpoint grouping across sources while
balancing volume, action support and measured visual conditions. Adjacent clips
from one parent stay together; reviewed PanAf camera/viewpoint links and exact
duplicate-video hashes also join split components. The local ChimpACT source
split already has no detected parent crossing: we are **not claiming its official
split was leaky**. Our custom counts are not directly comparable with published
official-split benchmarks.

For example, PanAf500 clips `9Jb6Sv1nJ9` and `J2KVZ7coKE` originally belonged
to test and train, respectively. Side-by-side review identified the same camera
view. The [reviewed PanAf grouping](data/chimp_merge_v3/inputs/panaf_recording_groups.csv)
places them in the same split block. Keeping known views together reduces the
chance that a model benefits from seeing the same background during training and
evaluation.

| Source | Train: clips / components | Validation: clips / components | Test: clips / components |
| --- | ---: | ---: | ---: |
| ChimpACT | 115 / 16 | 19 / 3 | 29 / 4 |
| PanAf chimp | 249 / 121 | 56 / 26 | 53 / 26 |
| ChimpBehave master inventory | 715 / 35 | 149 / 7 | 157 / 8 |

One additional unresolved PanAf clip stays outside all task views as `holdout`.
These are **master assignments**, not a claim that all sources enter every model's
training.

<details>
<summary>Split construction, task-view counts and protocol history</summary>

The PanAf review grouped **188 viewpoint IDs into 173 effective split components**.
A background-only screen of **17,558 representative pairs** led to three additional
human-approved links. Background similarity proposed candidates; humans decided
which relationships to retain. This controls known recording/viewpoint dependence,
not unseen animals or sites. The split search requires positive supported windows
for all 16 ChimpACT outputs in every partition.

A frozen seed-42 search considers class support, recordings, volume and
visual proxies; subsequent annotation revisions retain the split lock. Known
links are controlled, but unseen animal identities/sites and all re-encoded
overlaps are not certified. See the [split implementation](data/chimp_merge_v3/split_policy.py)
and [release-verification record](data/chimp_merge_v3/VERIFICATION.json).

**Approval scope:** structural eligibility is not human approval. The master
retains separate alignment/full-scene flags; the detector's native-benchmark view
uses original ChimpACT/PanAf annotations rather than claiming every frame received
exhaustive team review. The collaborator-reviewed external scope has its own
confirmation. Some behaviours have only one independent held-out recording:
positive class coverage does not make every per-class estimate precise.

The saved v3 verification records an independent byte-identical rebuild and
checksum checks of **577 release payload files**. These check reproducibility
and structure, not exhaustive semantic annotation correctness.
[Recorded verification](data/chimp_merge_v3/VERIFICATION.json).

Experiments pin their own task views, so master totals differ from training totals:

- **Detector benchmark:** 20,326 frozen training frames; **22,044 validation
  frames: 1,900 ChimpACT / 20,144 PanAf**, with 6,959 / 21,818 annotated animals.
  Source-macro AP weights the sources equally. Sampling can draw with replacement;
  an epoch is not necessarily a pass through every native frame.
- **Classifier v3:** approved ChimpACT windows from its pinned release. After the
  single-label rule, CV uses **39,395 windows / 19 train-validation recordings**;
  test reports use **7,067 windows / four separate recordings**.

An older RF-DETR model had seen 900 frames subsequently assigned to v3 validation,
so the valid merged baseline used fresh generic initialization. Historical
classifier outputs affected by our zero-based/one-based action-ID parsing bug
are excluded. The corrected rerun is identified in the classifier narrative below.

</details>

Training fits weights; validation/CV selects settings. Classifier test recordings
were outside fitting but inspected in multiple development/reporting stages, so
they are not a pristine one-shot final test. The reviewed ChimpBehave external
set also informed later investigations after initial evaluation; it is now
**external development evidence**, not an untouched final holdout. Uncertainty
should account for recording groups, not treat adjacent frames as independent.


[↑ Back to contents](#contents)

## 4. Detector development

The detector must find **each chimp and provide a useful crop for tracking and
behaviour classification**, including in crowded zoo scenes. We first established
a supervised baseline, selected a stronger detector, then investigated accuracy,
cost and specific failure mechanisms. Early joint feasibility work had already
used detectors; this is the start of the focused detector evaluation.

**How to read the results.** AP50:95 measures ranked detection quality across
IoU thresholds 0.50–0.95; AP75 puts more emphasis on tight boxes. IoU measures
overlap with the ground-truth box. Operating recall asks how many animals are
found at a stated confidence cutoff and match IoU; precision and false positives
(FPs) reveal the cost of retaining more boxes. AR100 is averaged recall under the
evaluator's 100-detection limit, not recall at confidence 0.50. AP and percentage
metrics below use a 0–100 scale; **pp means percentage points**.

We prioritise AP50:95 to assess both finding chimps and fitting their boxes accurately, since these boxes become the classifier’s input crops. We also track operating recall because missed chimps leave gaps in tracking and behaviour analysis, alongside precision and false positives to check the cost of recovering more animals. Additional metrics follow each experiment’s purpose: AP75 for tighter boxes, association metrics for tracking, and measured runtime and update counts for training efficiency.

Initial experiments used ChimpACT alone. We later added PanAf500 during
RF-DETR development, before the model reassessment and transition to Faster
R-CNN MobileNet.

Most training interventions are single-seed
comparisons with a historical control; tiny differences are not established gains.

### 4.1 Establishing a baseline: can a trained detector support the pipeline?

**Purpose:** Initial testing of detection and tracking, rather than a formal
intervention hypothesis.

**Method:** Fine-tune a COCO-pretrained **Faster R-CNN with a ResNet-50 backbone
and feature pyramid network (FPN)** on a 2,000-frame ChimpACT training subset,
then use a simple IoU tracker. This provided an established pretrained starting
point and ordinary bounding-box outputs for testing the rest of the pipeline.

**Finding:** On 372 validation frames, precision was **48.81%**, recall **56.10%**
and FP/frame **1.218**, at confidence 0.85 and match IoU 0.50. Comparing tracking
with ground-truth boxes against predicted boxes exposed an upstream detection
bottleneck: the tracker cannot recover reliable individual crops from every
missed or incorrect detection.

**Decision:** Compare detector and tracker alternatives before investing in
further training of this baseline. These operating results establish a starting
point.

[Baseline notebook](notebooks/chimp_detector_tracker_baseline.ipynb).

### 4.2 Model selection: which detector works best with our trackers?

**Purpose:** Test whether a stronger detector, improved association, or both
address the baseline's limitations.

**Method:** Compare three trained detectors on the **same 579 ChimpACT validation
frames**, then pair each with IoU, ByteTrack and OC-SORT. The detection operating
point below is confidence 0.50 and match IoU 0.50; it differs from the baseline's
0.85 cutoff.

| Detector | AP50:95 | Recall | Precision | FP/frame |
| --- | ---: | ---: | ---: | ---: |
| Faster R-CNN ResNet-50/FPN | 28.52 | **71.20** | 38.56 | 2.865 |
| YOLO26m | 23.92 | 46.24 | 79.06 | 0.309 |
| RF-DETR Small | **54.94** | 68.26 | **87.09** | **0.256** |

**Finding:** RF-DETR Small had the strongest AP and a much better precision/FP
balance. It also produced the strongest tracking results with **each of the
three trackers**, measured by HOTA and IDF1, not by reusing detector AP.

**Decision:** Carry RF-DETR Small into focused detector development. ByteTrack
offered better identity continuity than IoU, with a false-positive trade-off;
tracker choice still requires more than one metric.

<details>
<summary>Evidence: tracking quality and its false-positive cost</summary>

HOTA balances detection and association; IDF1 measures identity consistency.
Scores use the same cached comparison sequences.

| Detector | IoU: HOTA / IDF1 | ByteTrack: HOTA / IDF1 | OC-SORT: HOTA / IDF1 |
| --- | ---: | ---: | ---: |
| Faster R-CNN | 28.48 / 28.35 | 28.72 / 30.95 | 30.92 / 33.34 |
| YOLO26m | 33.17 / 37.55 | 38.68 / 45.74 | 34.48 / 40.38 |
| RF-DETR Small | **52.41 / 55.52** | **52.49 / 58.88** | **49.94 / 56.32** |

With RF-DETR, ByteTrack reduced ID switches **81 → 28** relative to IoU, but
tracked FPs increased **148 → 279** and MOTA fell **52.60 → 48.56**. Better
association did not mean every tracking outcome improved. These are historical
pilot results, not evaluations of every current deployed checkpoint.

[Comparison notebook](notebooks/chimp_detector_tracker_comparison.ipynb) ·
[Tracking results](docs/detector_metrics_review/evidence/e05_tracking.csv).

</details>

### 4.3 Which difficult cases motivated further RF-DETR experiments?

After model selection, we examined missed individuals in close-contact scenes,
overlapping chimps, and boxes that did not fit or separate individual animals
well. We compared ground truth with predictions in error galleries and later
examined performance by animal size, crowding and box overlap. Selected examples
illustrate failure mechanisms; they do not establish how frequently each occurs.

These investigations motivated two questions, tested at different stages:

- **Would more image detail improve individual separation and box fitting?**
  This motivated the 512-versus-640 resolution experiment.
- **Would closer training views help small chimps and overlapping groups?**
  Later merged-data diagnostics motivated targeted context crops, while keeping
  complete annotated animals intact. Cropping cannot reveal anatomy hidden by
  severe occlusion; any benefit on such cases still needed evaluation.

The later MobileNet work revisited these difficulties with detector-stage traces
to distinguish missing accurate candidates from poor scoring or suppression.

<details>
<summary>Examples: overlapping individuals, enclosure obstructions and small targets</summary>

Each comparison shows **the same full frame**, with ground truth on the left and
saved RF-DETR predictions on the right. Green: annotated chimps; cyan: matched
predictions; magenta: unmatched predictions. All predictions at confidence
**≥0.50** are shown; a true positive requires one-to-one matching at **IoU ≥0.50**.
An unmatched prediction can be a poorly fitted or duplicate chimp box, not only
a background false alarm. `G1`, `G2`, etc. identify boxes within the illustration,
not tracked identities.

**Overlapping individuals and poor separation — ChimpACT-only RF-DETR baseline.**

![Four tightly overlapping annotated chimps versus the RF-DETR baseline's two retained predictions](docs/readme_assets/detector/rfdetr_difficult_overlap.png)

*Four annotated chimps, but only **1 TP / 1 FP / 3 FN**. The broad predictions do
not recover separate, sufficiently accurate boxes for most individuals. This
motivates inspecting individual separation and localization, rather than merely
counting how many rectangles appear. Video ends `16000_17000`, frame 170.*

**Enclosure obstruction and partial visibility — the same RF-DETR baseline.**

![Two chimps partly hidden by logs and ropes versus three poorly fitted RF-DETR predictions](docs/readme_assets/detector/rfdetr_difficult_obstruction.png)

*Two annotated chimps, **0 TP / 3 FP / 2 FN** at the stated matching threshold.
Logs and ropes obscure the animals, while the retained boxes cover incorrect
extents. Frame-edge truncation and overlapping animals are also present, so this
is not an isolated test of obstruction. Video ends `9000_10000`, frame 210.*

**Small, partly visible target — later merged-data RF-DETR control.**

![Two PanAf chimps in vegetation versus one matched prediction, with the smaller partly visible animal missed](docs/readme_assets/detector/rfdetr_difficult_small.png)

*Two annotated chimps, **1 TP / 0 FP / 1 FN**. The smaller, partly visible animal
is missed. Size, vegetation and animal overlap coexist; this example does not
isolate their effects. PanAf video `JvpDr2iiKP`, frame 251. This is a later
merged-data example illustrating the crop experiment's target difficulty, not
evidence available for the earlier ChimpACT-only resolution decision.*

These are **selected failure illustrations**, not representative error rates or
proof that higher resolution/cropping will fix them. Full-validation results
below determine whether the proposed interventions helped.
[Frame, prediction and image provenance](docs/readme_assets/detector/difficult_cases.json).

</details>

[RF-DETR failure analysis and resolution test](notebooks/chimp_rfdetr_tuning.ipynb) ·
[Merged-data diagnostics and targeted crops](notebooks/chimp_rfdetr_merged_training.ipynb).

### 4.4 RF-DETR: can more detail and targeted context justify their cost?

**Purpose:** Improve animal coverage and box quality while keeping training and
processing practical. RF-DETR is transformer-based, but these experiments did
not isolate architecture as the cause of its cost or generalisation gap.

**Method:** First expand beyond the pilot training subset, then compare 512 and
640 input resolution. Later, on the merged dataset, try targeted context crops
around small chimps or overlap groups without newly cutting through annotated
animals. The crop run attempted targeted crops on 20% of presentations, replacing
the native random resize/crop branch when successful and otherwise falling back
to the native augmentation.

**Finding:** Broader ChimpACT training improved recall **63.29 → 68.95%**, but
matched AP only **44.82 → 45.11**, with FPs **374 → 436**. Higher resolution then
produced a real accuracy gain, alongside extra false positives and processing cost:

| Same 1,671 ChimpACT validation frames | AP50:95 | AP75 | Recall | FP | Mean call ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR 512 | 45.11 | 43.08 | 68.95 | **436** | **28.98** |
| RF-DETR 640 | **47.09** | **45.50** | **76.21** | 526 | 34.20 |

Recall/FP use confidence 0.50 and match IoU 0.50. Call time increased **18.0%**.
The logs also show longer median training epochs at 640, with runtime variation
described below. This was a useful accuracy/cost option, rather than an
ineffective intervention.

Targeted crops on merged validation changed macro AP **68.76 → 69.04 (+0.28 pp)**,
but ChimpACT fell **0.50 pp** while PanAf gained **1.05 pp**.

**Decision:** Do not make higher resolution the default path for the project's
remaining experiments: its gain came with added cost. Keep its positive result
as an accuracy-oriented reference. Carry the crop-trained RF-DETR into the later
seven-recipe comparison, while acknowledging its source trade-off. It did **not**
become the initialization or augmentation recipe for MobileNet.

<details>
<summary>Evidence: safe crop examples, source results and measured costs</summary>

![Two training examples before and after a targeted context crop; green boxes mark ground truth and orange marks the crop region](docs/readme_assets/detector/context_crop_examples.png)

*Selected training previews: original on the left, crop resized to 512 on the
right. Green: native ground truth; orange: crop boundary. These examples retain
2/2 and 8/8 complete boxes, including the overlap group. They explain the method,
not validation performance. Excerpted from the saved preflight figure.*

| Merged validation / model | AP50:95 | Recall | TP / FP / FN |
| --- | ---: | ---: | --- |
| ChimpACT / plain control | **68.03** | **83.33** | 5,799 / 355 / 1,160 |
| ChimpACT / targeted crops | 67.53 | 82.94 | 5,772 / 402 / 1,187 |
| PanAf / plain control | 69.49 | 91.98 | 20,068 / 1,975 / 1,750 |
| PanAf / targeted crops | **70.54** | **93.14** | 20,321 / 2,001 / 1,497 |

Recall uses confidence 0.50 and match IoU 0.50. Successful targeted crops occurred
on about **6.35%**, not 20%, of training presentations: safety checks could reject
a crop and fall back. The result does not prove reduced background memorisation.

The 512/640 logs each contain 20 completed epochs. Median recorded training time
was **1,003.10 → 1,127.59 seconds/epoch (+12.4%)**; recorded train-plus-validation
work was **6.66 → 7.29 hours**. These are descriptive run timings, with substantial
within-run variation, not a controlled hardware-normalised speed estimate.
The same-session detector-call comparison above is the cleaner inference-cost
measurement. Neither is whole-video pipeline latency.

Separate short RF-DETR efficiency screens improved training throughput by 16.1%
and validation throughput by 61.6% with tested batches. Freezing embeddings and
two early encoder blocks saved only **2.8% per update**; no completed accuracy
comparison established that freezing retained performance.

[Coverage/resolution notebook](notebooks/chimp_rfdetr_tuning.ipynb) ·
[Resolution scores](docs/detector_metrics_review/evidence/e07_resolution.csv) ·
[Recorded resolution timing](docs/readme_assets/detector/resolution_training_times.csv) ·
[Merged/crop notebook](notebooks/chimp_rfdetr_merged_training.ipynb) ·
[Crop results](docs/detector_metrics_review/evidence/e11_context_crop.csv).

</details>

### 4.5 Reassessment: which detector is suitable for continued development?

**Purpose:** Reconsider accuracy and practical cost before spending the remaining
training budget, rather than assuming RF-DETR was the only sensible choice.

**Method:** Evaluate seven recipes on frozen merged validation and benchmark
detector-call latency on one machine, FP32, batch size one.

| Detector recipe | Macro AP50:95 | ChimpACT AP | PanAf AP | Median call ms |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n | 45.31 | 34.59 | 56.03 | 22.24 |
| YOLO26s | 44.03 | 34.78 | 53.29 | 22.01 |
| YOLO26m | 38.53 | 29.50 | 47.55 | 25.05 |
| Faster R-CNN MobileNetV3-Large FPN | 46.11 | 38.55 | 53.66 | **20.07** |
| Faster R-CNN ResNet-50 FPN v2 | 56.23 | 50.88 | 61.58 | 76.29 |
| RF-DETR Nano | 66.86 | 64.31 | 69.42 | 24.69 |
| RF-DETR Small reference | **69.14** | **67.73** | **70.55** | 26.09 |

**Finding**: Faster R-CNN MobileNetV3-Large FPN offered a practical platform for further experimentation. It achieved higher AP50:95 than the three tested YOLO recipes, including 46.11 versus 45.31 for YOLO26n, and the lowest measured median inference time. Separate same-machine training probes also recorded lower update cost and memory use than RF-DETR, although timing variability limits precise speedup claims. RF-DETR remained substantially more accurate.

**Decision**: Prioritise MobileNet for the remaining experiments to investigate difficult-case performance within our available computing budget. Its explicit proposal, refinement, scoring and suppression stages also suited the box-quality investigations that followed. Retain RF-DETR as the stronger accuracy reference and a deployed alternative. Note that we will use MobileNet as an abbreivation going forward.

<details>
<summary>Evidence: what this comparison controls</summary>

The seven entries are **recipe comparisons**, not architecture-only ablations.
Training settings differed by family; the RF-DETR Small entry reused its
crop/EMA reference. Training hardware also differed, so recorded training hours
do not establish an architecture-only speed ranking. Latency excludes decoding,
tracking and classification.

The MobileNet control started from original generic pretrained weights, used
the original equal-source, uniform-frame replacement sampler and native losses,
and selected epoch 20 from its completed 25 epochs. Later full training
interventions restarted from that **original initialization**, not the trained
epoch-20 checkpoint, unless explicitly described as a frozen-weight experiment.
Selected checkpoints maximise full-validation source-macro AP50:95.

[Seven-model notebook](notebooks/detector_model_comparison.ipynb) ·
[Complete benchmark](docs/detector_metrics_review/evidence/e12_seven_detectors.csv) ·
[Recall at achieved FP-budget operating points](docs/detector_metrics_review/evidence/e12_operating_points.csv).

</details>

### 4.6 Why can a high-confidence box be worse than a low-confidence box?

**Purpose:** Locate the failure before changing the loss: is the animal missing
from candidate boxes, poorly refined, scored below a worse box, or removed during
final selection?

**Method:** Trace proposals → coordinate refinement → class scores → confidence
filtering → non-maximum suppression (**NMS**, which removes overlapping
competitors). Verify that tracing reproduces ordinary model outputs. Broaden the
initial difficult-case inspection to **128 representative validation frames per
source**, with recording weights, and keep stress examples separate.

![The same cached MobileNet predictions at confidence cutoffs 0.50 and 0.05 reveal a much tighter low-confidence box](docs/readme_assets/detector/confidence_box_quality.png)

*Same frame and saved predictions: the tighter box has much lower confidence.
Lowering the cutoff reveals it without changing the model. This selected example
illustrates the problem, not how frequently it occurs.*

**Finding:** Class confidence was not a reliable ordering of box tightness.
Some useful geometry existed before final selection:

| Recording-weighted geometric opportunity at IoU 0.75 | ChimpACT | PanAf |
| --- | ---: | ---: |
| Refined candidates before final NMS | 73.46% | 76.61% |
| Final native output | 48.76% | 63.88% |

These are one-to-one **geometric opportunity** estimates, not AP or achievable
normal recall. The entire drop cannot be attributed to NMS: score filtering and
other selection steps also matter. Other animals had no accurate candidate to
promote in the first place.

**Decision:** Test quality-aware box selection and suppression, while keeping
candidate generation/refinement as a separate bottleneck. A stronger score-ranking
loss cannot rescue a tight box that never existed.

<details>
<summary>Evidence: generalisation, recording exposure and comparable conditions</summary>

The same frozen MobileNet checkpoint had mean-recording train/validation AP gaps
of **40.57 pp on ChimpACT / 19.45 pp on PanAf**, using 512 frames per source/split
with recording coverage. Reviewed external ChimpBehave evaluation gave pooled
AP **28.12** on 46,604 frames. These support generalisation difficulty, not proof
that late training epochs caused overfitting. Original per-epoch validation loss
was not saved, and the original validation AP curve did not show a clear late
collapse. External and source-macro AP also describe different populations.

We tested whether recordings contributing many frames dominated learning.
Keeping equal source exposure but sampling recordings uniformly reduced
matched-epoch-12 macro AP **45.24 → 42.07**; ChimpACT lost **6.91 pp**.
In that experiment's diagnostic sample, tight-candidate opportunity remained
**69.96 → 70.46%**, while final opportunity fell **44.33 → 39.55%**. A
ground-truth-assisted replay implicated selection in part of this sample's loss,
but was not a deployable fix. We restored the original sampler. This was
recording-balanced exposure, distinct from the later reduced-budget experiment.

We also checked whether PanAf's advantage was simply easier conditions. Matching
count, size, image-edge and box-overlap conditions reduced its AP advantage from
**15.24 to 7.78 pp** on a temporally spaced diagnostic pool. The strict matched
comparison contained 352 frames/source from two ChimpACT and 17 PanAf components.
Scene composition explained part of the gap, not all of it. Intersecting boxes
and image brightness are proxies; physical overlap and obstruction still needed
visual review.

[Pipeline trace](notebooks/detector_model_comparison.ipynb) ·
[Saved confidence-example predictions](docs/readme_assets/detector/confidence_example.json) ·
[Generalisation/external evaluation](notebooks/mobilenet_external_evaluation.ipynb) ·
[Recording sampler/postmortem](notebooks/mobilenet_experiment_sampling.ipynb) ·
[Condition matching and ranking audit](notebooks/mobilenet_experiment_rankingloss.ipynb).

</details>

### 4.7 Can better box selection prioritise accurate detections?

The traces raised a specific question: **if a tighter box already exists, can we
help it survive instead of a poorer, higher-scoring competitor?** We tested
quality prediction, suppression and training supervision, evaluating each
intervention separately against the native control.

AP50:95/AP75 assess ranked box quality. Operating recall must be read alongside
precision and FPs; an extra head also needs a latency check. The full-validation
results below use equal-source AP on the same merged validation pool; changes
are calculated from unrounded scores. Both loss
experiments restart from the original pretrained initialization and retain the
original sampler, augmentation, optimiser and full-validation selection policy,
rather than extending the trained control checkpoint.

#### 4.7.1 Can a separate quality head identify better boxes?

**Problem and hypothesis:** The detector's chimp confidence did not consistently
identify the tightest box. Could a separate predictor estimate box quality and
choose better geometry, without the cost of retraining the whole detector?

**Method:** Freeze the detector and train a small head to predict IoU from cached
features. Use predicted quality to select boxes, while retaining native class
scores for ranking detections. Compare keeping each selected box's own score
with assigning the maximum native score from its suppressed overlap cluster.

**Finding:** Keeping each selected box's own score reduced macro AP50:95
**46.11 → 43.85**. The cluster-score variant reached **46.32 (+0.21 pp)**, but
paired median call time increased **22.76 → 28.87 ms**. Better geometry selection
alone did not establish a worthwhile overall accuracy/cost improvement.

**Decision:** Do not adopt the extra head as a general upgrade. Evaluate geometry
and score assignment together: changing which coordinates survive can still
hurt AP if their associated confidence orders detections poorly.

<details>
<summary>Evidence: frozen-head training, matched-FP recall and latency</summary>

Only the added head was trained, using cached features from **4,096 training
frames** and a **256-frame monitor**; selected head epoch 5. This was a head-only
experiment, distinct from the later full-detector loss experiments.

At achieved operating points within a reference FP budget of approximately
**0.191 FP/frame**:

| Selection policy | Macro AP50:95 | Recall | Achieved FP/frame |
| --- | ---: | ---: | ---: |
| Native detector | 46.11 | 62.99 | 0.191 |
| Quality selection, selected box's own score | 43.85 | 57.20 | 0.183 |
| Quality selection, cluster-max native score | 46.32 | 63.17 | 0.188 |

Recall uses match IoU 0.50. Thresholds differ to stay within the FP budget;
these are grid-based operating points, not exactly equal FP rates. The best
variant offered little recall gain and about **26.9%** extra median call time.
This paired timing session is separate from the seven-detector benchmark.
Predicted IoU was used to select geometry, not directly substituted for
classification confidence.

[Quality-head notebook](notebooks/detector_box_quality_head.ipynb) ·
[Full-validation scores](docs/detector_metrics_review/evidence/e14_e15_full_validation.csv) ·
[Matched-FP results](docs/detector_metrics_review/evidence/e15_matched_fp.csv) ·
[Paired latency](docs/detector_metrics_review/evidence/e15_head_latency.csv).

</details>

#### 4.7.2 Can softer suppression preserve useful detections?

**Problem and hypothesis:** Hard NMS can delete a useful lower-scoring box when
it overlaps a higher-scoring competitor. Could reducing competitors' scores,
rather than deleting them immediately, preserve accurate detections?

**Method:** Apply linear **Soft-NMS to the same frozen control predictions**.
This changes postprocessing without retraining. It cannot create missing boxes,
tighten coordinates or raise their original class scores.

**Finding:** Macro AP50:95 improved **46.11 → 47.07 (+0.97 pp)**. However, on
ChimpACT at confidence 0.05, recall increased **76.56 → 79.47%** while precision
fell **52.85 → 33.50%** and FP/frame rose **2.502 → 5.777**. At confidence 0.50,
the saved ChimpACT TP/FP counts were unchanged.

**Decision:** Keep native hard NMS for the final application. The tested Soft-NMS
configuration added many low-confidence false positives for a modest recall gain,
while the saved confidence-0.50 and matched-FP comparisons showed no recall
benefit. Its AP gain did not justify adopting it for this project.

<details>
<summary>Evidence: Soft-NMS recall, precision and false positives</summary>

Same control weights, full validation, one-to-one match IoU 0.50:

| ChimpACT operating point | Hard NMS | Linear Soft-NMS |
| --- | ---: | ---: |
| Recall at confidence 0.05 | 76.56 | **79.47** |
| Precision at confidence 0.05 | **52.85** | 33.50 |
| FP/frame at confidence 0.05 | **2.502** | 5.777 |
| TP / FP at confidence 0.50 | 4,515 / 1,566 | 4,515 / 1,566 |

Across both sources at confidence 0.05, **404 additional TPs** came with
**24,529 additional unmatched predictions**. Some extras may be duplicates or
poorly located boxes; FP totals alone do not classify their cause. At the
source-macro FP-budget operating point near 0.191 FP/frame, the saved threshold
grid gave native and linear Soft-NMS the same **62.99% recall**.

This decision applies to the tested control weights and operating points, not
every possible Soft-NMS configuration. The final augmentation checkpoint was not
evaluated with Soft-NMS, and no Soft-NMS benefit is claimed for it. Downstream
tracking effects were not measured; they are not needed to justify retaining
the existing hard-NMS policy on the available evidence.

[Soft-NMS notebook](notebooks/detector_box_quality_head.ipynb) ·
[Confidence sweep](docs/detector_metrics_review/evidence/e14_confidence_sweep.csv) ·
[FP-budget operating points](docs/detector_metrics_review/evidence/e15_matched_fp.csv).

</details>

#### 4.7.3 Can classification targets teach confidence to reflect box quality?

**Problem and hypothesis:** Native classification gives every positive proposal
the same chimp target, even when the refined boxes have different accuracy.
Could replacing that target with IoU make confidence reflect box quality?

**Loss change — second-stage classification:**

$$
\begin{aligned}
\mathcal{L}_{\mathrm{cls}}^{\mathrm{before}}
&= -\frac{1}{N}\sum_i \left[y_i\log p_i+(1-y_i)\log(1-p_i)\right] \\
\mathcal{L}_{\mathrm{cls}}^{\mathrm{after}}
&= -\frac{1}{N}\sum_i \left[q_i\log p_i+(1-q_i)\log(1-p_i)\right]
\end{aligned}
$$

Here $p_i$ is predicted chimp probability and $N$ is the number of sampled
proposals. Before, $y_i$ is **1 for a positive proposal, 0 for background**.
After, $q_i$ is the **detached IoU of the refined positive box against its
assigned animal**; background samples retain $q_i=0$. The proposal and
box-regression losses are unchanged.

**Why this might help:** With $y_i=1$, the original term pushes both a loose and
a tight positive towards confidence 1. Replacing it with $q_i$ makes their
preferred confidence depend on localization: for example, IoU 0.60 and 0.90 give
targets 0.60 and 0.90. The hypothesis was that this would favour tighter boxes
during score-based selection. The same equation exposes the trade-off: a genuine
chimp with a poor box now receives a weaker foreground target. Detaching $q_i$
prevents gradients through the target from directly moving the box coordinates.

**Finding:** Macro AP50:95 changed **46.11 → 45.93 (−0.18 pp)**; AP75 changed
**46.69 → 46.55**. The intended overall improvement was not demonstrated. The
audits did not isolate a unique cause of this small regression; weaker foreground
supervision remains a mechanism-based concern rather than a proven explanation.

**Decision:** Do not carry forward this target replacement. For the next loss
experiment, preserve native foreground classification and test **relative box
ordering as an additional objective**, rather than lowering positive targets.

<details>
<summary>Evidence: quality-target results and diagnostic limits</summary>

The IoU target uses the refined box clipped to the image boundary. Shared
features still couple classification and localization, so detaching the target
does not guarantee unchanged boxes or ordinary-case performance.

| Full-validation metric | Native control | Quality targets |
| --- | ---: | ---: |
| Macro AP50:95 | **46.11** | 45.93 |
| Macro AP75 | **46.69** | 46.55 |
| Macro AR100 | **54.18** | 54.08 |

ChimpACT AP fell **0.09 pp** and PanAf **0.27 pp**. These are single-seed,
historical-control results; the small decreases do not establish that every
quality-aware loss would fail.

Training-mode proposal/target probes exposed additional complications: a refined
box's best-matching animal can differ from its original assignment, and appended
ground-truth proposals and stochastic proposal sampling affect which examples
receive supervision. Fresh probes describe the audited checkpoint, not every
proposal seen during historical training. The AP table also cannot establish
that FP/precision was preserved. Finally, the changed objective has a different
loss scale; a lower raw training loss would not establish better detection.

[Quality-target notebook](notebooks/mobilenet_boxquality.ipynb) ·
[Full-validation results](docs/detector_metrics_review/evidence/e16_quality_ce.csv) ·
[Loss implementation](notebooks/video_pipeline/mobilenet_boxquality.py).

</details>

#### 4.7.4 Can an additional ranking loss promote tighter boxes?

**Problem and hypothesis:** The quality-target test did not establish a gain,
and it changed the pressure to recognise foreground. Could we retain that native
recognition objective while directly teaching the narrower preference we wanted:
**a tight box should outrank a poorer competitor for the same chimp**?

**Loss change — preserve the native objective and add ranking:**

$$
\begin{aligned}
\mathcal{L}^{\mathrm{before}} &= \mathcal{L}_{\mathrm{native}} \\
\mathcal{L}^{\mathrm{after}} &= \mathcal{L}_{\mathrm{native}}+\lambda\mathcal{L}_{\mathrm{rank}} \\
\ell_{\mathrm{rank}} &= \max\!\left(0,\ m+\operatorname{stopgrad}(s_{\mathrm{loose}})-s_{\mathrm{tight}}\right)
\end{aligned}
$$

Here $s$ is the **chimp-minus-background logit**, not a probability; $m=0.2$
is the required margin. $\mathcal{L}_{\mathrm{rank}}$ averages these pair penalties
within each image and then across the batch, with zero for images without pairs.
The weight $\lambda$ ramps from zero to **0.02**. Native classification,
box-regression and proposal losses remain intact.

**Why this might help:** The extra penalty is active when
$s_{\mathrm{tight}} < s_{\mathrm{loose}}+m$, directly targeting the ordering
needed for the tighter box to survive selection. Unlike the previous experiment,
positive classification targets remain 1. The `stopgrad` on the loose score means
the auxiliary term **promotes the tight candidate instead of directly demoting
its competitor**. Geometry and pair selection are also detached. Shared features
can still change other outputs, so this is a safeguard rather than a guarantee.

Pairs are restricted to overlapping foreground proposals for the same animal,
with a clear IoU difference. The warm-up, small weight and pair restrictions aim
to limit disruption of ordinary detection. No extra head is used at inference.

**Finding:** Macro AP50:95 changed **46.11 → 46.16 (+0.06 pp)** from unrounded
scores; AP75 changed **46.69 → 46.59**. A postmortem found **no consistent score-ordering
improvement even on training examples**. Of 42 audited validation targets losing
accurate boxes, only **20** had a pair satisfying reconstructed eligibility rules.
The loss was active, but it did not demonstrate that it corrected enough relevant
competitors to improve the final detector.

**Decision:** Do not adopt this loss as a demonstrated upgrade or assume a larger
weight will solve the problem. Broader pair coverage and missing accurate
candidates are separate next hypotheses. The experiment tests one conservative
ranking design, not whether all ranking supervision is ineffective.

<details>
<summary>Evidence: ranking safeguards and mechanism postmortem</summary>

The penalty becomes zero once the tight score exceeds the loose score by the
required margin. Native losses continue to train both candidates even though
the auxiliary term detaches the poorer competitor's score.

The weight is zero for epochs 1–2, 0.01 at epoch 3, then 0.02. Eligible pairs
share an assigned animal and agree with their refined best match; both have
IoU ≥0.50, the tighter box has IoU ≥0.75, the quality gap is ≥0.10, and mutual
box overlap exceeds the NMS threshold. Proposals appended directly from ground
truth are excluded. At most one pair per animal is used. These gates reduce
ambiguous supervision but can exclude harmful cross-animal or background-like
competitors.

**What the postmortem found:**

- **Ordering did not consistently improve.** On comparable training targets,
  correct ordering fell **71.88 → 67.19%** on ChimpACT (64 targets) and
  **60.47 → 55.81%** on PanAf (43). Validation changes were mixed. A simple
  “learned it on train, failed to transfer” explanation was unsupported.
- **The term was active.** Six of eight fresh no-update probe batches had a
  nonzero ranking term. Among active batches, the median auxiliary/native
  classification-head gradient-norm ratio was **13.1%**. Activity alone does not
  establish useful correction.
- **Coverage was limited.** Only **20/42** audited targets losing accurate boxes
  had an inference-time pair meeting reconstructed gates. This is checkpoint-time
  eligibility, not evidence that those pairs were sampled during training.
  Other failures had no accurate candidate to promote.

AR100 increased **54.18 → 54.74**, but this did not translate into better overall
ranked localization. These are small diagnostic samples, not population-wide
causal estimates. They support separating candidate quality, pair coverage and
suppression before choosing another intervention.

[Ranking experiment and audit](notebooks/mobilenet_experiment_rankingloss.ipynb) ·
[Full-validation results](docs/detector_metrics_review/evidence/e19_ranking.csv) ·
[Ranking implementation](notebooks/video_pipeline/mobilenet_ranking_experiment.py).

</details>


### 4.8 Can informative frames preserve performance with less training?

**Purpose:** Reduce repeated training exposure while retaining detection quality,
especially on deployment-relevant ChimpACT. Test whether informed selection does
better than simply reducing the budget randomly.

**Method:** Build a training-only temporal-redundancy inventory, then compare
full control with **75%-budget random and informed selection**. Both reduced arms
share source, recording and condition quotas. Informed selection refreshes a core
of distinct visual groups each epoch and retains random exploration. All arms
completed 25 epochs; full validation still ran every epoch.

| Run | Optimiser updates | Macro AP50:95 | ChimpACT AP | PanAf AP | Recorded work hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical full control | 23,850 | **46.11** | **38.55** | 53.66 | 8.60 |
| Reduced random | 17,875 | 44.40 | 35.71 | 53.09 | **4.22** |
| Reduced informed | 17,875 | 45.76 | 37.58 | **53.93** | 8.48 |

**Finding:** Informed selection recovered **1.36 AP points versus reduced random**,
but its **0.97 pp ChimpACT loss** exceeded the predeclared 0.50 pp safeguard.
It used **25.1% fewer updates**, yet did not demonstrate comparable wall-time
savings. A broad runtime slowdown, rather than selection overhead, affected the
informed run.

**Decision:** Retain the selection method as a promising efficiency option to
retest, not an equivalent replacement for full training. A future run needs both
retained source-specific performance and a controlled runtime check. The random
arm's shorter time alone does not compensate for its accuracy loss.

<details>
<summary>Evidence: selection rules, coverage and the timing postmortem</summary>

The CPU inventory inspected all **20,326 training frames**, using low-resolution
scene/chimp appearance, hashes, box geometry and a two-second temporal locality
limit. Under strict similarity gates, **14.8% of ChimpACT / 30.7% of PanAf** frames
were candidate-redundant. Similarity does not certify that an image is disposable;
repeat frames can still produce useful updates with changing weights/augmentation.

The original sampler drew **15,264 presentations / 954 updates per epoch**, with
equal sources and replacement. Reduced arms used **11,440 / 715**, selecting
without replacement within shared recording/count-overlap/size/edge quotas.
For informed selection, up to 80% of each quota comes from distinct strict visual
groups, with a random representative per group; remaining slots sample other
frames randomly. Selections and representatives refresh each epoch. This is not
model-error mining or the earlier equal-recording sampler.

All **16 ChimpACT / 121 PanAf training components** appeared in all arms. Across
25 epochs, informed selection saw all but two ChimpACT frame IDs and every PanAf
frame ID. The reduction mostly removed repeat presentations, rather than entire
videos. It increased mean distinct visual groups per epoch versus random:
**5,151 → 5,489 on ChimpACT; 4,363 → 4,724 on PanAf**. More visual-group coverage
helped relative to random, but did not prove preserved learning value. Fewer
updates before epoch-based learning-rate changes also confound content and
optimisation volume.

Recorded work sums training and validation, excluding pauses. Informed selection
took only **9.54 seconds total**; its slow stretch affected training, validation
and CPU-only scoring by about **4.8–4.9×**. Later matched probes measured about
**0.372 seconds/update for both reduced arms**. The precise environmental trigger
remained unresolved; these logs do not justify blaming the selection algorithm
or promising 25% less end-to-end time. Inventory/preparation cost is additional
and can be amortised if reused.

[Budget notebook](notebooks/mobilenet_experiment_budget.ipynb) ·
[Training-only inventory](notebooks/video_pipeline/mobilenet_training_redundancy.py) ·
[Selection implementation](notebooks/video_pipeline/mobilenet_budget_experiment.py) ·
[Accuracy](docs/detector_metrics_review/evidence/e22_budget_accuracy.csv) ·
[Exposure](docs/detector_metrics_review/evidence/e22_budget_exposure.csv) ·
[Timing diagnosis](docs/detector_metrics_review/evidence/e23_timing_diagnosis.json).

</details>

### 4.9 Can domain-specific augmentation help difficult zoo scenes?

**Purpose:** Improve obstruction, lighting and overlap robustness without adding
epochs, while checking that ordinary cases and overall performance do not regress.
The preceding audits suggested multiple bottlenecks; augmentation was a new
hypothesis, not a proven consequence or cure for the ranking result.

**Method:** Three collaborators used the same portable notebook with original
pretrained initialization, sampler, native losses and 25-epoch budget. Only the
augmentation arm changed:

| Arm | Project-specific change | Annotation safeguard |
| --- | --- | --- |
| Obstruction | Branch/foliage-shaped synthetic occluders within eligible chimp boxes. | Limit geometric coverage and protect box extrema; retain original targets. Box coverage is not measured visible-body occlusion. |
| Lighting | Smooth spatial shadow/gain fields and mild gamma variation. | Preserve geometry and boxes. |
| Overlap + appearance | Paste from eight reviewed **training-derived** chimp cutouts, plus mild appearance variation. | Check placement/coverage, preserve original labels and add the pasted chimp's box. This is a combined intervention. |

<details>
<summary>Examples: what the three augmentations actually changed</summary>

![Actual augmentation-code previews: original training views beside synthetic obstruction, lighting changes, and chimp paste plus appearance changes](docs/readme_assets/detector/augmentation_training_examples.png)

*Saved outputs from the augmentation code on training frames. Left: the shared
resize/flip view; right: the same view with the specified augmentation. Cyan
boxes retain the original chimp labels; yellow marks the pasted chimp's new
label. These are training labels, not model predictions.*

The obstruction example adds a synthetic brown occluder; the lighting example
shows the deliberately mild spatial illumination change. The overlap row uses
the **same focused crop on both sides** to make the small pasted chimp visible;
its accompanying appearance adjustment is also retained. These previews explain
the interventions, not their effectiveness on severe real-world occlusion.

Preview generation forces augmentation attempts for inspection. Actual training
application rates are reported in the evaluation evidence below.
[Preview sources and metadata](docs/readme_assets/detector/augmentation_examples.json).

</details>

**Evaluation:** First use **full validation** for overall and source AP. Then
separately compare each variant with control on real reviewed examples of its
intended difficulty and fixed synthetic challenges, using the same images and
matching policy for all models. Count recovery of affected **original chimps**
separately from newly pasted donors. Synthetic success alone is not evidence of
real-world transfer.

| Augmentation | Macro AP50:95 | Change vs control | ChimpACT change | PanAf change | Intended real targets detected: control → variant |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 46.11 | — | — | — | Reference below |
| Obstruction | 45.61 | −0.49 pp | −0.47 pp | −0.51 pp | 7 → 9 / 20 |
| Lighting | 46.14 | +0.03 pp | −0.36 pp | +0.43 pp | 7 → 9 / 16 |
| Overlap + appearance | 46.18 | +0.07 pp | +0.58 pp | −0.43 pp | 15 → 16 / 31 |

**Finding:** The small reviewed real panels showed some recoveries, but no clear
overall AP improvement was established. Real target counts use respectively
18 / 11 / 17 selected frames, confidence ≥0.50 and one-to-one IoU ≥0.50. They
are not representative population effect sizes. Changes are calculated from
unrounded scores, so rounded table entries may differ by 0.01 pp.

**Decision:** Do not claim augmentation solved generalisation or that all three
arms improved the model. The team deployed the overlap/appearance variant as
MobileNet 2. Its ChimpACT point gain offers a **retrospective, conditional
rationale** for zoo use, with a PanAf trade-off; RF-DETR remains the stronger AP
alternative. Deployment is not proof that the small gain is reliable.

<details>
<summary>Evidence: real versus synthetic challenges, operating counts and annotated examples</summary>

Each arm used **381,600 presentations / 23,850 updates**. Measured augmentation
exposure was obstruction **23.67%**, lighting **29.98%**, and overlap-arm any
augmentation **40.33%** (paste 14.82%, appearance 29.99%; categories overlap).
Different GPUs prevent a controlled training-time ranking across the three runs.

The following are **separate panels**, not matched real/synthetic populations.
AP uses all native targets in each evaluated frame, not just the focus difficulty;
it therefore differs from the targeted detection-count denominator. Synthetic
AP includes pasted donors where present.

| Difficulty / corresponding model | Real original targets: control → model | Real panel AP50:95 | Synthetic original targets: control → model | Synthetic panel AP50:95 |
| --- | --- | --- | --- | --- |
| Obstruction | 7 → 9 / 20; 18 frames | 41.58 → 42.26 | 34 → 38 / 40; 40 frames | 59.01 → 69.71 |
| Lighting | 7 → 9 / 16; 11 frames | 36.70 → 41.51 | 34 → 35 / 41; 41 frames | 58.76 → 59.47 |
| Overlap + appearance | 15 → 16 / 31; 17 frames | 31.95 → 33.60 | 31 → 35 / 39; 39 frames | 28.35 → 53.19 |

Pasted chimp recovery was **2/39 → 33/39**, versus only **31/39 → 35/39** for
affected original chimps. Thus much of the synthetic count gain was learning to
detect donors, not resolving real overlap; this is not a decomposition of AP.
Real overlap recovery at stricter IoU 0.75 remained **4/31 → 4/31**. A reviewed
ordinary-case example also regressed **4/4 → 3/4** at IoU 0.50. The comparison
includes regressions alongside gains.

Lighting had a broader proxy result: on dim PanAf frames it gained **2.42 AP pp**
(2,540 frames / 11 recordings), but bright frames lost **1.41 pp** (6,725 frames).
Brightness is not a human-confirmed visibility label, and this did not establish
a benefit in dim ChimpACT zoo scenes.

**Full-validation operating check for the deployed overlap/appearance variant:**
confidence 0.50, match IoU 0.50, same cache evaluator. Compare within this table.

| Source / model | Recall | Precision | TP | FP |
| --- | ---: | ---: | ---: | ---: |
| ChimpACT / control | 64.88 | 74.25 | 4,515 | 1,566 |
| ChimpACT / overlap + appearance | 65.24 | 74.40 | 4,540 | 1,562 |
| PanAf / control | 80.91 | 89.51 | 17,652 | 2,068 |
| PanAf / overlap + appearance | 79.47 | 89.88 | 17,338 | 1,952 |

The small ChimpACT point gain comes with lost PanAf recall. Its paired
recording-bootstrap recall-change interval was **−0.71 to +1.04 pp**, including
zero and based on just three ChimpACT validation components. This measures
recording-sampling uncertainty, not variation across training seeds.

![Selected real validation examples: paired control and augmentation predictions against the same target ground truth, including gains and an overlap/log regression](docs/readme_assets/augmentation_real_cases.png)

*Same frame/crop within each column, unchanged exposure. Orange: focus target
ground truth; dashed green: qualifying prediction; grey: retained box below
confidence 0.50, not a counted detection. Scores/IoUs are labelled. Matching uses
all native ground truth, although only the focus target is drawn. These are
outcome-selected illustrations with confounds, not estimates of frequency or
independently certified pure-difficulty cases.*

[Training notebook](notebooks/mobilenet_augmentation.ipynb) ·
[All-model comparison notebook](notebooks/mobilenet_augmentation_comparison.ipynb) ·
[Full-validation AP](docs/detector_metrics_review/evidence/e24_augmentation_ap.csv) ·
[Real/synthetic panels](docs/detector_metrics_review/evidence/e25_real_synthetic.csv) ·
[Operating counts](docs/detector_metrics_review/evidence/e24_derived_counts.csv) ·
[Exposure](docs/detector_metrics_review/evidence/e24_actual_augmentation.csv).

</details>

### 4.10 In the app: which detectors and why

**Purpose:** Offer the initial reference, a compact comparison model, an
accuracy-oriented alternative and the final augmentation experiment through the
same video-review workflow.

**Finding:** RF-DETR remained the strongest AP reference. MobileNet provided the
practical platform for repeated diagnostics/training experiments; its final
overlap/appearance variant showed a small ChimpACT gain with a PanAf trade-off.
The deployed choices therefore represent different roles, rather than four
equivalent or progressively better models.

**Decision:** Keep four detector options in the cloud configuration, using the
shared IoU tracker. MobileNet retains native hard NMS; the quality head,
quality-target loss, ranking loss and Soft-NMS were not adopted in its final
augmentation recipe.

| App option | Why it is offered | Supporting development evidence |
| --- | --- | --- |
| **Faster R-CNN ResNet-50 FPN (initial baseline)** | Show the starting supervised detector and its limitations. | Historical baseline: **56.10% recall** at confidence 0.85 on 372 ChimpACT frames; not directly comparable with later merged AP. |
| **Faster R-CNN MobileNetV3-Large FPN — overlap + appearance** | Retain the targeted zoo-scene experiment on the efficient detector architecture. | Macro AP **46.18 versus 46.11 control**; ChimpACT **+0.58 pp**, PanAf **−0.43 pp**. No reliable overall gain established. |
| **YOLO26n** | A compact single-stage comparison option for the same application. | The seven-recipe benchmark measured macro AP **45.31** and median detector-call time **22.24 ms**. It was not the accuracy winner. |
| **RF-DETR Small** | An accuracy-oriented alternative to the MobileNet investigation path. | The strongest benchmark recipe reached **69.14 macro AP**. That score belongs to the crop/EMA reference, not a newly verified evaluation of the served checkpoint. |

These are **development results**, not an accuracy certificate for the live
application. The MobileNet control's **20.07 ms** benchmark is not a new timing
measurement of the served augmentation weights. Detector-call latency also
excludes decoding, tracking, classification and export.

<details>
<summary>Evidence: configured runtime, model lineage and verification boundaries</summary>

The [cloud registry](deployment/space/models.json) enables these four detectors.
It sets confidence **0.85 for the initial baseline / 0.50 for the other three**,
IoU tracking threshold **0.30**, and a maximum of **five missed frames**. Detection
and tracking are configured on every frame. These cutoffs are not calibrated to
the same FP rate, so the demo is not a matched-FP detector comparison.

The team identifies the MobileNet asset as the overlap/appearance checkpoint;
the cloud registry now describes overlap augmentation. Exact served checkpoint
hashes still need to be reconciled with the experiment manifests before assigning
benchmark scores to live assets. The local `UI/models.json` retains an older
pose-detector configuration; it does not establish that a fresh local checkout
already exposes the same four cloud options.

The shared app tracker is IoU, even though the earlier tracker study also tested
ByteTrack and OC-SORT. Grounding DINO belongs to early feasibility work and is not
one of these configured cloud detectors. The original MobileNet control and the
other augmentation arms remain evaluation references. No detector-only result
establishes behaviour-classification accuracy or the quality of the complete
deployed pipeline.

[Detector adapters](UI/detector_runtime.py) ·
[Seven-recipe comparison](notebooks/detector_model_comparison.ipynb) ·
[Augmentation comparison](notebooks/mobilenet_augmentation_comparison.ipynb).

</details>

### 4.11 Extensions and future work

The remaining work follows from **missing accurate candidates, limited ranking
coverage, weak transfer to real difficult cases and uncertain practical cost**.
The table distinguishes completed diagnostics/prototypes from follow-ups that
have not demonstrated an improvement. Several directions reuse the existing
training data; they do not depend on simply collecting more frames or increasing
the epoch count.

| Limitation found | Why it remains open | Next step | Cost / scalability |
| --- | --- | --- | --- |
| **Some animals have no accurate box before final selection.** Ranking cannot promote a missing candidate. | Tracing located the failure; no controlled proposal/refinement training intervention followed. | Separate proposal coverage from refinement failure by size/overlap. Test the implicated stage, such as proposal matching/coverage or box-regression supervision, one change at a time. Check pre-NMS IoU-0.75 opportunity, AP75, recall and FPs. | Reuse cached traces to shortlist a change before training. More proposals or extra refinement can increase memory and inference work. |
| **Ranking gates covered only 20/42 audited targets losing accurate boxes; ordering did not consistently improve.** | This was one conservative same-animal ranking design, not a completed search over quality objectives. | Audit actual training-pair coverage first. Test assignment-aware supervision that includes relevant excluded competitors while protecting genuine neighbouring chimps. Preserve native foreground learning; require ordering improvement before a full run. | Cap pairs per animal/image to bound cost. Broader supervision risks harmful gradients; a larger weight alone is not justified. |
| **Synthetic gains transferred weakly to real obstruction/overlap.** Real overlap recall at IoU 0.75 stayed **4/31 → 4/31**. | No severity ablation established the right augmentation strength; only eight reviewed paste cutouts were used, and paste/appearance were bundled. | Test more varied **training-derived** occluders/cutouts and controlled strengths with label/visibility checks. Separate paste from appearance, and score original animals separately from donors. Include ordinary-case controls. | Mainly asset review and CPU augmentation cost; no extra inference network. Stronger occlusion can make labels ambiguous or damage ordinary cases. |
| **Informed selection recovered performance but missed the ChimpACT safeguard and did not demonstrate wall-time savings.** | A sampler prototype exists; its timing was affected by a broad slowdown, and fewer updates also changed exposure before the epoch-based learning-rate drop. | Rebenchmark controlled runtime, then test a less aggressive reduction or revised diversity quotas. Examine learning-rate milestones in update counts as a separate ablation. Require retained ChimpACT AP and total measured time. | Cached inventory can be reused. Selection is cheap, but preparation and unchanged validation cost must be included. |
| **The app processes every frame; detector benchmarks are not end-to-end speed measurements.** | The comparison adapter currently loops over frames individually; batching/precision/cadence changes were not evaluated through the full app. | Test batched inference and reduced precision with output/quality checks. Only test lower detection cadence with explicit tracking/crop handling between detections. Measure total video time, misses, FPs, ID errors and downstream behaviour quality. | Batching uses more memory; reduced cadence can save work but creates tracking/crop gaps unless the pipeline is adapted. |
| **The stronger RF-DETR reference is more accurate than the compact experimental detector.** | Teacher–student distillation is a possible additional extension, not an implemented or evaluated detector experiment. | Test whether RF-DETR features or soft predictions can supervise a compact student alongside ground truth, using **training frames only**. Compare against the same student trained without distillation. | Extra teacher/cache cost during training; an unchanged student architecture need not add inference work. Teacher mistakes may transfer. |
| **Small gains are uncertain across recordings and real difficulties.** ChimpACT validation has only three recording components. | Reviewed panels illustrate mechanisms; they are not representative difficulty cohorts or independent final tests. | Build a fixed, reviewed cohort from existing development frames, including ordinary cases. Use paired recording-level uncertainty and repeat seeds for finalists. Reserve new independent recordings, if available, for a frozen final assessment. | Reviewing/caching can precede retraining. Repeated seeds multiply training cost; new-site annotation is a separate longer-term requirement. |

**Priority:** use the existing traces and reviewed real cases to choose between
candidate/refinement work and a better-targeted augmentation test. Check ranking
eligibility before proposing another ranking run. Keep the tested Soft-NMS result
as a decision to retain hard NMS, rather than a required unfinished experiment.

Zoo-relevant augmentation is legitimate when assets come from training data and
settings are chosen on development data; it does not demonstrate generalisation
by itself. Both sources and ordinary cases must still be checked. The inspected
ChimpBehave external set has already informed development, so it cannot serve as
a fresh untouched final test.


<details>
<summary>What the evidence does not yet establish—and which measurements matter next</summary>

| Remaining question | Existing evidence / missing check | Why it matters |
| --- | --- | --- |
| What are the additional false positives? | Totals are available; a recording-stratified classification of extras into duplicates, background and localization errors is missing. | Different FP causes need different interventions; a count alone cannot explain the mechanism. |
| Did small AP differences reliably improve real difficulties? | Selected real/synthetic panels and some recording-bootstrap recall intervals exist; representative reviewed difficulty cohorts, a completed paired AP bootstrap and repeated training seeds are missing. | The 0.03–0.07 pp macro changes cannot support a significance or robust-improvement claim. |
| Does informed selection save practical time? | Update savings, logged work and short matched probes exist; a controlled complete runtime rerun is missing. | Include preparation/selection and unchanged validation cost before claiming an end-to-end speedup. |
| Can historical loss/AP curves be reconstructed? | Initial baseline AP50:95 and original MobileNet epoch-wise validation loss were not saved. | A new evaluation could score a checkpoint today; it cannot recreate an unrecorded historical progression. |

These are bounded follow-up checks, not reasons to repeat every completed run.
The established contribution is the controlled comparisons and mechanism-driven
diagnosis—including conditional benefits and unsuccessful interventions—rather
than a claim that every stage raised accuracy. The inspected ChimpBehave external
set informed later development, so it is no longer an untouched final holdout.

</details>

[↑ Back to contents](#contents)

## 5. Classifier development

For every tracked chimp, the classifier looks at a **0.8-second clip of that chimp** and names **one of 16 behaviours**. The app's default, frozen **PriVi** video features with a **logistic-regression** head, scores a cross-validated macro-F1 of **24.9** (95% interval 17.0–29.3) over 19 development recordings and **15.7** on four held-back test recordings (**12.8** with the app's 8.4-second smoothing). Three other classifiers are offered in the app for different speed and accuracy trade-offs.

![Classifier v3 pipeline: tracked chimp, 16-frame clip with one square crop, frozen PriVi backbone, averaged features, logistic regression, 8.4 s smoothing per chimp](docs/readme_assets/classifier/cls_pipeline.png)

**How scores are read.** Macro-F1 averages the F1 of the 16 behaviours, so a rare behaviour counts as much as resting; always predicting "resting" scores **1.9** on validation. Scores use a 0–100 scale and differences are in percentage points. Intervals are 95% bootstrap intervals over **recordings** (2,000 resamples), or over chimp-tracks on test, which has only four recordings. A difference is called **reliable** only when its whole interval is on one side of zero. The early experiments were multi-label (23 behaviours, macro AP) on a small subset; their numbers are not comparable with the v3 macro-F1.

<details>
<summary>Timeline of the classifier work</summary>

![Gantt timeline from September to November 2026: early PriVi work, the per-chimp classifier and label-ID fix, head experiments, the data rebuild, classifier v3 and the app](docs/readme_assets/classifier/cls_timeline.png)

</details>

### 5.1 Early exploration: input, layer and head

**Earlier joint exploration: explicit social context.** Our early fusion
implementation included the number of other chimps, nearest-neighbour distance,
nearby-chimp count and bounding-box overlap. These features could provide useful
context for recognising social behaviours.

**Why they were not carried forward — retrospective rationale:** After separating
detector and classifier development, we prioritised a consistent comparison of
visual representations. Counts and distances depend on surrounding detections,
so missed animals or inaccurate boxes could distort these inputs. Proximity alone
also does not establish an interaction. Their benefit was not established under
the final evaluation protocol, so they were not included in the deployed classifier.
[Early social-context implementation](notebooks/exploration/fusion_baseline.py).

**Visual classifier experiments:**

**Purpose:** Find a workable prediction unit, PriVi layer and head on a small multi-label ChimpACT subset (4,633 / 718 / 697 clips, 23 behaviours, the official split).

**Finding:** One crop per chimp, PriVi's last layer, the crop without whole-scene features and a simple head held up. Two problems surfaced: head rankings on the small validation split did not hold on test, and the official split let test recording days leak into training.

**Decision:** Carry the per-chimp crop, layer 23 and a simple head into v3, and rebuild the data so whole recordings are kept apart ([Chimp Merge v3](#36-splits-leakage-precautions-and-evaluation-roles)).

<details>
<summary>Evidence: layers, scene context, heads and the recording-day leak</summary>

| Question | Result (macro AP) | Kept |
| --- | --- | --- |
| Whole video or one chimp? | A whole-video baseline gives one answer per clip, which is wrong when chimps do different things | One crop per tracked chimp |
| Which PriVi layer? \* | Validation: layer 7 **18.9**, layer 15 **24.4**, layer 23 **25.1** | Layer 23 (last) |
| Add whole-scene features? \* | Validation: crop only **25.1**, crop + scene **23.6** | Crop only |
| Attentive head vs linear (3 seeds) | Test: linear **26.8 ± 1.0**, attentive **23.6 ± 3.3**; well-supported 34.3 vs 29.3; 25.6k vs 220.8k parameters; ~0.2 vs ~57 minutes per run | Simple head |
| 16 heads and poolings (phases A and B) | Validation and test rank them differently (figure below) | Simple head |

\* Run on 19–21 October, before the label-ID fix reached these notebooks (raw ChimpACT behaviour IDs are 0-based, the action list is 1-based). Treat them as indicative. Outputs of the first per-chimp classifier were removed for the same reason; every later experiment uses corrected labels.

The attentive head helped the fine-contact behaviours, grooming **+6.4** and being groomed **+7.5** test AP points, but lost on nursing (−26.3), being carried (−19.4) and embracing (−15.7), and its gap to linear is within the seed spread.

![Sixteen pre-v3 heads: validation versus test macro AP; the ranking changes between the two](docs/readme_assets/classifier/cls_prev3_heads.png)

*The ensemble led validation (40.6) but scored 34.5 on test; the MLP went 36.6 → 37.5. Ordered and time-shuffled temporal Transformers both scored 42.0 on validation, so time order added nothing.*

**Phase C** ranked the heads fairly with 5-fold cross-validation grouped by recording day: temporal Transformer **26.8**, MLP **26.8**, temporal CNN **26.5**, logistic regression **23.5**. Its main finding was a data problem: training on train + validation gave **59.5** test AP against **38.4** on train only, because validation and test share 9 recording days and 97% of test clips then came from days seen in training (61% otherwise). This led directly to the recording-disjoint rebuild.

[Layer ablation](notebooks/privi_layer_ablation.ipynb) · [scene context](notebooks/privi_local_global_context.ipynb) · [attentive vs linear](notebooks/privi_baseline_attentive_head_v2.ipynb) ([metrics](notebooks/work/privi_baseline_attentive_head_v2_artifacts/metrics_summary.csv), [per class](notebooks/work/privi_baseline_attentive_head_v2_artifacts/per_class_ap.csv)) · [phase A](notebooks/privi_classifier_comparison_phase_a.ipynb) · phase [B](https://github.com/thisisangelz/AAI3001-CV-DL-Project/blob/post_hurdle/notebooks/privi_classifier_comparison_phase_b.ipynb) and [C](https://github.com/thisisangelz/AAI3001-CV-DL-Project/blob/post_hurdle/notebooks/privi_classifier_comparison_phase_c.ipynb) with saved outputs (`post_hurdle` branch).

</details>

### 5.2 Classifier v3: one behaviour per 0.8-second clip

**Purpose:** Define a single-label task on recording-disjoint data that the app can reproduce exactly.

**Finding:** 85.5% of windows already carry exactly one of the 16 behaviours; a fixed priority resolves the rest. Development uses **39,395 windows from 19 recordings (663 chimp-tracks)**; test uses **7,067 windows from 4 recordings (128 chimp-tracks)**. Class sizes differ 80-fold.

**Decision:** Train and evaluate on these windows with balanced class weights and macro-F1; the app cuts clips the same way, and a test checks it.

<details>
<summary>Evidence: clip design, labels and class counts</summary>

- **Clip:** 16 frames from 0.40 s before to 0.35 s after the labelled frame (nearest frame, ties to the earlier one), windows 0.4 s apart along each track.
- **Crop:** one square crop for all 16 frames: the union of the chimp's boxes over the window, longest side × 1.3 (15% padding per side), resized to 224 × 224. A fixed crop keeps the chimp's own movement visible. A [crop-review page](tools/v3_alignment_review.py) checked the crops sit on the right chimp before any training.
- **One label:** the priority rule and the 516 dropped training windows are described in [dataset preparation](#33-how-we-prepared-and-used-each-source). Labelling mutual grooming as "grooming" instead of dropping it changed validation macro-F1 by −1.2 to +0.3 and lowered "being groomed" for VideoMAE-B (20.6 → 12.7), so it stays dropped ([comparison](docs/classifier_review/evidence/c02_mutual_grooming_comparison.csv)).
- **The app matches training:** `UI/v3_classifier.py` picks the same 16 frames as all 46,978 v3 windows and its smoothing matches the smoothing study ([classifier input-parity test](tests/test_v3_classifier_app.py)). Run it from the repository root with `python -m unittest discover -s tests -p test_v3_classifier_app.py`. During integration, app-cut clips gave PriVi features within a median 0.05% of the stored training features (same top class on 24 of 24 windows checked); that one-off check was not saved.

![Six of the 16 frames of three validation clips (moving, grooming, eating), each with one fixed square crop](docs/readme_assets/classifier/cls_clip_frames.png)

Windows / chimp-tracks / recordings per behaviour. \* = fewer than 5 chimp-tracks or 2 recordings in that split: scores there are anecdotal.

| Behaviour | Train | Validation | Test |
| --- | --- | --- | --- |
| resting | 10,383 / 222 / 14 | 1,177 / 36 / 2 | 2,723 / 54 / 4 |
| solitary object playing | 4,322 / 98 / 15 | 1,263 / 31 / 3 | 1,417 / 38 / 4 |
| embracing | 2,932 / 52 / 9 | 224 / 5 / 2 | 139 / 8 / 2 |
| playing | 2,443 / 54 / 7 | 117 / 10 / 2 | 543 / 16 / 2 |
| eating | 2,112 / 40 / 6 | 648 / 15 / 2 | 221 / 4 / 3 \* |
| sleeping | 1,999 / 33 / 5 | 294 / 3 / 1 \* | 449 / 9 / 2 |
| touching | 1,956 / 66 / 15 | 429 / 15 / 3 | 311 / 16 / 3 |
| grooming | 1,804 / 32 / 6 | 392 / 4 / 1 \* | 302 / 5 / 2 |
| being groomed | 1,501 / 29 / 6 | 588 / 6 / 1 \* | 293 / 5 / 2 |
| moving | 940 / 97 / 14 | 659 / 41 / 2 | 341 / 24 / 4 |
| nursing | 614 / 7 / 3 | 294 / 3 / 2 \* | 68 / 2 / 1 \* |
| being nursed | 528 / 7 / 3 | 196 / 2 / 1 \* | 68 / 2 / 1 \* |
| climbing | 445 / 39 / 9 | 124 / 9 / 1 \* | 123 / 9 / 3 |
| manipulating object | 417 / 14 / 9 | 123 / 4 / 2 \* | 17 / 2 / 2 \* |
| carrying | 210 / 12 / 4 | 117 / 5 / 1 \* | 28 / 3 / 1 \* |
| being carried | 128 / 8 / 3 | 16 / 3 / 1 \* | 24 / 3 / 1 \* |

[Class support](docs/classifier_review/evidence/c02_class_support.csv) · [window and label code](notebooks/video_pipeline/v3_windows.py) · [manifest](notebooks/work/privi_v3_phase_a_artifacts/manifest/meta.json).

</details>

### 5.3 Choosing a backbone: three validation recordings were not enough

**Purpose:** Compare eight frozen pretrained backbones with the same heads, to choose the features and decide what to fine-tune.

**Finding:** The ranking on the three validation recordings did not hold on test: PriVi went from 1st to 5th and MViT-v2-S from 5th to 1st. Cross-validation over the 19 development recordings ranks **PriVi first at 24.9 [17.0, 29.3]**, reliably ahead of every backbone except MViT-v2-S (+5.0 [−0.5, +10.0]). PriVi beats **V-JEPA ViT-L, the same network with general-video pretraining, by +4.5 [+1.2, +7.2]**.

**Decision:** Every later choice uses cross-validation over recordings. Frozen PriVi + logistic regression becomes the reference and the app default. VideoMAE-B and MViT-v2-S, the strongest backbones small enough to fine-tune on a T4, go to fine-tuning.

![Cross-validated macro-F1 of eight frozen backbones with 95% intervals over recordings; PriVi leads](docs/readme_assets/classifier/cls_cv_leaderboard.png)

<details>
<summary>Evidence: the eight backbones, validation vs test vs cross-validation, and cost</summary>

Features were extracted once for all 46,978 windows. Cross-validation pools the 19 development recordings into **4 folds of recordings, repeated with 3 different partitions**; every fold contains all 16 behaviours, each model is trained on three folds and scored on the recordings of the fourth, and settings (such as the logistic-regression strength C) are chosen inside the cross-validation.

| Backbone | Type | Pretrained on | Params (M) | ms per clip (T4) | Validation, best head | Test, that head | CV, best head | Ranks val / test / CV |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **PriVi ViT-L** | video transformer | primate video (V-JEPA continued on primate footage) | 305.5 | 89 | **26.4** | 11.9 | **24.9** logreg | 1 / 5 / **1** |
| V-JEPA ViT-L | video transformer | ~2 M general videos | 305.5 | 96 | 23.9 | 14.3 | 20.4 logreg | 3 / 2 / 2 |
| VideoMAE-B | video transformer | Kinetics-400 | 86.2 | 33 | 24.1 | 9.7 | 20.1 MLP | 2 / 7 / 3 |
| MViT-v2-S | video transformer | Kinetics-400 | 34.2 | 49 | 19.8 | **15.4** | 19.9 logreg | 5 / **1** / 4 |
| X3D-M | 3D CNN | Kinetics-400 | 2.1 | 59 | 20.2 | 12.0 | 18.1 logreg | 4 / 4 / 5 |
| DINOv2 ViT-B/14 | image transformer, per frame | 142 M images | 86.6 | 69 | 17.6 | 13.8 | 17.4 logreg | 6 / 3 / 6 |
| R(2+1)D-18 | 3D CNN | Kinetics-400 | 31.3 | 12 | 14.9 | 11.9 | 17.3 logreg | 8 / 6 / 7 |
| MobileNetV3-Large | image CNN, per frame | ImageNet | 3.0 | 6 | 15.8 | 7.5 | 14.8 logreg | 7 / 8 / 8 |

- **Only one backbone is primate-pretrained.** V-JEPA ViT-L has the same architecture, input and layer as PriVi, so the +4.5 is the cleanest comparison in the project. It favours PriVi's primate pretraining in this protocol; it does not isolate every difference in upstream training.
- **Other planned pairs were not different:** VideoMAE-B vs MViT-v2-S +0.2 [−1.9, +1.9]; X3D-M vs R(2+1)D-18 +0.9 [−1.9, +3.1]; DINOv2 vs MobileNetV3 +2.6 [−1.1, +5.4].
- **Small is not always fast:** X3D-M has 2.1 M parameters but takes 59 ms per clip, more than MViT-v2-S.
- The "test, that head" column is the first time test was scored (see [the test recordings](#57-the-test-recordings)); it is why validation was replaced by cross-validation.

![CV macro-F1 against GPU time per clip: PriVi most accurate, MobileNetV3 about 15 times faster](docs/readme_assets/classifier/cls_accuracy_vs_cost.png)

[Feature extraction set 1](notebooks/classifier_v3_phase_a_extract_features_set1.ipynb) and [set 2](notebooks/classifier_v3_phase_a_extract_features_set2.ipynb) · validation heads [set 1](notebooks/classifier_v3_phase_a_heads_set1.ipynb) and [set 2](notebooks/classifier_v3_phase_a_heads_set2.ipynb) · [cross-validation](notebooks/classifier_v3_phase_a_cv_recordings.ipynb) · tables: [validation](docs/classifier_review/evidence/c02_validation_backbones.csv), [CV](docs/classifier_review/evidence/c03_cv_results.csv), [pairs](docs/classifier_review/evidence/c03_cv_pairs.csv), [ranks](docs/classifier_review/evidence/c03_cv_vs_single_split.csv), [timing](docs/classifier_review/evidence/c02_timing_set1.json).

</details>

### 5.4 Heads and time order: a linear head is enough

**Purpose:** Check whether a non-linear or time-aware head beats logistic regression on the same features.

**Finding:** No head was reliably better. On PriVi, the MLP scored 23.8 (−1.1 [−3.5, +2.2]); a temporal CNN over PriVi's 8 time steps scored 24.6 (−0.2 [−2.7, +2.3]); the same CNN with its time steps shuffled scored 24.2, so order added +0.4 [−0.9, +1.9].

**Decision:** Logistic regression on time-averaged features (PriVi: C = 0.001). Within 0.8 s, what is in the clip matters, not the order it happens in.

<details>
<summary>Evidence: MLP, kNN, pooling and the shuffled-order control</summary>

| Head on PriVi features (CV) | Macro-F1 | vs logistic regression |
| --- | ---: | --- |
| **Logistic regression** (time-averaged) | **24.9** | |
| MLP | 23.8 | −1.1 [−3.5, +2.2] |
| Temporal CNN (8 time steps) | 24.6 | −0.2 [−2.7, +2.3] |
| Temporal CNN, time steps shuffled | 24.2 | −0.7 [−3.7, +2.1] |

- **MLP vs logistic regression across backbones (CV):** never reliably better; reliably worse for MViT-v2-S (−1.2 [−2.4, −0.1]) and R(2+1)D-18 (−0.8 [−1.9, −0.0]).
- **kNN (validation):** worse than logistic regression for every backbone, reliably for five of eight.
- **Pooling (validation):** mean+max or class tokens changed macro-F1 by less than 2 points, except X3D-M mean+max (+3.9 [+0.9, +6.4], reliable) and DINOv2's class token (+3.4 [−0.3, +6.8], not reliable).
- The temporal-head notebook was run on Colab without saving its outputs in the repository; its run table is copied from the team Drive.

[MLP vs logreg](docs/classifier_review/evidence/c04_mlp_vs_logreg.csv) · [temporal heads](docs/classifier_review/evidence/c04_temporal_heads.csv) ([notebook](notebooks/classifier_v3_temporal_heads.ipynb)) · validation [heads](docs/classifier_review/evidence/c02_head_comparison.csv) and [pooling](docs/classifier_review/evidence/c02_pooling_comparison.csv).

</details>

### 5.5 Fine-tuning and combining models

**Purpose:** Test whether training a whole video network on our clips beats frozen PriVi, and whether two models' probabilities combine well.

**Finding:** On the same held-out folds (CV partition 1, 19 recordings), fine-tuning lifted **VideoMAE-B from 19.3 to 24.0 (+4.7 [+2.1, +8.0])** but only drew level with frozen PriVi (25.5; −1.5 [−4.3, +2.9]). The 50/50 average of PriVi and fine-tuned VideoMAE-B scored **26.7: +1.2 [−0.8, +4.0] over PriVi, not reliable**. The two models get different behaviours right.

**Decision:** The rule fixed in advance was to replace PriVi only if a model is reliably better, so PriVi stays the default; fine-tuned VideoMAE-B and the combination are app options. Fine-tuning PriVi itself (305 M parameters) did not fit the T4 budget.

![Macro-F1 on the same held-out folds: frozen VideoMAE-B 19.3, fine-tuned 24.0, frozen PriVi 25.5, combination 26.7](docs/readme_assets/classifier/cls_finetune_vs_frozen.png)

<details>
<summary>Evidence: recipe, fixes and per-fold results</summary>

| Setting | Value |
| --- | --- |
| Training | 8 epochs × 8,000 randomly drawn windows; all weights trained; one model per held-out fold |
| Batch | 4 clips × 8 accumulation steps = 32 |
| Optimiser | AdamW (weight decay 0.05); learning rate 5e-5 backbone, 1e-3 new head; 1 warm-up epoch, then cosine decay |
| Regularisation | label smoothing 0.1, head dropout 0.5, augmentation, gradient clipping at 1 |
| Loss | balanced class weight per window × label-smoothed cross-entropy, averaged over the batch |
| Input | the v3 clips, cached once as JPEG (quality 90) and decoded on the GPU |
| Cost | about 2–3 T4 hours per VideoMAE-B fold (3.5–4 for MViT-v2-S), plus 20–30 minutes to build the clip cache |

- **Two problems fixed during the runs.** In 16-bit precision, MViT-v2-S's attention overflowed and weights became NaN: attention now runs in 32-bit, invalid steps are skipped, and the model rolls back to its last healthy copy with a halved learning rate (at most five times). The loss weights each window and then averages, because PyTorch's weighted mean divides by the batch's summed weights, which distorts class weights in small batches.
- **MViT-v2-S** was fine-tuned on fold 1 only: +0.9 [−4.0, +4.6] over its frozen features, so the remaining GPU time went to VideoMAE-B.
- **Combination vs fine-tuned VideoMAE-B:** +2.7 [+0.2, +4.4], reliable. The weight (50/50) was fixed in advance; tuning it on the same folds would inflate the result.

[Fold notebooks](notebooks/classifier_v3_phase_a2_finetune_videomae_fold1.ipynb) (folds [2](notebooks/classifier_v3_phase_a2_finetune_videomae_fold2.ipynb), [3](notebooks/classifier_v3_phase_a2_finetune_videomae_fold3.ipynb), [4](notebooks/classifier_v3_phase_a2_finetune_videomae_fold4.ipynb), [MViT-v2-S](notebooks/classifier_v3_phase_a2_finetune_mvit_v2_s_fold1.ipynb)) · [pooled results](notebooks/classifier_v3_phase_a2_finetune_test.ipynb) · [all-data model](notebooks/classifier_v3_phase_a2_finetune_videomae_all.ipynb) · tables: [fine-tuning](docs/classifier_review/evidence/c05_finetune_summary.csv), [combination](docs/classifier_review/evidence/c05_combination_comparisons.csv).

</details>

### 5.6 Per behaviour: whole-body easy, hands and objects hard

**Purpose:** See which behaviours each model recognises on unseen recordings.

**Finding:** Postures and whole-body behaviours are recognised best (moving, resting, embracing, sleeping). Behaviours that depend on hands, mouths or objects are worst (manipulating object 2.9, eating 7.9, nursing 13.1 for PriVi). PriVi is better on sleeping, nursing and embracing; fine-tuned VideoMAE-B on eating, touching and solitary object playing.

**Decision:** Report per-behaviour F1 next to macro-F1, and treat social and fine-grained behaviours as the main weakness.

<details>
<summary>Evidence: F1 per behaviour on held-out recordings (CV partition 1)</summary>

| Behaviour | Development windows | Frozen PriVi + logreg | Fine-tuned VideoMAE-B | Combination |
| --- | ---: | ---: | ---: | ---: |
| resting | 11,560 | 47.0 | 52.4 | 52.3 |
| solitary object playing | 5,585 | 14.2 | 24.6 | 22.1 |
| embracing | 3,156 | 39.5 | 20.4 | 36.7 |
| eating | 2,760 | 7.9 | 19.8 | 11.5 |
| playing | 2,560 | 17.9 | 21.4 | 18.0 |
| touching | 2,385 | 18.8 | 28.9 | 25.8 |
| sleeping | 2,293 | 39.0 | 5.7 | 32.7 |
| grooming | 2,196 | 34.1 | 31.2 | 39.0 |
| being groomed | 2,089 | 20.8 | 10.9 | 11.4 |
| moving | 1,599 | 49.4 | 49.9 | 53.6 |
| nursing | 908 | 13.1 | 3.1 | 2.2 |
| being nursed | 724 | 28.7 | 27.1 | 31.6 |
| climbing | 569 | 27.3 | 30.4 | 31.8 |
| manipulating object | 540 | 2.9 | 3.1 | 1.4 |
| carrying | 327 | 18.3 | 20.4 | 18.9 |
| being carried | 144 | 28.6 | 34.4 | 38.4 |

The hand and object cues are small in a 224 × 224 crop of a whole chimp; that explanation was not isolated experimentally. [Per-class table](docs/classifier_review/evidence/c05_combination_per_class_f1.csv) · [all backbones, 3 partitions](docs/classifier_review/evidence/c03_cv_per_class_f1.csv).

</details>

### 5.7 The test recordings

**Purpose:** Score the final models, refitted once on all 19 development recordings, on the four held-back recordings.

**Finding:** Every model scores lower on test (11.9–18.3) than in cross-validation (14.8–26.7). PriVi scores **15.7**; fine-tuned VideoMAE-B **18.3** (+2.6 [−1.3, +6.5]); the combination **18.1** is the only model reliably above PriVi, by a hair (+2.4 [+0.04, +4.9]). Social behaviours collapse: grooming, being groomed, embracing and playing fall to 0.7–2.5 for PriVi.

**Decision:** No choice was changed because of the test: PriVi stays the default, as fixed on cross-validation. The test recordings were scored at several stages (listed below), so they are reported as a held-back estimate, not a pristine one-shot holdout.

![Cross-validation versus test macro-F1 for ten models; every model drops on test](docs/readme_assets/classifier/cls_cv_vs_test.png)

<details>
<summary>Evidence: all final models, per behaviour, fold models and how test was used</summary>

Final models on 7,067 test windows, 128 chimp-tracks; intervals resample chimp-tracks. No smoothing.

| Final model | Macro-F1 | Well supported | Balanced accuracy | Macro AP | vs frozen PriVi [95%] |
| --- | ---: | ---: | ---: | ---: | --- |
| **Frozen PriVi + logreg (app default)** | **15.7** | 19.9 | 16.9 | 20.5 | |
| Fine-tuned VideoMAE-B | 18.3 | 24.1 | 19.2 | 20.9 | +2.6 [−1.3, +6.5] |
| PriVi + fine-tuned VideoMAE-B | 18.1 | 24.0 | 18.6 | 23.6 | **+2.4 [+0.0, +4.9]** |
| Frozen V-JEPA ViT-L + logreg | 17.0 | 19.9 | 16.8 | 20.1 | +1.3 [−2.1, +4.1] |
| Frozen MViT-v2-S + logreg | 16.2 | 19.3 | 18.7 | 16.7 | +0.5 [−2.8, +3.7] |
| Frozen DINOv2 + logreg | 13.9 | 17.2 | 16.1 | 14.5 | −1.8 [−5.3, +1.6] |
| Frozen VideoMAE-B + logreg | 13.1 | 17.4 | 14.1 | 15.5 | −2.5 [−5.7, +0.4] |
| Frozen X3D-M + logreg | 12.5 | 16.9 | 17.7 | 16.4 | −3.2 [−7.1, +0.7] |
| Frozen R(2+1)D-18 + logreg | 12.0 | 15.3 | 17.8 | 14.2 | −3.7 [−7.0, −0.4] |
| Frozen MobileNetV3-Large + logreg | 11.9 | 18.5 | 13.3 | 14.9 | −3.8 [−8.0, +0.8] |

- **Per behaviour on test:** moving (62.3), resting (47.2), solitary object playing (33.1) and touching (25.6) hold up for PriVi; six behaviours have too few chimp-tracks or recordings in test to score reliably (eating, nursing, being nursed, manipulating object, carrying, being carried).
- **Example:** `Azibo_ObsChimp_2017_06_14_c_clip_18000_19000.mp4` is 36 s of one chimp grooming another, then embracing; PriVi calls the groomed chimp "resting" throughout. Its frame is shown in [the app section](#59-in-the-app-which-classifiers-and-why).
- **Fine-tuned VideoMAE-B on all 19 recordings** scored 18.3, against 13.8 for its four fold models averaged: one run trained on a quarter more data.

![Per-behaviour F1 of frozen PriVi, cross-validation versus test; social behaviours fall to near zero on test](docs/readme_assets/classifier/cls_per_behaviour_cv_vs_test.png)

**Fold models on test** (the first look at fine-tuning on test, before the final models existed):

| Model (average of fold models) | Macro-F1 | vs frozen PriVi [95%] |
| --- | ---: | --- |
| Frozen PriVi + logreg | 15.8 | |
| Frozen MViT-v2-S + logreg | 16.1 | [−3.2, +3.8] |
| Fine-tuned MViT-v2-S (fold 1) | 14.5 | [−5.2, +2.5] |
| Fine-tuned VideoMAE-B (4 folds) | 13.8 | [−5.4, +2.0] |
| Frozen VideoMAE-B + logreg | 12.0 | [−6.9, −0.5] |

**How the test recordings were used:** (1) the validation-chosen heads of both backbone sets (the rank swap above); (2) the fine-tuning fold models; (3) the final models; (4) smoothing at its pre-chosen 8.4 s window. Each look came after the choices it reports, and none changed the default.

[Final test](notebooks/classifier_v3_final_test.ipynb) · [final models](notebooks/classifier_v3_final_models.ipynb) ([model index](docs/classifier_review/evidence/c06_final_models_index.csv)) · tables: [results](docs/classifier_review/evidence/c07_final_test_results.csv), [per class](docs/classifier_review/evidence/c07_final_test_per_class.csv), [fold models](docs/classifier_review/evidence/c05_fold_models_on_test.csv).

</details>

### 5.8 Smoothing: steadier labels, lower test accuracy

**Purpose:** Each clip is classified on its own, so labels flicker about 29 times per chimp-minute while annotated behaviour changes about twice. Averaging each chimp's probabilities over time should steady the timeline.

**Finding:** At 8.4 s, label changes fell from **29.4 to 3.4** per chimp-minute in cross-validation and **29.3 to 3.8** on test for PriVi. Macro-F1 rose in cross-validation (**+2.7**, reliable) but fell on test (**−2.9 [−5.1, −0.2]**, reliably worse).

**Decision:** The app smooths by default for a readable timeline and durations, and the README reports it as a stability trade-off, not an accuracy gain. Any new window is to be chosen on development data, not on this test.

![Left: CV macro-F1 against smoothing window for three models. Right: label changes per chimp-minute, approaching the annotations' 2.0 as the window grows](docs/readme_assets/classifier/cls_smoothing_curve.png)

<details>
<summary>Evidence: windows, test effect and per-behaviour losses</summary>

The method: for each chimp-track, replace each moment's 16 probabilities with their centred average over ±4 s (gaps in the track respected, chimps never mixed), then take the top behaviour. The window was chosen on the out-of-fold predictions of CV partition 1 and fixed before the test.

| Model | CV, none | CV, 8.4 s | CV gain at its best window [95%] | Test, none | Test, 8.4 s | Test gain [95%] | Changes per chimp-minute on test |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| Frozen PriVi + logreg | 25.5 | 28.2 | +2.8 [+0.9, +4.4] at 12.4 s | 15.7 | 12.8 | **−2.9 [−5.1, −0.2]** | 29.3 → 3.8 |
| Fine-tuned VideoMAE-B | 24.0 | 25.0 | +1.2 [+0.4, +1.8] at 4.4 s | 18.3 | 15.2 | **−3.1 [−5.7, −0.0]** | 21.7 → 2.8 |
| Combination | 26.7 | 28.7 | +1.9 [+0.7, +3.1] at 8.4 s | 18.1 | 15.8 | −2.3 [−5.1, +0.9] | 21.6 → 2.5 |

- **One shared 8.4 s window** was used for all models; it is within 0.3 points of each model's own best in cross-validation.
- **Where test accuracy was lost (PriVi):** climbing 9.9 → 0, being carried 21.4 → 0, carrying 14.7 → 9.3 and manipulating object 13.6 → 8.2, while moving (62.3 → 63.4) and sleeping (15.3 → 16.5) improved. Carrying, being carried and manipulating object have median test bouts of 2.0–2.6 s, well under the window; climbing's median test bout is 4.0 s. Behaviours already near zero cannot gain. No single cause was isolated.
- **Ranking quality still rose:** PriVi's test macro AP went 20.5 → 28.0 while macro-F1 fell, so the smoothed probabilities rank behaviours better but the top label is right less often.
- **In the app** the window is set in seconds (`smoothing_seconds`), so it covers the same 8.4 s whether behaviour is classified every 0.4 s or every frame. The centred average uses up to 4 s of future frames, so it suits recorded video, not live streams; an identity swap blends two chimps' labels for a few seconds.

![One test chimp: 22 label changes without smoothing, 4 with; the annotation is resting throughout](docs/readme_assets/classifier/cls_example_smoothing.png)

*Chosen to show the mechanism (a long, flickering track that smoothing gets mostly right), not how often smoothing helps.*

[Smoothing study](notebooks/classifier_v3_temporal_smoothing.ipynb) ([curve](notebooks/work/v3_temporal_smoothing/smoothing_curve.csv), [gains](notebooks/work/v3_temporal_smoothing/smoothing_gains.csv)) · [smoothed test](notebooks/classifier_v3_final_test_smoothed.ipynb) ([results](notebooks/work/v3_final_test_smoothed/final_test_smoothed_results.csv), [per class](notebooks/work/v3_final_test_smoothed/final_test_smoothed_per_class.csv)) · [app code](UI/v3_classifier.py).

</details>

### 5.9 In the app: which classifiers and why

**Purpose:** Offer the classifiers that cover the useful speed and accuracy trade-offs, all with the same clip cutting and smoothing.

**Finding:** No single model wins everywhere: PriVi is the best single model in cross-validation, fine-tuned VideoMAE-B has the highest test point estimate and is about three times faster, the combination is best in both but slowest, and MobileNetV3 is about 15 times faster than PriVi but weakest.

**Decision:** Four classifier options, PriVi + logistic regression as the default, 8.4 s smoothing on all of them.

| App option | Why it is offered | CV | Test, none / 8.4 s | Backbone ms per clip (T4) |
| --- | --- | ---: | ---: | ---: |
| **PriVi + logistic regression** (default) | Best single model in cross-validation; chosen before test | 24.9 | 15.7 / 12.8 | ~89 |
| Fine-tuned VideoMAE-B | Highest test estimate; ~3× faster; strong where PriVi is weak (eating, touching) | 24.0\* | 18.3 / 15.2 | ~33 |
| PriVi + fine-tuned VideoMAE-B | Best in CV and on test; runs both networks | 26.7\* | 18.1 / 15.8 | ~122 |
| MobileNetV3-Large + logistic regression | Fastest; quick previews or a weak GPU | 14.8 | 11.9 / 12.1 | ~6 |

\* CV partition 1 only (the fine-tuning folds); the frozen rows average three partitions. MobileNetV3 here is the behaviour classifier's backbone, separate from the MobileNet detector.

<details>
<summary>Evidence: per-clip check for the demo and example outputs</summary>

Every annotated ChimpACT clip was scored against its annotations with the combination and 8.4 s smoothing, using out-of-fold predictions for development clips and the final models for test clips. A clip is "good" when at least 60% of its chimp-moments are right.

| Verdict | All clips | Development | Test |
| --- | ---: | ---: | ---: |
| Good (≥ 60% right) | 23 | 18 | 5 |
| OK (40–60%) | 53 | 47 | 6 |
| Poor (< 40%) | 86 | 69 | 17 |
| **Total** | **162** | **134** | **28** |

14 of the 16 behaviours have a clip where the combination gets at least 60% of that behaviour's moments right; nursing (11%) and manipulating object (0%) have none. Demo clips were chosen from this table; they show what works, not typical accuracy.

![The most crowded test frame: eight chimps, each box is the crop a prediction sees; 2 right, 6 wrong](docs/readme_assets/classifier/cls_example_crowded.png)

*The most crowded test frame (eight annotated chimps), PriVi with smoothing: green is right, red is wrong with the true label underneath. Each box is the crop that prediction sees.*

![Per-chimp timeline of the same test clip: predicted bar above annotated bar for nine chimps](docs/readme_assets/classifier/cls_example_timeline.png)

![Grooming pair on test, both read as resting; the groomer is mostly hidden behind a post](docs/readme_assets/classifier/cls_example_grooming.png)

*The main failure: in the grooming test clip both chimps are read as resting. The groomer is mostly hidden behind the post.*

[Per-clip scores](docs/classifier_review/evidence/c09_clip_scores.csv) · [behaviour coverage](docs/classifier_review/evidence/c09_behaviour_coverage.csv) · built from saved predictions by [build_classifier_examples.py](tools/build_classifier_examples.py).

</details>

### 5.10 Extensions and future work

The classifier is limited mainly by data (one zoo group, 23 recordings, few social and fine-grained examples), compute (Colab T4 GPUs) and cost at app time. These were not done, and each is costed for scale:

| Limitation found | Why it was not done here | Next step | How it scales |
| --- | --- | --- | --- |
| **Every-frame classification is expensive.** PriVi takes ~89 ms per clip; at 25 classified frames per second and 3.4 chimps per frame on average, that is ~7.6 GPU-seconds per second of video (a 40 s clip ≈ 5 minutes). | The app classifies every frame for frame-level labels; a lower cadence was not measured end to end. | Classify every 0.4 s (the training spacing, 10× cheaper: ~0.76 GPU-s per video-second) or adaptively, batch clips across chimps, run in fp16. Smoothing is already set in seconds, so it is unchanged. | Cost grows with video length × chimps × cadence; cadence is the cheapest lever. |
| **A fast model is much weaker.** MobileNetV3 is 15× faster but 10 points lower in CV. | No time for distillation. | Distil PriVi (or the combination) into a small student trained on its probabilities over all windows. | One-off training cost; then MobileNet-level speed per clip. |
| **Fine-tuning only reached PriVi's level.** | PriVi (305 M parameters) per fold did not fit T4 time and memory. | Parameter-efficient fine-tuning of PriVi (adapters or LoRA, or unfreezing the last blocks) on larger GPUs. | 4 folds × several GPU-hours each; inference cost unchanged. |
| **Social behaviours fail on new recordings** (grooming, embracing, playing near zero on test). | A crop around one chimp often cuts off the partner; 0.8 s is short for slow social acts. | Pair-aware input (both chimps' crops or the joint box), longer clips, scene context gated by attention rather than concatenated. | Longer clips and second crops multiply backbone cost; feature caching per window keeps it linear. |
| **The final classifier has no explicit count or proximity inputs.** These may help with social behaviours. | Early fusion implemented these features, but no controlled comparison established their benefit under the final protocol. | Add chimp counts, normalised neighbour distances and overlap to the visual features. Compare with the same classifier without them, using both reference and predicted boxes. | Small feature-computation and head-training cost; reliability depends on detector quality. Existing cached visual features could be reused. |
| **Hand, mouth and object behaviours are missed** (manipulating object, eating, nursing). | Crops are 224 × 224 of a whole chimp; ChimpACT's keypoints were not used. | Higher-resolution head and hand crops, or keypoint features, alongside the clip. | Extra crops per chimp; keypoints come from the existing pose annotations or a pose model. |
| **One zoo group, four test recordings.** | Only ChimpACT has per-chimp tracks and all 16 behaviours. | Label more recordings, including other zoos; use the app's reviewed outputs as new labels (active learning); map ChimpBehave and PanAf postures where the mapping holds. | Annotation time is the bottleneck; the training pipeline is unchanged. |
| **Smoothing hurt test accuracy.** | The window was fixed before test and not re-tuned on it. | Choose a shorter or adaptive window, or a transition model learned from annotated bout lengths, on cross-validation; a causal version for live use. | Negligible compute; the risk is tuning on the test recordings. |
| **Forced single labels when the model is unsure.** | Not designed in. | Calibrate probabilities on cross-validation and show "uncertain" below a threshold for review. | Negligible compute; reduces reviewer time on wrong labels. |

[↑ Back to contents](#contents)

## 6. Local setup and usage

Use **Python 3.12** and a fresh environment; existing virtual environments are machine-specific. These are intended instructions, **not a verified clean install/full inference on this checkout**:

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -B UI/app.py
```

The CUDA command targets compatible NVIDIA systems; choose the CPU wheel index for CPU-only use. The single root [requirements.txt](requirements.txt) covers the application and retained training/evaluation notebooks, including YOLO and RF-DETR. Dependency resolution was checked against the working `cvdl` environment; a clean installation and Docker rebuild have not been verified. Specialist reproduction instructions are optional at the end of this section.

Open **http://127.0.0.1:8000**, upload a short MP4, select ready models and run analysis. No Node/npm build is needed. Readiness checks establish file presence, not complete compatibility/inference. Generated uploads/results go under `UI/runtime/`.

<details>
<summary>Setup: required assets and file placement</summary>

Obtain authorised weights from **`TODO_VERIFY_ASSET_DOWNLOAD_LOCATION`**, then place them as the local registry expects:

| Asset | Path from repository root |
| --- | --- |
| Pose-trained integration detector | `data/chimpact_pose_stage1_augmented.pth` |
| Prepared PriVi backbone | `notebooks/work/shared_privi/privi_original_with_epoch.pth` |
| Final PriVi head | `notebooks/work/v3_final_models/privi_logreg.pt` |
| Optional fine-tuned VideoMAE-B | `notebooks/work/v3_final_models/videomae_b_finetuned_all.pt` |
| Optional MobileNet behaviour head | `notebooks/work/v3_final_models/mobilenet_v3_large_logreg.pt` |

</details>

**`TODO_VERIFY_LOCAL_INFERENCE_HELPER`:** the adapter imports `notebooks/predict_privi_raw_video.py`, absent from this checkout. Cloud staging retrieves it from a pinned historical commit. Restore/update the local dependency and test it during consolidation. Required detector/final-head assets are also missing here. The application-verification summary below distinguishes actual checks from an assumed successful inference run.

Cloud assets use different filenames in the [cloud registry](deployment/space/models.json). Large weights, source videos and caches are not included in Git; some pretrained configuration/weights download on first use.

<details>
<summary>Application operation and verification boundaries</summary>

- Uploaded source videos are preserved; browser playback may use a cached H.264
  copy. The annotation demo shows ground truth, while uploaded-video runs use models.
- Completed results persist locally under `UI/runtime/`. Interrupted inference
  must be rerun; it does not use the training notebooks' checkpoint recovery.
- Full-video/every-frame processing can be expensive. Existing results retain
  their original settings; changing cadence or models requires a new run.
- Earlier application contract checks passed **25/25 tests**. The historical
  24 November smoke run covered 30 samples; it does not verify the current
  every-frame/smoothed pipeline. Current live checks establish web/config access,
  not a newly tested upload-to-export inference or end-to-end accuracy result.
- Hosting stages the UI and supporting code, uses pinned model assets, then
  requires a real upload-to-export check. A successful Docker start or health
  response does not establish model compatibility. Detailed commands are for
  maintainers; optional technical instructions are linked below.

</details>

[↑ Back to contents](#contents)

## 7. Repository and reproducibility

<details>
<summary>Repository folder map</summary>

```text
UI/                         Dashboard, registries and inference adapters
deployment/space/           Docker staging, Hub assets and hosting
data/chimp_merge_v3/        Task-aware builder, split policy and provenance
notebooks/exploration/     Early joint feasibility work
notebooks/                 Focused detector/classifier experiment notebooks
notebooks/video_pipeline/  Reusable data, model, audit and evaluation helpers
docs/                      Reports, protocols, evidence and usage guides
tests/                     Classifier input, crop and smoothing parity check
tools/                     Analysis, evidence preparation and verification tools
```

</details>

The assessment narrative, main findings and limitations are in this README.
Notebook, CSV/JSON and source-code links provide primary evidence or exact
implementation details; the professor does not need another narrative document.

<details>
<summary>Optional technical instructions: evaluation, retraining and deployment</summary>

- [Evaluation and retraining](docs/REPRODUCIBILITY.md): assets, notebook entry
  points, recovery and exact protocol references for someone reproducing the work.
- [Cloud deployment](deployment/space/README.md): staging/Docker commands, pinned
  assets and hosting configuration for maintainers.

To reproduce an experiment: restore its pinned data/assets, run setup and inspect
the recorded configuration, run a bounded preflight, then train/evaluate into a
separate result directory. Resume using that notebook's recovery mechanism after
restoring setup; changes to data/code/settings require an explicit new run.
Cached results must be complete before reporting them. A smoke test verifies
interfaces, not convergence or accuracy.

</details>

<details>
<summary>Reference: metrics and comparison boundaries</summary>

**Metrics:** AP50:95 averages box AP at IoU thresholds 0.50–0.95; AP50/AP75 use one threshold. IoU measures overlap. Operating recall needs a score cutoff and match IoU; AR100 averages recall over IoUs with a detection limit. FP/frame counts unmatched predictions under that evaluator, not necessarily human-confirmed background alarms if labels are incomplete. Behaviour macro AP ranks classes, not boxes; macro-F1 balances class-wise precision/recall. AP/F1/precision/recall tables use **0–100**; confidence/IoU cutoffs use **0–1**. **pp = percentage points**, with deltas from unrounded values. Different data, tasks, panels and hardware are not one cumulative improvement curve.

</details>

Training scripts, completed evaluations and deployed functionality are recorded separately. A script is not a completed run, an inventory is not accuracy, and upload/export success is an integration check. Supporting documents track exact evidence and unresolved items before final path cleanup.

[↑ Back to contents](#contents)

## 8. Limitations and future work

<details>
<summary>Future work: observed bottlenecks and proposed tests</summary>

| Observed bottleneck | Justified next step; not completed here |
| --- | --- |
| Missing accurate candidates, ordering mistakes and crowded suppression coexist | Test candidate/refinement robustness separately from ranking; assess any new selection policy using false positives and downstream false tracks as well as AP. |
| Selected augmentation gains did not establish overall robustness | Use a larger fixed real-difficulty cohort with ordinary-case safeguards and new recordings; separate donor recognition from host recovery. |
| Smoothing reduced flicker but hurt main-model test F1 | Evaluate shorter/adaptive or causal smoothing on development data, including short-action recall and gap/ID sensitivity; do not tune on the displayed test. |
| Strong recording effects and rare behaviours | Keep recording-based evaluation and per-class support; obtain an independently collected holdout before stronger generalisation claims. |
| Expensive every-frame inference and variable historical runtime | Benchmark cadence/batching with controlled hardware and end-to-end quality; reduced-update sampling remains a partial result. |
| Single in-process queue; potentially ephemeral cloud storage | Durable jobs, persistent storage and access controls are needed for a larger shared service. Model adapters are an extension point, not demonstrated multi-user scalability. |

Detector-specific proposals, evidence gaps and computational trade-offs are in [detector extensions and future work](#411-extensions-and-future-work).

Classifier-specific extensions, with why each was not done and how it scales, are in [classifier extensions and future work](#510-extensions-and-future-work).

</details>

Detector misses, fragmentation and identity swaps propagate into clips and behaviour summaries. Outputs do not establish biological identity, welfare state or verified interaction partners. Predicted labels and estimated durations require human review.

[↑ Back to contents](#contents)

## 9. Credits

Foundations include [PriVi](https://github.com/ecker-lab/privi), [V-JEPA](https://github.com/facebookresearch/jepa), [VideoMAE](https://github.com/MCG-NJU/VideoMAE), [TorchVision](https://github.com/pytorch/vision), [RF-DETR](https://github.com/roboflow/rf-detr), [Ultralytics](https://github.com/ultralytics/ultralytics) and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), plus the tracking/evaluation libraries recorded with experiments. ChimpACT, PanAf500 and ChimpBehave retain source attribution/terms; see the official sources in [the dataset section](#31-sources-and-what-we-received).

`TODO_VERIFY` final bibliography, data/weight access links and project licence before publication. Credentials belong in environment/hosting secrets, never committed cells or this README.

[↑ Back to contents](#contents)
