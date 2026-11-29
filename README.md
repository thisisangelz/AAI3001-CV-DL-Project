# Canopy — chimpanzee behaviour review from zoo video

AAI3001 Computer Vision and Deep Learning team project.

Canopy helps a reviewer locate chimpanzees in recorded zoo footage, follow anonymous tracks, inspect predicted behaviours and export summaries. We investigate three connected problems: missed or poorly fitted chimp boxes, unstable tracks, and behaviour recognition that changes substantially between recordings. The objective is to support video review; this research prototype is not an automated animal-welfare diagnosis.

The application accepts a video and independently selected detector and classifier. It displays frame-aligned boxes and track IDs, a behaviour timeline, per-track statistics and CSV exports. Our experiments compare quality with computation cost and examine vegetation, posts, overlapping animals and low light.

![Configured pipeline: video, detection, IoU tracking, individual chimp clips, classification, within-track smoothing and review dashboard](docs/readme_assets/pipeline.svg)

**Draft status, 29 November 2026:** content is being consolidated before repository reorganisation. `TODO_VERIFY` marks information still requiring confirmation. The live URL and model names are checked below; exact checkpoint hashes, local integration and contributor names still need consolidation. Outstanding setup, asset, checkpoint-identity and contributor checks are stated in this README.

## Contents

- [Access the application](#access-the-application)
- [System and model choices](#system-and-model-choices)
- [Data and evaluation integrity](#data-and-evaluation-integrity)
- [Detector development](#detector-development)
- [Classifier development](#classifier-development)
- [Local setup and usage](#local-setup-and-usage)
- [Repository and reproducibility](#repository-and-reproducibility)
- [Limitations and future work](#limitations-and-future-work)
- [Credits](#credits)

## Access the application

**[Open the Canopy cloud demo](https://yanggss-cvdl.hf.space/)** · [Download the sample MP4](https://github.com/thisisangelz/AAI3001-CV-DL-Project/raw/refs/heads/main/data/external_videos/my_chimp_video.mp4)

### Try a video analysis

1. Download the sample MP4 from the repository. The source clip is about 68 seconds long. For a quicker first run, trim a copy to 5–10 seconds around the chimps visible at 00:13.
2. Open Canopy, click **Upload video**, and select your clip.
3. Choose **Faster R-CNN ResNet-50 FPN (initial baseline)** as the detector and **Classifier v3 · PriVi + logistic regression** as the classifier, then click **Run analysis**. This pair demonstrates the project's initial detector and its primate-video behaviour classifier. You can change either model and rerun the same clip to compare results.
4. Play or scrub the video, or click a marker in the **Activity timeline** to jump to its source frame. Use **Export CSV** to download the behaviour summary.

### Read the results

- **Boxes and track IDs.** A box marks a chimp detection in that frame. Track IDs follow detections within the clip and can change after a tracking break. A missing box indicates that the app has no detection to display at that frame.
- **Behaviour labels and timeline.** Labels are model predictions for each tracked chimp. The timeline shows when those predictions were recorded. Gaps are unobserved.
- **CSV summary.** Each row summarises one behaviour for one track and records the model choices, observation count and estimated duration in seconds.

A keeper reviewing a long recording could jump to predicted grooming or feeding events, check the footage, and use the CSV to support observation notes.

**Explore demo** opens the optional ChimpACT ground-truth preview when its source files are available. Upload the sample MP4 to try model inference. See [local setup and usage](#local-setup-and-usage) for the local workflow.

<details>
<summary>Demo access checks</summary>

On 29 November 2026, read-only checks of the cloud homepage, `/healthz` and `/api/config` returned HTTP 200. The check covered interface access and model configuration. [Recorded check](docs/readme_support/cloud_status.json).

</details>

## System and model choices

### How the application works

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

Track IDs represent associations within the video, not verified biological identities or an exact count of unique animals. Detection failures and identity switches can affect classification crops, smoothing and summaries. The centred smoothing uses future observations, making this a recorded-video workflow rather than causal streaming; its accuracy trade-offs are reported in [classifier development](#classifier-development).

</details>

Track IDs are anonymous associations, and centred smoothing uses future observations. This is a recorded-video review workflow; detector/tracker errors can affect its summaries.

### Available models

The following lineup is used for both local and cloud operation. Display names follow the [recorded cloud configuration check](docs/readme_support/cloud_status.json).

| Task | Available models |
| --- | --- |
| Chimp detection | **Faster R-CNN Fast**, **Faster R-CNN MobileNet 2**, **YOLO26n** and **RF-DETR Small**. The team identifies MobileNet 2 as the appearance-plus-overlap augmentation variant. |
| Behaviour classification | Frozen **PriVi + logistic regression**; **fine-tuned VideoMAE-B**; an equal-weight average of **PriVi and VideoMAE-B** probabilities; and frozen **MobileNetV3-Large + logistic regression**. The MobileNet classifier and MobileNet detector are separate models. |
| Tracking | A shared **IoU tracker** across detector choices. ByteTrack and OC-SORT were evaluated in experiments but are not enabled by this application adapter. |

These alternatives expose different accuracy and computational trade-offs. Their measured results and the experiments informing their use are documented in [detector development](#detector-development) and [classifier development](#classifier-development). Availability in the application does not establish that a model won every benchmark.

The MobileNet augmentation lineage is team-confirmed; exact deployed checkpoint hashes and some model mappings still need verification.

<details>
<summary>Model lineage and checkpoint checks</summary>

**Model provenance:** Grounding DINO belongs to early exploration and is not deployed. MobileNet 2's augmentation lineage is team-confirmed; checkpoint hashes have not been independently verified. The Fast entry's exact mapping to the E04 checkpoint and the deployed RF-DETR training recipe still need recording. E04 remains the report's detector evaluation baseline regardless of dropdown naming.

</details>

### Application architecture

A browser interface built with HTML, CSS and JavaScript communicates with a FastAPI backend. The backend manages uploads, inference jobs, saved results and exports. Local execution and the Docker-based Hugging Face deployment use shared application code. See the [pipeline adapter](UI/model_adapter.py), [detector adapters](UI/detector_runtime.py), [classifier implementation](UI/v3_classifier.py) and the deployment package under `deployment/space/`.

The current v3 classifier uses RGB video crops, without explicit pose, object-count or proximity features, joint group classification, or enforced grooming/being-groomed pairs. These belong to earlier feasibility work, summarised in [classifier development](#classifier-development). Soft-NMS was evaluated experimentally but is not enabled in the inspected inference adapter.

## Data and evaluation integrity

We use three datasets with different environments and annotation scopes. **Having
an action label or a focal-animal box does not mean every chimp in the scene is
labelled.** Our preparation preserves those differences instead of treating the
sources as interchangeable.

### Sources and what we received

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

#### Native behaviour classes

The table lists the original classes in the releases used in this project.
ChimpACT labels appear in raw ID order (0 to 22). Raw ID 0 is `moving`.
The final 16-class ChimpACT classifier vocabulary is described in the
[dataset preparation section](#how-we-prepared-and-used-each-source).

| Dataset | Native behaviour classes |
| --- | --- |
| ChimpACT (23, multi-label) | moving, climbing, resting, sleeping, solitary object playing, eating, manipulating object, grooming, being groomed, aggressing, embracing, begging, being begged from, taking object, losing object, carrying, being carried, nursing, being nursed, playing, touching, erection, displaying |
| PanAf500 chimp subset (9, single-label per animal/frame) | `sitting`, `standing`, `walking`, `running`, `climbing_up`, `climbing_down`, `hanging`, `sitting_on_back`, `camera_interaction` |
| ChimpBehave local release (7, one focal label per segment) | `sitting`, `standing`, `walking`, `running`, `climbing_up`, `climbing_down`, `hanging` |

[Native label statistics](docs/dataset_review/native_statistics.json)

### How much usable data is there?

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

### How we prepared and used each source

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

For example, review of eating-plus-embracing clips showed an infant clinging to
an eating adult: eating takes priority for the adult; the infant retains its own
label. This is a per-animal target rule, not joint group classification or an
enforced pair of outputs.

**516 training windows were excluded:** 422 with grooming and being groomed on
the same chimp, 93 containing only excluded labels, and one moving/resting
contradiction. Validation and test windows were unchanged by this exclusion.
The original multilabel annotations remain preserved.
[Target implementation](notebooks/video_pipeline/v3_windows.py).

</details>

### ChimpBehave annotation review in Label Studio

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

### Cleanlab label-quality audit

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

### Splits, leakage precautions and evaluation roles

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


## Detector development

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

### Establishing a baseline: can a trained detector support the pipeline?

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

### Model selection: which detector works best with our trackers?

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

### Which difficult cases motivated further RF-DETR experiments?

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

### RF-DETR: can more detail and targeted context justify their cost?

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

### Reassessment: which detector is suitable for continued development?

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

### Why can a high-confidence box be worse than a low-confidence box?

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

### Can better box selection prioritise accurate detections?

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

#### Can a separate quality head identify better boxes?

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

#### Can softer suppression preserve useful detections?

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

**Decision:** Retain Soft-NMS as a conditional operating-policy option, not an
unconditional model upgrade. Its AP gain does not by itself justify the extra
low-confidence detections or establish a downstream tracking benefit.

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

Full-validation results belong to control weights. They do not establish the
same gain for the final augmentation checkpoint. Matched-FP utility, added
runtime and effects on false tracks/identity errors still matter before adoption.

[Soft-NMS notebook](notebooks/detector_box_quality_head.ipynb) ·
[Confidence sweep](docs/detector_metrics_review/evidence/e14_confidence_sweep.csv) ·
[FP-budget operating points](docs/detector_metrics_review/evidence/e15_matched_fp.csv).

</details>

#### Can classification targets teach confidence to reflect box quality?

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

#### Can an additional ranking loss promote tighter boxes?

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


### Can informative frames preserve performance with less training?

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

### Can domain-specific augmentation help difficult zoo scenes?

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

<details>
<summary>What the evidence does not yet establish—and which measurements matter next</summary>

| Remaining question | Existing evidence / missing check | Why it matters |
| --- | --- | --- |
| Should Soft-NMS be used in the final application? | Control-weight AP, precision/recall/FP sweeps exist. Full-validation Soft-NMS on the final augmentation checkpoint, matched-FP utility, added latency and downstream false-track/ID effects are not established. | The control's gain cannot be transferred automatically to different weights or a tracker policy. Extra unmatched boxes may create false tracks. |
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


## Classifier development

### From feasibility to one behaviour per chimp

Before responsibilities and protocols settled, the team explored several routes:

| Route | Purpose and implemented work | What can be concluded |
| --- | --- | --- |
| Prompted detection | Grounding DINO located chimps/enrichment objects and produced inventories before the focused detector evaluation. | Feasibility and descriptive model output, not a supervised accuracy benchmark. |
| Pose/object/social-feature fusion | Combined keypoints, box/displacement, detected objects and chimp count/distance/overlap; inferred nearby partners geometrically. | Implemented historical approach, not current classifier inputs. Inferred partners are not annotated interaction edges or enforced grooming pairs. |
| Whole-video to per-chimp RGB clips | Explored the prediction unit, heads/layers and later local-plus-global visual context before the recording-based v3 comparison. | Current classification is one target chimp/window. Earlier unverified outputs do not establish controlled rejection of every previous approach. |

Historical Colab/demo tooling also explored object proximity and rule-based pacing.
Those are not current deployed behaviour outputs or validated welfare measures.
Some early notebooks remain unhydrated Git LFS pointers; their old quoted metrics
are not promoted here. The original scripts/notebooks preserve the implementation
history. **Not carried forward** does not mean experimentally disproven.


The first per-chimp/original attention outputs have corrected-label notices and are excluded. The [corrected attention rerun](notebooks/privi_baseline_attentive_head_v2.ipynb) did not establish a reliable overall attentive-head advantage on its fast, 23-class multilabel subset. Current classification instead uses 16 single-label behaviours and a defined track-union crop: its F1 is not directly comparable to early AP. Those early multilabel AP results are not comparable to current single-label macro-F1.

### Recording-based selection, fine-tuning and combination

**Purpose:** Select a behaviour classifier across held-out recordings and test fine-tuning and model combination.

**Finding:** Recording-based validation supported PriVi as a strong frozen reference. Fine-tuning improved VideoMAE; probability averaging's advantage over matched PriVi remained uncertain.

**Decision:** Retain PriVi as a strong frozen reference, and offer fine-tuned VideoMAE and their combination without claiming a reliable ensemble advantage.

Macro-F1 weights behaviours equally. Scores below use a 0–100 scale.

| Matched question/population | Control | Experiment | Finding and decision |
| --- | --- | --- | --- |
| Eight frozen backbones; 19-recording, three-partition CV | PriVi/logreg: **24.9 macro-F1**, recording-bootstrap 95% interval [17.0, 29.3] | Best alternatives ranged from 14.8 to 20.4 | Highest point estimate; paired advantage over MViT-v2-S remained uncertain. Retain a simple pooled-feature head. |
| VideoMAE tuning; partition 1, four held-out folds | Frozen VideoMAE: **19.3** | Fine-tuned: **24.0** | **+4.7 pp**, interval [+2.1, +8.0]. Improves its own backbone, not established superiority to matched PriVi (**25.5**). |
| Equal probability averaging; same partition 1 | PriVi: **25.5** | PriVi + fine-tuned VideoMAE: **26.7** | **+1.2 pp**, interval [−0.8, +4.0]. Offer the combination; retain PriVi as the source-configured default. |

The architecture-matched frozen **PriVi versus V-JEPA** comparison favoured
PriVi by **4.5 macro-F1 points**, with a recording-bootstrap 95% interval
**[1.2, 7.2]**. This supports using its primate-trained features in this protocol;
it does not isolate every upstream pretraining difference. Logistic regression
was retained because the head comparisons did not establish a reliable MLP gain.

24.9 averages three partitions; 25.5 is the matched partition-1 result. Settings were selected using CV, so these are development estimates. [CV](notebooks/classifier_v3_phase_a_cv_recordings.ipynb), [fine-tuning comparison](notebooks/classifier_v3_phase_a2_finetune_test.ipynb), [final test](notebooks/classifier_v3_final_test.ipynb).

<details>
<summary>Evidence: recording validation and backbone selection</summary>

A backbone is the pretrained feature extractor; frozen means its weights stay unchanged while a small classifier head is fitted. Eight frozen backbones with logistic-regression/MLP heads were compared. A three-recording validation ranking did not hold on test, motivating **four recording folds repeated over three partitions**. Out-of-fold predictions exclude that recording from fitting. Macro-F1 weights each behaviour equally rather than letting frequent resting examples dominate.

</details>



<details>
<summary>Classifier errors and unevaluated ideas</summary>

The retained per-class analysis identifies eating and object manipulation as
weaknesses relative to resting and moving. Fine hand/object detail may be
difficult in a 224×224 whole-chimp crop; that explanation was not isolated
experimentally. Class/recording imbalance also limits interpretation. These
selected class observations are not a second overall performance estimate.

The ordered-versus-shuffled temporal-CNN comparison exists as code, but its
notebook has no executed outputs in this checkout. It is not a completed null
result or evidence that motion/order is irrelevant. Recover run evidence or
complete a controlled experiment before making that claim. Later local-plus-global
context used visual features; early count/proximity fusion was a different idea.
[CV/per-class evidence](notebooks/classifier_v3_phase_a_cv_recordings.ipynb) ·
[Temporal-head implementation](notebooks/classifier_v3_temporal_heads.ipynb).

</details>

### Smoother labels are not necessarily more accurate

**Purpose:** Reduce label flicker while checking whether behaviour accuracy transfers to held-out recordings.

**Finding:** Smoothing greatly reduced label switching but lowered held-out macro-F1 for the main classifiers. The application's smoother labels should not be presented as a demonstrated accuracy improvement.

**Decision:** Present deployed smoothing as a stability trade-off, and investigate alternatives on development data rather than tuning on the displayed test.

<details>
<summary>Evidence: smoothing accuracy and label stability</summary>

Smoothing addressed flicker. The combination's development-CV macro-F1 rose **26.7 → 28.7** at its selected 21-sample window, with switches **25.29 → 3.15 per chimp-minute**. A common nominal 8.4-second setting was then reported on the four test recordings:

| Final model; 7,067 test windows | Macro-F1 none | Macro-F1 smoothed | Switches/chimp-minute, before → after |
| --- | ---: | ---: | ---: |
| PriVi/logreg | **15.7** | 12.8 | 29.35 → 3.75 |
| Fine-tuned VideoMAE-B | **18.3** | 15.2 | 21.74 → 2.82 |
| Equal-weight combination | **18.1** | 15.8 | 21.56 → 2.50 |

Flicker fell, but the development macro-F1 benefit did **not** transfer to these test models. PriVi's behaviour macro AP rose **20.5 → 28.0** while macro-F1 fell: ranking AP cannot replace the chosen-label metric. The app still applies smoothing; this README does not change it or present unsmoothed scores as postprocessed accuracy.

These component results use annotated crops/tracks at 0.4-second cadence; the app uses predicted tracks and every-frame anchors. This is **not measured end-to-end application F1**. Test intervals resample 128 chimp-tracks in four recordings, not training runs. Smoothing was selected on existing CV predictions, not nested evaluation. [Smoothing development](notebooks/classifier_v3_temporal_smoothing.ipynb), [smoothed test](notebooks/classifier_v3_final_test_smoothed.ipynb), [runtime](UI/v3_classifier.py).

</details>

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

The CUDA command targets compatible NVIDIA systems; choose the CPU wheel index for CPU-only use. Optional comparison detectors need their additional packages from [requirements-detector-model-comparison.txt](requirements-detector-model-comparison.txt). Fresh-install and current-inference limitations are stated below; specialist reproduction instructions are optional at the end of this section.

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

## Repository and reproducibility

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
tests/                     Data/pipeline/experiment contract checks
tools/                     Analysis, verification and notebook-generation tools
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

## Limitations and future work

<details>
<summary>Future work: observed bottlenecks and proposed tests</summary>

| Observed bottleneck | Justified next step; not completed here |
| --- | --- |
| Missing accurate candidates, ordering mistakes and crowded suppression coexist | Test candidate/refinement robustness separately from ranking; assess any Soft-NMS policy at matched FP budgets, latency and downstream false tracks. |
| Selected augmentation gains did not establish overall robustness | Use a larger fixed real-difficulty cohort with ordinary-case safeguards and new recordings; separate donor recognition from host recovery. |
| Smoothing reduced flicker but hurt main-model test F1 | Evaluate shorter/adaptive or causal smoothing on development data, including short-action recall and gap/ID sensitivity; do not tune on the displayed test. |
| Strong recording effects and rare behaviours | Keep recording-based evaluation and per-class support; obtain an independently collected holdout before stronger generalisation claims. |
| Expensive every-frame inference and variable historical runtime | Benchmark cadence/batching with controlled hardware and end-to-end quality; reduced-update sampling remains a partial result. |
| Single in-process queue; potentially ephemeral cloud storage | Durable jobs, persistent storage and access controls are needed for a larger shared service. Model adapters are an extension point, not demonstrated multi-user scalability. |

</details>

Detector misses, fragmentation and identity swaps propagate into clips and behaviour summaries. Outputs do not establish biological identity, welfare state or verified interaction partners. Predicted labels and estimated durations require human review.

## Credits

Foundations include [PriVi](https://github.com/ecker-lab/privi), [V-JEPA](https://github.com/facebookresearch/jepa), [VideoMAE](https://github.com/MCG-NJU/VideoMAE), [TorchVision](https://github.com/pytorch/vision), [RF-DETR](https://github.com/roboflow/rf-detr), [Ultralytics](https://github.com/ultralytics/ultralytics) and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), plus the tracking/evaluation libraries recorded with experiments. ChimpACT, PanAf500 and ChimpBehave retain source attribution/terms; see the official sources in [the dataset section](#sources-and-what-we-received).

`TODO_VERIFY` final bibliography, data/weight access links and project licence before publication. Credentials belong in environment/hosting secrets, never committed cells or this README.
