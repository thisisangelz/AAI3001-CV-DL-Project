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
- [Individual contributions](#individual-contributions)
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

Early joint feasibility work already used detectors, including prompted Grounding DINO for chimps/enrichment objects, and contained pose-training code. **E04 starts the focused detector evaluation narrative; it is not claimed to be the first detector use or first-ever training.**

Detector AP scores use a 0–100 scale; **pp** means percentage points. Operating recall/precision require a confidence cutoff and match IoU, stated with their results. Different evaluation protocols are not one cumulative improvement curve.

### Establishing the bottleneck and selecting a detector

**Purpose:** Explore the E04 detector baseline and whether changing the detector or tracker addresses the upstream bottleneck.

**Finding:** Detection was an upstream bottleneck. RF-DETR Small won the pilot AP comparison; ByteTrack improved association with an FP/MOTA trade-off.

**Decision:** Carry RF-DETR into focused training; treat improved tracking association separately from its false-positive cost.

<details>
<summary>Evidence: E04 baseline and detector/tracker comparison</summary>

E04 explored Faster R-CNN ResNet with IoU tracking. On 372 validation frames at confidence 0.85, precision was **48.81%**, recall **56.10%**, FP/frame **1.218**. Ground-truth-box versus predicted-box tracking identified an upstream detection limitation. Full AP50:95 was not saved for E04.

The next comparison tested whether stronger detectors/association helped. On the **same 579 validation frames**, confidence 0.50 and match IoU 0.50:

| Detector | AP50:95 | Operating recall | Precision | FP/frame |
| --- | ---: | ---: | ---: | ---: |
| Faster R-CNN ResNet | 28.52 | 71.20 | 38.56 | 2.865 |
| YOLO26m | 23.92 | 46.24 | 79.06 | 0.309 |
| RF-DETR Small | **54.94** | 68.26 | **87.09** | **0.256** |

RF-DETR was carried into focused training. ByteTrack improved association over IoU with this detector—ID switches **81 → 28**, IDF1 **55.52 → 58.88**—but tracked FPs increased **148 → 279** and MOTA fell **52.60 → 48.56**. This was a trade-off, not a universal tracker win. [Baseline](notebooks/chimp_detector_tracker_baseline.ipynb), [comparison](notebooks/chimp_detector_tracker_comparison.ipynb), [tracking evidence](docs/detector_metrics_review/evidence/e05_tracking.csv).

</details>

### RF-DETR coverage, data and cost

**Purpose:** Test whether more training coverage, image detail and context improve detection within practical computation limits.

**Finding:** Higher resolution improved AP and recall but increased FPs and call time. Context-crop gains were source-dependent.

**Decision:** Treat higher resolution and context crops as trade-offs, and establish a fresh merged-data baseline before comparing later recipes.

<details>
<summary>Evidence: RF-DETR coverage, resolution and cost</summary>

The full eligible ChimpACT pool improved matched-validation recall **63.29 → 68.95**, but AP50:95 only **44.82 → 45.11**, with FPs **374 → 436**. Resolution then tested whether more image detail helped geometry:

| Same 1,671 validation frames | AP50:95 | AP75 | Recall at 0.50 | FP | Mean call ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR 512 | 45.11 | 43.08 | 68.95 | 436 | 28.98 |
| RF-DETR 640 | **47.09** | **45.50** | **76.21** | 526 | 34.20 |

The RF-DETR control already used native random cropping. Targeted context crops
changed the framing/detail mixture; they were actually applied on about **6.35%**
of draws. The modest AP change does not establish reduced background memorisation
as its cause. [Crop experiment](notebooks/chimp_rfdetr_merged_training.ipynb).

640 improved coverage/localization, with 90 extra FPs and about **18% more call time**. The fresh merged baseline established a new data protocol rather than extending that score curve. Targeted context crops changed merged macro AP **68.76 → 69.04**, but **ChimpACT lost 0.50 points while PanAf gained 1.05**: a conditional option. Batching probes helped throughput; freezing early blocks saved only about 2.8% per update without establishing final accuracy retention. [Tuning](notebooks/chimp_rfdetr_tuning.ipynb), [512/640 report](docs/detector_metrics_review/evidence/e07_resolution.csv), [merged/crop experiments](notebooks/chimp_rfdetr_merged_training.ipynb).

</details>

### Why investigate MobileNet when RF-DETR was more accurate?

**Purpose:** Compare detection quality with measured inference cost to choose a practical model for further investigation.

**Finding:** MobileNet became the efficient diagnostic/experimental path. RF-DETR remained the AP leader, so the pivot was not an accuracy victory over RF-DETR.

**Decision:** Use MobileNet for the efficient diagnostic/experimental path; retain RF-DETR as the stronger AP reference.

A seven-recipe reassessment measured accuracy on v3 validation and common-machine FP32, batch-one latency:

| Selected benchmark reference | Macro AP50:95 | ChimpACT AP | PanAf AP | Median call ms |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n | 45.31 | 34.59 | 56.03 | 22.24 |
| Faster R-CNN MobileNetV3-Large FPN control | 46.11 | 38.55 | 53.66 | **20.07** |
| RF-DETR Nano | 66.86 | 64.31 | 69.42 | 24.69 |
| RF-DETR Small reference | **69.14** | **67.73** | **70.55** | 26.09 |

These are **recipe comparisons** on v3 validation with common-machine FP32, batch-one latency, not architecture-only ablations or verified accuracy scores of live deployed assets.

<details>
<summary>Evidence: detector recipes and operating points</summary>

MobileNet became the efficient two-stage diagnostic/experimental path; RF-DETR remained the AP leader. Nano offered substantial extra accuracy for only about 4.62 ms more than MobileNet. These are **recipe comparisons**, with family-specific training and an existing RF-DETR crop/EMA reference, not architecture-only ablations or verified scores of live deployed assets. [Notebook](notebooks/detector_model_comparison.ipynb), [full results](docs/detector_metrics_review/evidence/e12_seven_detectors.csv), [achieved FP-budget points](docs/detector_metrics_review/evidence/e12_operating_points.csv).

</details>



### Diagnosing generalisation and suppression

**Purpose:** Identify why useful detections disappear and whether suppression, score ordering or recording exposure can improve generalisation.

**Finding:** A generalisation gap persisted. Soft-NMS gained **0.97 AP points**, but ChimpACT FP/frame rose **2.502 → 5.777** at confidence 0.05; quality/ranking changes did not establish a useful overall upgrade.

**Decision:** Do not adopt Soft-NMS unconditionally or claim a loss-based fix; assess recall gains against false positives and investigate distinct bottlenecks.

<details>
<summary>Evidence: generalisation gap and Soft-NMS trade-offs</summary>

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

The score-quality experiments tested different mechanisms, rather than simply
training the same model for longer:

| Experiment | Change and purpose | Full-validation source-macro AP50:95 | Finding / decision |
| --- | --- | --- | --- |
| Frozen box-quality head | Train only an extra IoU predictor from cached frozen features; use predicted quality to choose geometry. | Control **46.11**; retain selected box's own score **43.85**; cluster-score variant **46.32**. | The best variant gained only **0.21 pp**; its paired median call time increased **22.76 → 28.87 ms**. No worthwhile overall accuracy/cost upgrade established. |
| Quality-aware classification targets | Replace hard foreground targets with soft targets `[1−q, q]`, where `q` is detached refined-box IoU; keep native box objectives. | **46.11 → 45.93** | No overall gain. Softening targets can weaken foreground confidence; the audit did not isolate a unique cause. |
| Recording-balanced exposure | Keep equal source probabilities, then sample components uniformly before frames. | At **fixed epoch 12**, **45.24 → 42.07 (−3.18 pp)** from unrounded scores | ChimpACT lost **6.91 pp**. Restore the original frame sampler; equal exposure is not automatically useful diversity. |
| Promotion-only ranking | Keep native losses and add a small penalty promoting a tighter box above a poorer same-animal competitor. | **46.11 → 46.16**; **+0.06 pp** from unrounded scores | No useful overall gain established. Investigate actual ordering and pair coverage instead of assuming a stronger weight will work. |

The ranking addition is `L = L_native + λ max(0, 0.2 + stopgrad(s_loose) − s_tight)`
on eligible sampled pairs, using chimp-minus-background logits. The weight ramps
to 0.02. Geometry and the loose score are detached for this term; native losses
still train both boxes. Shared features can change other predictions, so this is
not a guarantee of unchanged ordinary-case performance. These are single-seed
comparisons with historical controls; the epoch-12 sampling row is not a
best-checkpoint comparison. The quality-head latency session is separate from
the earlier detector latency table. Changed loss definitions also make raw loss
magnitudes unsuitable as a common success metric.

**What the mechanism checks established:**

- In a temporally spaced diagnostic pool (1,900 ChimpACT / 2,016 PanAf frames),
  matching available count/size/edge/box-overlap conditions reduced the control's
  PanAf advantage from **15.24 to 7.78 AP points**. The strict comparison used
  352 frames/source, from two ChimpACT and 17 PanAf components. Composition explains
  part of the difference; visibility, annotation and recording effects remain.
- The ranking audit did not show consistent ordering improvement even on training
  examples, so a simple “learned on train, failed to transfer” explanation was
  unsupported. The auxiliary gradient was active; activity alone was insufficient.
- Of 42 audited targets losing accurate boxes, only 20 had an inference-time pair
  satisfying the reconstructed ranking gates. This is checkpoint-time eligibility,
  not a replay of historical training pairs. Other targets lacked accurate
  candidates before final suppression and could not be rescued by ranking alone.

These findings support separating candidate quality, score ordering and suppression,
then testing data efficiency and realistic augmentation. Box overlap and brightness
are proxies: selected frames were also inspected for true physical overlap,
obstructions and confounds. A diagnostic subset or GT-assisted oracle is not a
whole-validation score or a deployable improvement.
[Head experiment](notebooks/detector_box_quality_head.ipynb) ·
[Quality-target experiment](notebooks/mobilenet_boxquality.ipynb) ·
[Ranking/mechanism audit](notebooks/mobilenet_experiment_rankingloss.ipynb) ·
[Sampling postmortem](notebooks/mobilenet_experiment_sampling.ipynb).


</details>

### Can fewer presentations retain performance?

**Purpose:** Test whether selecting informative frames preserves performance with fewer optimiser updates.

**Finding:** Informed selection recovered **1.36 AP points versus reduced random sampling**, but missed the ChimpACT safeguard. Fewer updates did not translate into demonstrated comparable wall-time savings for that run.

**Decision:** Keep reduced-update selection as a partial result; it did not satisfy the ChimpACT safeguard or establish comparable wall-time savings.

<details>
<summary>Evidence: training budget, performance and runtime</summary>

A training-only redundancy inventory motivated reduced-budget random/informed selection. The hypothesis was that informative selection would retain more performance than random selection at the same reduced update budget. All arms completed 25 epochs; full budget is a historical control. Scores use selected checkpoints on the same v3 validation pool. Work hours sum recorded training/validation, excluding pauses.

| Run | Optimizer updates | Macro AP50:95 | ChimpACT AP | Work hours |
| --- | ---: | ---: | ---: | ---: |
| Full control | 23,850 | **46.11** | **38.55** | 8.60 |
| Reduced random | 17,875 | 44.40 | 35.71 | **4.22** |
| Reduced informed | 17,875 | 45.76 | 37.58 | 8.48 |

Informed selection recovered **1.36 AP points versus random**, but missed the predeclared ChimpACT safeguard: its **0.97-point loss** exceeded the allowed 0.50. A broad slowdown affected training, validation and CPU scoring; selection cost only 9.54 seconds overall. Later matched probes gave about 0.372 seconds/update for both reduced arms. **25.1% fewer updates was demonstrated; comparable wall-time savings for the informed run was not.** [Experiment](notebooks/mobilenet_experiment_budget.ipynb), [scores](docs/detector_metrics_review/evidence/e22_budget_accuracy.csv), [timing diagnosis](docs/detector_metrics_review/evidence/e23_timing_diagnosis.json).

</details>

### Domain augmentation: targeted benefits without a general win

**Purpose:** Test domain-specific obstruction, lighting and overlap/appearance augmentation against real difficult cases and overall validation performance.

**Finding:** Selected real difficult cases improved, but no clear overall AP gain was established. The deployed overlap/appearance variant had a ChimpACT gain with a PanAf trade-off.

**Decision:** Keep the deployed overlap/appearance variant available as a conditional trade-off; do not present it as an overall accuracy winner.

Three fresh-initialization runs kept the original sampler, native losses and 25-epoch budget, changing obstruction, lighting, or appearance-plus-chimp-paste augmentation. Cutouts came from reviewed training data. The hypothesis was improved real difficult-case performance without ordinary-case regression.

| Augmentation | Macro AP change | ChimpACT change | PanAf change | Intended real targets detected: control → variant |
| --- | ---: | ---: | ---: | --- |
| Obstruction | −0.49 pp | −0.47 pp | −0.51 pp | 7 → 9 / 20 |
| Lighting | +0.03 pp | −0.36 pp | +0.43 pp | 7 → 9 / 16 |
| Overlap + appearance | +0.07 pp | +0.58 pp | −0.43 pp | 15 → 16 / 31 |

Full-validation AP50:95 changes are relative to the control above. Target counts use **selected real panels**, respectively 18 / 11 / 17 frames, confidence ≥0.50 and one-to-one IoU ≥0.50. These small panels illustrate targeted effects, not representative effect sizes or established overall improvements. Synthetic overlap gains were largely donor recovery: pasted chimps **2/39 → 33/39**, affected original chimps only **31/39 → 35/39**. Real overlap recovery at IoU 0.75 stayed **4/31 → 4/31**.

**Deployment role:** the team confirms this overlap/appearance variant is live MobileNet 2. A retrospective rationale for keeping it available is its zoo-like ChimpACT point gain at MobileNet's practical cost. That does not establish a universal winner: PanAf regressed, overall AP was approximately unchanged and RF-DETR remains the stronger AP reference.

<details>
<summary>Evidence: annotated cases and evaluation safeguards</summary>

**What the augmentations did.**

| Arm | Project-specific intervention | Measured exposure during training |
| --- | --- | --- |
| Obstruction | Synthetic branch/foliage-shaped occluders inside eligible chimp boxes, with geometric coverage/edge safeguards. Existing hidden anatomy is unknown, so box-area coverage is not a visible-body percentage. | Applied on **23.67%** of presentations. |
| Lighting | Smooth spatial shadow/gain variation and mild gamma changes, without moving boxes. | Applied on **29.98%** of presentations. |
| Overlap + appearance | Paste from **eight reviewed training-derived chimp cutouts**, adding a donor box while preserving original labels; also vary appearance. | Paste **14.82%**, appearance **29.99%**, any augmentation **40.33%**; categories overlap. |

Each run used **381,600 presentations / 23,850 updates** over 25 epochs, not that
many unique images. Training hardware differed, so these runs do not establish
a controlled augmentation-speed ranking. The combined overlap/appearance arm
does not isolate which of its two changes caused an effect.

**Operating-point check for the deployed overlap/appearance variant.** Same
full validation and cache evaluator; confidence **0.50**, match IoU **0.50**.
Recall/precision use a 0–100 scale. Compare within this table.

| Source / model | Recall | Precision | TP | FP |
| --- | ---: | ---: | ---: | ---: |
| ChimpACT / control | 64.88 | 74.25 | 4,515 | 1,566 |
| ChimpACT / overlap + appearance | 65.24 | 74.40 | 4,540 | 1,562 |
| PanAf / control | 80.91 | 89.51 | 17,652 | 2,068 |
| PanAf / overlap + appearance | 79.47 | 89.88 | 17,338 | 1,952 |

The small ChimpACT point gain comes with lost PanAf recall. ChimpACT's paired
recording-bootstrap recall-change interval was **−0.71 to +1.04 pp**, including
zero and based on only three validation components; this is not a training-seed
uncertainty estimate. It does not establish a reliable overall upgrade.
[Operating counts](docs/detector_metrics_review/evidence/e24_derived_counts.csv) ·
[Recorded augmentation exposure](docs/detector_metrics_review/evidence/e24_actual_augmentation.csv).

![Selected real validation examples: paired control and augmentation predictions against the same target ground truth, with two gains and an overlap/log regression](docs/readme_assets/augmentation_real_cases.png)

*Same frame/crop within each column, unchanged exposure. Orange: target GT; dashed green: qualifying prediction; grey: retained box below confidence 0.50, not a counted detection. Scores/IoUs are labelled. Matching uses all native GT, although only the focus target is drawn. Outcome-selected illustrations include confounds—post plus frame edge; overlap plus log—and do not estimate frequency.* [Comparison notebook](notebooks/mobilenet_augmentation_comparison.ipynb), [full-validation AP](docs/detector_metrics_review/evidence/e24_augmentation_ap.csv), [real/synthetic counts](docs/detector_metrics_review/evidence/e25_real_synthetic.csv).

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
