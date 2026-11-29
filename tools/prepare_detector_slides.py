"""Prepare source-backed detector slide content; no models are executed."""
import base64
import json
from pathlib import Path
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "detector_presentation"
DEST.mkdir(parents=True, exist_ok=True)
records = {r["id"]: r for r in json.loads((ROOT / "docs/detector_journey_audit/journey_records.json").read_text(encoding="utf-8"))["records"]}
slides = []


def add(title, refs=(), purpose="", method="", finding="", decision="", table=None, image=None, caption="", note="", layout="study", stage="Progression", chart=None):
    sources = []
    details = []
    for key in refs:
        r = records[key]
        details.append("\n".join(f"{k.upper()}: {r[k]}" for k in ["problem", "hypothesis", "experiment", "findings", "decision"]))
        sources.extend(f"{(ROOT / s['path']).as_posix()}\n{s['detail']}" for s in r["sources"])
    notes = "PRESENTATION NOTES\n" + note + "\n\n" + "\n\n".join(details) + "\n\nSOURCES\n" + "\n\n".join(dict.fromkeys(sources))
    slides.append(dict(title=title, purpose=purpose, method=method, finding=finding, decision=decision, table=table, image=str(ROOT / image) if image else None, caption=caption, notes=notes, layout=layout, stage=stage, chart=chart))


add("Detector section: slide guide", layout="wide", stage="Navigation", finding="The progression starts with the first supervised detector baseline (E04). Dataset curation is covered by the preceding team section.", table=[
 ["Stage", "Slides", "Question"],
 ["Baseline and selection", "3–7", "Which detector and tracker should we investigate?"],
 ["MobileNet diagnosis", "8–10", "How well does it transfer, and where are boxes lost?"],
 ["Suppression, losses and sampling", "11–18", "Which mechanisms respond to intervention?"],
 ["Training efficiency", "19–22", "Can fewer updates preserve performance?"],
 ["Domain augmentation", "23–28", "Do synthetic difficulties help real animals?"],
 ["Synthesis", "29–30", "What did the experiments establish?"],
 ["Q&A appendix", "31 onward", "Methods, fairness, limitations and deployment"]
], decision="Select complete experiment stories. Each study has its purpose, method, evidence and decision in the slide or speaker notes.")

add("Initial detector baseline", ["E04"],
 purpose="Problem: detection errors could damage per-chimp tracks. Hypothesis: perfect-box tracking would reveal the detector's contribution.",
 method="Fine-tune Faster R-CNN ResNet-50/FPN on 2,000 frames. Compare the same IoU tracker using GT boxes and detector boxes on 372 validation frames.",
 table=[["Validation metric", "GT boxes", "Detector boxes"],["Track coverage", "100%", "56.10%"],["ID switches", "7", "24"],["Never-matched tracks", "0", "51"]],
 finding="Missed and false detections materially degraded tracking.", decision="Compare stronger detectors and association methods. Detector IDs remain anonymous within each video.", caption="Early custom tracking definitions. These switch counts are separate from later TrackEval metrics.")

add("Initial model and tracker selection", ["E05"],
 purpose="Hypothesis: better localisation and low-confidence association would improve the per-animal pipeline.",
 method="Ten-epoch pilots. Shared frames and recording-disjoint splits. Three detectors with IoU, ByteTrack and OC-SORT give nine pipelines.",
 table=[["Detector", "Pilot AP50:95"],["Faster R-CNN ResNet", "28.52%"],["YOLO26m", "23.92%"],["RF-DETR Small", "54.94%"],["RF-DETR + ByteTrack", "HOTA 52.49%"]],
 finding="RF-DETR Small led the tested detector recipes. ByteTrack gave the strongest measured RF-DETR pipeline.", decision="Select RF-DETR Small provisionally and develop it on a broader training pool.", caption="579 pilot validation frames. Ten epochs do not establish each architecture's optimum.")

add("RF-DETR refinement", ["E06","E07","E11"], layout="wide",
 purpose="Test broader training exposure, more image detail and targeted context views.",
 table=[["Experiment", "Matched result", "Trade-off"],["Pilot vs full-data 512", "44.82% vs 45.11% AP", "Only +0.29 points"],["512 vs 640", "45.11% vs 47.09% AP", "Mean call: 28.98 vs 34.20 ms"],["640 fixed-score counts", "Recall: 68.95% vs 76.21%", "False positives: 436 vs 526"],["V3 targeted crops", "68.76% vs 69.04% source mean", "ChimpACT −0.50, PanAf +1.05 points"]],
 finding="Resolution produced a useful improvement. Targeted crops produced a modest source-dependent trade-off.",
 decision="Retain RF-DETR as an accuracy reference. Judge changes against both quality and execution cost.", caption="The crop row uses the later v3 split and evaluator. Its AP values are a separate comparison.", note="Brief RF-DETR development slide. The pilot's 54.94% on 579 frames must not be compared directly with the full-data 45.11% on 1,671 frames. The matched pilot re-evaluation was 44.82%. The crop model later serves as the existing RF-DETR Small reference in the seven-recipe benchmark.")

add("Detector consequences of the merged dataset", ["E08","E09"],
 purpose="A detector needs complete boxes for each admitted frame. Related recordings must stay together across splits.",
 method="Consume the frozen v3 detector view. Use native full-scene ChimpACT and PanAf annotations. Keep focal-only ChimpBehave out of ordinary detector training.",
 table=[["Frozen detector view", "Training", "Validation"],["ChimpACT", "11,362", "1,900"],["PanAf chimp", "8,964", "20,144"],["Total frames", "20,326", "22,044"]],
 finding="Equal-source AP prevents the much larger PanAf validation pool from dominating selection.",
 decision="Start fresh with the new split. Historical ChimpACT-only RF-DETR is an exposed reference, with 900 current validation frames previously seen in training.", caption="Dataset construction details belong to the preceding team section. This slide explains the detector contract.")

add("Seven-detector reassessment", ["E12"], layout="wide",
 table=[["Detector recipe", "ChimpACT AP", "PanAf AP", "Mean AP", "Median ms"],["YOLO26n", "34.59", "56.03", "45.31", "22.24"],["YOLO26s", "34.78", "53.29", "44.03", "22.01"],["YOLO26m", "29.50", "47.55", "38.53", "25.05"],["Faster R-CNN MobileNet", "38.55", "53.66", "46.11", "20.07"],["Faster R-CNN ResNet", "50.88", "61.58", "56.23", "76.29"],["RF-DETR Nano", "64.31", "69.42", "66.86", "24.69"],["RF-DETR Small*", "67.73", "70.55", "69.14", "26.09"]],
 finding="MobileNet gave the fastest measured detector path. RF-DETR retained a substantial accuracy advantage.",
 decision="Investigate MobileNet as an efficiency-focused development branch. The final deployment choice still depends on application requirements.", caption="AP50:95 in %. Common-machine FP32 batch-1 latency. *Small retains its separate native/EMA/context-crop recipe.",
 note="Do not claim a pure architecture-only comparison. Six models use the comparison suite recipe, while RF-DETR Small is the existing native trained reference. Common evaluation controls data and inference scoring, but native training recipes and training hardware differ. No measured hard latency constraint here proves that MobileNet is the optimal deployment model.")

add("MobileNet control and comparison protocol", ["E12","E19","E24"], layout="columns",
 purpose="Establish a fixed reference for all later interventions.",
 method="Original COCO initialization and seeded two-class head. RGB 512, FP32, physical batch 2 and effective batch 16. Native losses and original flip augmentation.",
 finding="Equal expected source exposure with replacement. 15,264 presentations and 954 updates per epoch. Full validation every epoch. Strict-best equal-source AP50:95 selects the checkpoint.",
 decision="Control: 25 completed epochs, selected epoch 20, 46.11% source-mean AP50:95. Start training interventions from original initialization.",
 caption="Later fixed-budget studies retain 25 epochs but disable adaptive stopping. Historical controls remain subject to seed/hardware variation.")

add("External evaluation and the generalisation gap", ["E17","E19"],
 purpose="Hypothesis: strong fit to familiar footage may not transfer to new recordings.",
 method="Freeze the epoch-20 detector. Evaluate 46,604 collaborator-reviewed external frames. Expand train/validation diagnostics to recording-covering samples.",
 table=[["Assessment", "Result"],["ChimpACT validation AP", "38.55%"],["PanAf validation AP", "53.66%"],["Reviewed external pooled AP", "28.12%"],["ChimpACT recording-mean gap", "+40.57 points"],["PanAf recording-mean gap", "+19.45 points"]],
 finding="A substantial fit/transfer gap persists beyond the initial 64-frame training sample.",
 decision="Investigate causes. Recording/domain/annotation differences remain competing explanations for the gap.", caption="External pooled AP and per-source AP use different populations. Gaps use sampled mean-recording AP, not full-set AP subtraction.")

add("Where do accurate candidates disappear?", ["E13","E16"],
 purpose="Hypothesis: some good boxes already exist but lose during score filtering and final suppression.",
 method="Trace native RPN, RoI refinement, scoring and NMS. Verify output parity. Use 128 representative frames per source, with recording weights.",
 table=[["IoU .75 candidate opportunity", "ChimpACT", "PanAf"],["Before final NMS", "73.46%", "76.61%"],["Native final output", "48.76%", "63.88%"]],
 finding="Final selection removes substantial tight-box opportunity. Other targets have no accurate candidate before NMS.",
 decision="Test suppression and quality-aware scoring. Preserve localisation/missing-candidate failure as a separate branch.", caption="One-to-one geometric opportunity ignores score order. It is a sample estimate, not AP or an achievable performance forecast.")

add("Soft-NMS: a change without retraining", ["E14"],
 purpose="Hypothesis: decaying scores of overlapping competitors will retain useful boxes that hard NMS deletes.",
 method="Replay fixed variants on saved candidates, then evaluate linear Soft-NMS on all 22,044 validation frames using unchanged control weights.",
 table=[["Source mean", "Hard NMS", "Linear Soft-NMS"],["AP50:95", "46.11%", "47.07%"],["AP75", "46.69%", "49.14%"],["AR100", "54.18%", "60.64%"],["AP50", "78.35%", "77.78%"]],
 finding="AP50:95 improves by 0.97 points. AP50 decreases, and a high-score operating point does not gain recall.",
 decision="Retain a useful suppression option. Validate thresholds and runtime before adoption.", caption="Soft-NMS preserves coordinates and cannot create missing candidates.")

add("Frozen box-quality head", ["E15"],
 purpose="Hypothesis: a small learned quality predictor can select tighter boxes without retraining the backbone.",
 method="Cache RoI features from 4,096 training and 256 monitor frames. Train the small head. Compare score replacement and cluster-based scoring on full validation.",
 table=[["Method", "Mean AP50:95"],["Native detector", "46.11%"],["Quality score replacement", "43.85%"],["Quality cluster score", "46.32%"],["Linear Soft-NMS reference", "47.07%"]],
 finding="Cluster scoring adds only 0.21 AP points. Its paired median latency rises from 22.76 to 28.87 ms.",
 decision="The additional head offers no clear accuracy/cost improvement. Investigate native supervision instead.")

add("Quality-aware classification targets", ["E16"],
 purpose="Hypothesis: refined-box IoU targets can align chimp confidence with localisation quality.",
 method="Replace hard positive CE targets with detached quality targets. Retain the original initialization, data, sampler and training settings.",
 table=[["Selected checkpoint", "Mean AP50:95"],["Native control", "46.11%"],["Quality-aware CE", "45.93%"],["Difference", "−0.18 points"]],
 finding="Soft quality targets weaken the positive-class push. Original proposal assignments can also disagree with refined box quality.",
 decision="Reject this replacement as an improvement. Preserve native CE in subsequent ranking experiments.", caption="Fresh sampler probes reveal a mechanism. They do not reconstruct the RoIs encountered during past training.")

add("Recording-balanced exposure", ["E18"],
 purpose="Hypothesis: long recordings dominate frame sampling and encourage recording-specific learning.",
 method="Keep equal source probability, then sample recording components equally within each source. Retain initialization and native recipe. Compare fixed epoch 12.",
 table=[["Epoch-12 AP50:95", "Original", "Balanced"],["ChimpACT", "38.36%", "31.45%"],["PanAf", "52.12%", "52.69%"],["Equal-source mean", "45.24%", "42.07%"]],
 finding="ChimpACT regresses substantially and fit gaps do not shrink. All three ChimpACT validation components lose AP.",
 decision="Retain the original sampler. Analyse the regression before trying another broad exposure change.", caption="This is equal-recording sampling. The later budget experiment preserves approximate original recording proportions.")

sampling="notebooks/work/mobilenet_experiment_sampling_artifacts/recording_balance_seed42_v1/pilot/runs/9aff61c73fec5e73/sampling_postmortem/9db552e55f40b1eb/figures/"
add("Sampling postmortem: a tighter box loses", ["E18"], layout="image", image=sampling+"R3_comparison.png",
 caption="Same ChimpACT frame, epoch 12. Original retains IoU .892. Balanced retains a looser IoU .556 box at high confidence.",
 decision="The regression includes box selection. A high score does not guarantee tight localisation.",
 note="Outcome-selected illustration R3, Natascha recording, source frame 340. Blue dashed is GT, gold is focus GT. Both panels show at most ten predictions at score .5. Colours indicate overlap and do not resolve duplicates. The balanced model has an IoU .880 candidate scoring .199 that a looser IoU .556 box scoring .960 suppresses. This is evidence of a mechanism, not its prevalence or a unique cause of the learned weights.")

add("Promotion-only ranking supervision", ["E19"],
 purpose="Hypothesis: promote a tight box over a harmful loose competitor while preserving native foreground supervision.",
 method="Add a small scheduled ranking term to native losses. Use sampled same-animal RPN-origin foreground pairs. Start from the original generic initialization and run 25 epochs.",
 table=[["Selected epoch 20", "Control", "Ranking"],["ChimpACT AP50:95", "38.55%", "38.55%"],["PanAf AP50:95", "53.66%", "53.77%"],["Source mean AP50:95", "46.11%", "46.16%"]],
 finding="The loss is active, but overall AP changes by only +0.06 points and recording fit gaps persist.",
 decision="Investigate actual ordering and loss coverage before spending more time on weight or epoch sweeps.")

add("Ranking postmortem: did ordering improve?", ["E20"], layout="wide",
 purpose="Compare the frozen models on matched train/validation conditions and trace actual suppressors.",
 table=[["Comparable targets", "Count", "Control correct order", "Ranking correct order"],["Train / ChimpACT", "64", "71.88%", "67.19%"],["Train / PanAf", "43", "60.47%", "55.81%"],["Validation / ChimpACT", "75", "36.00%", "34.67%"],["Validation / PanAf", "38", "52.63%", "55.26%"]],
 finding="Inference ordering does not improve consistently even on training images. Some harmful pairs fall outside the gates. Other targets lack good geometry.",
 decision="The evidence does not support a simple 'learned on train, failed on validation' account. Keep the remaining bottlenecks separate.", caption="64 train and 64 validation images, plus illustrations. Coarse matching and enriched overlap make this a mechanism sample.")

add("ChimpACT and PanAf under comparable conditions", ["E20","E24"],
 purpose="Hypothesis: source performance differences partly reflect different crowding, size and overlap mixtures.",
 method="Compare shared geometry bins and ordinary controls. Match training/validation bins and visually review genuine overlap, obstruction and mixed cases.",
 table=[["Validation geometry", "ChimpACT", "PanAf"],["All frames", "1,900", "20,144"],["Rectangle-overlap frames", "1,081", "1,105"],["Overlap proportion", "56.9%", "5.5%"]],
 finding="The two sources have very different scene mixtures. Rectangle overlap and mean brightness cannot certify physical occlusion or target visibility.",
 decision="Evaluate targeted interventions by source and condition, with ordinary controls and recording variation.", caption="Overlap here means any GT rectangle pair IoU > .05 in the augmentation comparison.")

add("Is enough training-frame redundancy present?", ["E21"],
 purpose="Hypothesis: nearby similar frames reduce useful visual diversity per training presentation.",
 method="Inventory all 20,326 training frames using cheap appearance/geometry descriptors. Review retained/omitted examples and simulate coverage. No detector training.",
 table=[["Candidate similarity rule", "ChimpACT", "PanAf"],["Strict", "14.8%", "30.7%"],["Balanced", "28.0%", "38.8%"],["Exploratory", "38.8%", "43.6%"]],
 finding="Similar frames exist, but descriptor similarity sometimes hides useful limb, head or viewpoint changes.",
 decision="Test a refreshed 75% budget with random exploration. Candidate similarity does not certify disposable frames.")

add("Reduced-budget selection design", ["E22"], layout="columns",
 purpose="Hypothesis: informative selection will retain more performance than random sampling at the same reduced update budget.",
 method="Both new arms: 11,440 presentations and 715 updates per epoch, 25 epochs, original initialization and native training recipe. Full validation every epoch.",
 finding="Shared proportional quotas preserve source, recording, condition, size and edge exposure. Random samples without replacement. Informed refreshes distinct strict visual groups, chooses random representatives and reserves exploration.",
 decision="Compare informed against reduced random first. Use the historical full budget as the performance reference.", caption="Up to 80% distinct-group selection per stratum. Refresh the core and representatives every epoch.")

add("Informed selection recovers part of the loss", ["E22"], layout="wide",
 table=[["Selected model", "ChimpACT AP", "PanAf AP", "Mean AP", "Total updates"],["Historical full budget", "38.55", "53.66", "46.11", "23,850"],["Reduced random", "35.71", "53.09", "44.40", "17,875"],["Reduced informed", "37.58", "53.93", "45.76", "17,875"]],
 finding="Informed gains 1.36 points over matched random. Against full training it loses 0.35 overall and 0.97 on ChimpACT.",
 decision="Partial success in using a reduced budget. It fails the predeclared 0.5-point ChimpACT safeguard.", caption="AP50:95 in %. All recordings were seen. Informed misses only two ChimpACT frame IDs across 25 epochs.")

add("Why did informed training take so long?", ["E23"],
 purpose="Test whether selection overhead or extra training explains the missing wall-time saving.",
 method="Audit draw/update ledgers, shard times and CPU scoring. Recheck the same predictions and run disposable matched timing probes.",
 table=[["Recorded work", "Time"],["Historical full budget", "8.60 h"],["Reduced random", "4.22 h"],["Reduced informed", "8.48 h"],["Informed selection only", "9.54 seconds total"]],
 finding="A slow stretch affected training, validation and CPU scoring by about 4.8–4.9×. Matched current probes gave similar seconds per update.",
 decision="Report the real update reduction separately from observed hours. The exact historical slowdown trigger remains unknown.", caption="Hours are recorded train/validation work. They are not a clean same-engine, same-session speed comparison.")

add("Domain-specific augmentation study", ["E24"], layout="wide",
 purpose="Hypothesis: training with deployment-relevant visual difficulties can improve robustness within the original update budget.",
 table=[["Arm", "Injected difficulty", "Execution"],["Obstruction", "Partial branch/foliage-style cover", "Friend 1"],["Lighting", "Uneven shadows and exposure", "Friend 2"],["Overlap + appearance", "Foreground chimp copy-paste and appearance changes", "Owner"]],
 finding="All arms retain original sampling, native losses, initialization, 512 input and 25 epochs. Every epoch gets full validation.",
 decision="Judge full-validation AP first, then intended real conditions, ordinary cases and synthetic learning separately.", caption="Shared notebook and assets. Eight reviewed TRAIN-derived cutouts. Different GPUs prevent a pure augmentation wall-time comparison.")

add("Augmentation exposure and safety", ["E24","E25"],
 purpose="Check that the intended intervention actually occurred and labels remained usable.",
 method="Use training-only assets and recorded transforms. Preserve box extrema, limit occluder coverage and reject unsafe proposals. Record actual application rates.",
 table=[["Actual training exposure", "Presentations"],["Obstruction applied", "23.67%"],["Lighting applied", "29.98%"],["Chimp pasted", "14.82%"],["Appearance applied in overlap arm", "29.99%"],["Either overlap intervention", "40.33%"]],
 finding="Attempt probability differs from applied probability because safety checks reject transforms.",
 decision="Treat overlap plus appearance as a combined intervention. Synthetic realism and reused donors limit interpretation.")

add("Overall augmentation performance", ["E24"], layout="wide",
 table=[["Model", "ChimpACT AP", "PanAf AP", "Mean AP", "Change"],["Control", "38.55", "53.66", "46.11", "Reference"],["Obstruction", "38.08", "53.15", "45.61", "−0.49"],["Lighting", "38.19", "54.09", "46.14", "+0.03"],["Overlap + appearance", "39.13", "53.23", "46.18", "+0.07"]],
 finding="Obstruction regresses overall. Lighting and overlap plus appearance are approximately unchanged on the main benchmark.",
 decision="No broad augmentation winner is established. Targeted benefits need separate evidence.", caption="Full 22,044-frame validation. Selected checkpoints after 25 epochs, one seed per arm. AP50:95 and changes in points.")

add("Real difficult cases: modest targeted gains", ["E25"], layout="wide",
 table=[["Corresponding arm", "Affected targets", "Control hits", "Arm hits", "Frame AP50:95"],["Obstruction", "20 in 18 frames", "7/20", "9/20", "41.58 to 42.26"],["Lighting", "16 in 11 frames", "7/16", "9/16", "36.70 to 41.51"],["Overlap + appearance", "31 in 17 frames", "15/31", "16/31", "31.95 to 33.60"]],
 finding="Each intended arm gains some affected targets, but gains are small. Other augmentation arms can also improve these panels.",
 decision="Report selected diagnostic benefits. These panels do not demonstrate an overall or independent-test improvement.", caption="Confidence and IoU ≥ .5. Seven recording components per panel. Assistant visual review. Lighting panel is PanAf only.")

add("Synthetic cases: learning does not guarantee transfer", ["E25"], layout="wide",
 table=[["Corresponding arm", "Original-host hits", "Frame AP50:95"],["Obstruction", "34/40 to 38/40", "59.01 to 69.71"],["Lighting", "34/41 to 35/41", "58.76 to 59.47"],["Overlap + appearance", "31/39 to 35/39", "28.35 to 53.19"]],
 finding="In synthetic overlap, familiar pasted donors improve from 2/39 to 33/39 detections. They account for 31 of 35 net extra correct detections.",
 decision="Large synthetic gains mostly concern the donor distribution. Real overlap tight-box recall at IoU .75 stays 4/31 for both models.", caption="Hits concern affected original hosts. AP includes ALL GT, including pasted donors. The 31/35 count is not an AP decomposition.")

add("Real examples: gains and a regression", ["E25"], layout="image", image="notebooks/work2/aug_test/aba6c64a63/documentation/compact_real_case_evidence.png",
 caption="Orange: GT. Green: qualifying detection. Grey: retained box below the score cutoff. Original exposure/contrast is preserved.",
 decision="Obstruction and lighting gains coexist with an overlap-model loss. Use aggregate counts to describe frequency.",
 note="Outcome-selected illustrations: R007 G3 obstruction gain, confidence .402 to .614; R009 G0 lighting gain, .094 to .771; R026 G0 overlap/log regression, .830 to .467. Fixed confidence .5 and IoU .5. The control already had fairly accurate low-confidence boxes in the first two cases, so these gains include confidence effects. The overlap example has mixed conditions. Do not claim isolated causal attribution from the still images.")

add("What the detector experiments established", ["E07","E14","E18","E19","E22","E24"], layout="wide",
 table=[["Outcome", "Evidence", "Interpretation"],["Measured gain", "RF-DETR 640: +1.97 AP points", "More detail helps with cost/FP trade-offs"],["Measured gain", "MobileNet Soft-NMS: +0.97 points", "Final suppression is worth addressing"],["Regression / neutral", "Recording balance −3.18; ranking +0.06", "These interventions did not fix the gap"],["Partial efficiency success", "Informed +1.36 over reduced random", "Useful selection, incomplete preservation"],["Targeted benefit", "Small real-case augmentation gains", "No broad generalisation improvement"]],
 decision="Use the evidence to retain useful options and reject unsupported claims. A failed hypothesis still narrows the next decision.", caption="Each change refers to its own matched comparison and evaluation population.")

add("Remaining decisions and future work", ["E12","E20","E25"], layout="columns",
 purpose="Final detector choice: RF-DETR retains substantially higher accuracy. MobileNet provides lower measured detector latency.",
 method="Evaluate finalists through one tracker, crop policy and corrected-label behaviour model against an explicit application requirement.",
 finding="Remaining research: missing accurate candidates, suppression/calibration, realistic obstruction transfer and robust selection under a stable runtime.",
 decision="Freeze the chosen configuration and assess reserved recordings. Repeated validation and selected examples support development decisions, not a final unseen-data claim.",
 caption="Detector AP, sparse-frame tracking and full deployed behaviour performance are separate assessments.")

# Supporting questions begin after the model progression.
add("Detector Q&A appendix", layout="divider", stage="Q&A", finding="Metrics and comparison fairness\nGeneralisation, source differences and annotation scope\nLoss supervision and native pipeline mechanics\nBudget, timing, recovery and deployment", decision="Supporting slides are grouped by question. Sources and detailed explanations are in speaker notes.")

def qa(title, answer, support, refs, table=None, note=""):
    add(title,refs,layout="wide" if table else "columns",stage="Q&A",purpose=answer,method=support,finding="",table=table,decision="",note=note)

qa("Why use AP50:95?", "It evaluates confidence-ranked detection over IoU thresholds .50 to .95, so tighter boxes matter.", "AP50 can remain high when a loose box replaces a tight one. AP75 is a useful localisation check. Recall at score .5 describes one operating point. Candidate opportunity ignores scores and answers a different question.", ["E13","E20"], note="Final primary metric is AP50:95. Earlier exploratory AP50:75 is a distinct average over .50, .55, .60, .65, .70, .75. It is neither AP50 nor AP75 nor the average of those two endpoints. AP sweeps ranked predictions above the saved low score floor. IoU is intersection area divided by union area.")

qa("Which baseline is the comparison using?", "Each question has its own reference model and evaluation population.", "Initial detector: Faster R-CNN fast subset. RF-DETR refinements: matched RF-DETR reference. MobileNet interventions: original native-loss MobileNet. Epoch-12 sampling compares original epoch 12, rather than selected epoch 20.", ["E04","E06","E18"], table=[["Comparison", "Valid interpretation"],["Pilot 54.94 vs full model 45.11", "Different validation populations"],["Pilot 44.82 vs full model 45.11", "Same 1,671-frame re-evaluation"],["V3 baseline vs crop model", "Same v3 data and protocol"],["Old ChimpACT 640 on v3", "Exposed historical reference"]])

qa("Does the gap prove overfitting?", "The observed train–validation gap establishes different performance on seen and held-out recordings.", "Recording appearance, source mix, visibility, box conventions and incomplete labels can contribute. Matching coarse geometry bins does not control all conditions. Repeated validation use makes the analysis developmental.", ["E09","E17","E20"], note="Only three independent ChimpACT validation components limit uncertainty estimates. Many adjacent frames do not substitute for independent recordings. One training seed per intervention does not measure seed variability. Avoid statements that generalisation has been fixed or that memorisation was uniquely established.")

qa("Where is the original validation-loss curve?", "Original MobileNet training saved training loss and per-epoch validation AP, but no validation-loss progression.", "Later no-update loss forwards measure fresh losses at a fixed selected checkpoint. They cannot reconstruct the loss at every historical epoch. Native training loss includes augmentation and stochastic proposal sampling.", ["E17"], note="Fixed-checkpoint no-update probes measured loss on train, validation and external samples using aligned settings. They are a new diagnostic, not recovered historical validation losses. Modified-objective total losses are not directly comparable with the original native total.")

qa("How did we guard against leakage?", "Keep known recording components intact and preserve the frozen release, original test and unresolved holdout.", "Build train-only selection descriptors and donor assets. Use validation for architecture, thresholds and checkpoint selection. Human-reviewed external boxes remained outside training. Historical split revisions require explicit exposure labels.", ["E08","E09","E17","E24"], note="Unknown related events, re-encoded duplicates and unseen biological identities are not certified by grouping. User confirmed every visible chimp in the external frames was checked, supplementing exports whose completeness flags were incomplete. Evaluation and case inspection still expose those external results for development purposes.")

qa("Why does PanAf score better than ChimpACT?", "The evidence supports several contributing differences, without identifying one unique cause.", "ChimpACT contains far more overlapping-box frames proportionally. Size, visibility, enclosure appearance, annotation conventions and independent recording support also differ. The lighting model's dim-bin gain came from PanAf; ChimpACT had no dim-bin frames.", ["E20","E24"], note="Compare sources under similar count/size/edge/overlap conditions and visually verify difficulty. Physical overlap is not equivalent to intersection of full-body bounding rectangles. A source label should not be treated as a causal variable whose effect was isolated.")

qa("Which boxes actually reach the training loss?", "RPN-filtered proposals and appended GT boxes enter native RoI assignment and stochastic foreground/background sampling.", "All sampled RoIs receive classification loss. Sampled foreground RoIs receive box regression. Unselected eligible RoIs do not contribute to that RoI loss on that pass. RPN losses are separate. Training has no final inference-style RoI NMS after classification.", ["E16","E20"], note="A proposal rejected before RoI sampling may still have an originating anchor that participates in RPN objectness or regression supervision. Ignore, background, not sampled and NMS rejected are distinct outcomes. Fresh training-mode audits restore state and RNG and verify native-loss parity. They do not recover past training batches.")

qa("What exactly did the ranking loss change?", "Native losses remain. A hinge penalty promotes the tighter foreground logit relative to a detached looser competitor.", "Score s = chimp logit − background logit. Penalty = max(0, 0.2 + stopgrad(s_loose) − s_tight). Gates require same assigned GT, best refined assignment agreement, tighter IoU ≥.75, both ≥.5, gap ≥.1 and mutual overlap above native NMS threshold.", ["E19","E20"], note="Pair geometry and quality are detached. Only sampled RPN-origin foregrounds enter ranking, not appended GT samples, background or cross-animal pairs. At most one pair per GT. Average over eligible GT per image and all images including pair-free zeros. A scheduled weight ramps the intervention. Shared-feature gradients can still affect other boxes, so promotion-only is not a no-trade-off guarantee.")

qa("Was the ranking signal too weak or absent?", "Fresh probes found active pairs and measurable gradients, but no consistent inference-ordering improvement.", "Median auxiliary/native gradient ratios on shared head parameters were about 0.106 at control and 0.131 at ranking checkpoints. Some native/auxiliary gradients conflicted. Endpoint probes do not establish historical training causality or an optimal weight.", ["E20"], table=[["Validation targets losing all tight boxes at NMS", "Lost", "Within pair geometry"],["Control / ChimpACT", "27", "17"],["Ranking / ChimpACT", "27", "15"],["Control / PanAf", "13", "6"],["Ranking / PanAf", "15", "5"]], note="In-scope geometry is hypothetical availability among inference candidates, not proof those pairs were sampled during training. Actual fresh native-sampler probes provide a separate eligibility assessment. Exclusion flags overlap and should not be summed as disjoint categories.")

qa("Did reduced training leave out videos?", "Across 25 epochs both reduced arms reached every recording and almost every frame.", "Random saw every frame. Informed saw 11,360/11,362 ChimpACT frames and all PanAf frames. Fewer repeat updates and earlier epoch-based LR changes in update units remain plausible limits. Diversity alone does not establish equal learning value.", ["E21","E22"], note="The informed sampler preserves proportional recording/condition/size/edge quotas. It does not reuse the failed equal-recording sampler. Source totals are equal, local selection RNG is separate, and groups/representatives refresh each epoch. A fixed informative core was rejected during inventory because it could reduce longer-term coverage.")

qa("Can the runs resume after an interruption?", "Recovery guarantees depend on the training engine used by that experiment.", "Older RF-DETR/pilot runs commit completed training-and-validation epochs and replay an unfinished epoch. Newer MobileNet runs retain durable optimizer boundaries and separate training-complete state from resumable validation shards. Best inference weights alone are insufficient for full training recovery.", ["E05","E09","E22","E24"], note="Resume matching configuration, data, code, optimizer/scheduler and RNG/EMA/scaler state where applicable. Augmentation defaults can replay approximately up to 25 updates plus unfinished accumulation. Keep run identities separate and avoid two kernels writing to one synced run folder. Atomic saves protect durable state, but cannot recover all work before the first successful checkpoint.")

qa("Are the augmentation cases independent evidence?", "The real-case panels are selected, visually reviewed validation diagnostics with few recording components.", "Some conditions coexist and nearby frames correlate. Assistant visual review is not independent expert adjudication. Synthetic overlap reuses eight train donors. Whole-frame AP includes every GT, while affected-target recall concerns only marked original animals.", ["E25"], note="Primary synthetic counts are 40 obstruction, 41 lighting and 39 overlap scenes. Real panels have 18/11/17 frames, 20/16/31 affected chimps and seven components each. Native GT was retained for the ambiguous S029 background form. A common exclusion was sensitivity-only, not a confirmed correction. Real overlap at IoU .75 remains 4/31 under control and overlap model.")

qa("Did ordinary scenes or precision regress?", "Broad and ordinary-case checks matter alongside intended difficult cases.", "Obstruction regressed on the full benchmark. Lighting gained on dim PanAf but lost 1.41 AP points on bright PanAf. Overlap plus appearance gained on ChimpACT overlap proxies but lost on PanAf single-chimp frames. Score changes affect fixed-threshold recall.", ["E14","E24","E25"], note="For full-validation Soft-NMS, source-mean AP50 falls 78.35 to 77.78 while AP75 improves. At the reported .9 score operating point, control and linear Soft-NMS retain the same recall/FP rate. This does not invalidate AP improvement, but it requires application-specific operating-point calibration. Confidence threshold tuning belongs on validation.")

qa("What remains before deployment?", "Detector latency and sparse-frame tracking do not establish end-to-end video behaviour performance.", "Measure decode, detector, tracker, temporal crops and behaviour inference together. Compare RF-DETR and MobileNet under an explicit quality/latency requirement. Assess the final frozen configuration on reserved recordings, including missed-animal coverage.", ["E05","E12","E25"], note="Track IDs here are temporary anonymous identities, not named-chimp recognition. Sparse ChimpACT annotations every ten frames can miss intervening identity switches. The early ground-truth crop classifier does not measure detector-generated crop performance. No independent final-test win is established by the augmentation panels.")

qa("What is the detector contribution?", "The contribution combines adaptation, experimental design, instrumentation and evidence-based decisions around established models.", "Detector/tracker comparisons, source-aware evaluation, quality/ranking supervision, sampling studies, domain augmentation and recoverable training form the technical work. Collaborators executed obstruction/lighting runs and supplied manual external annotations. The owner ran overlap and coordinated the comparison.", ["E04","E12","E20","E22","E24","E25"], note="Grounding DINO, Privi, RF-DETR, Faster R-CNN, MobileNet, Soft-NMS, ByteTrack and OC-SORT are existing methods. Claim the project-specific adaptation, tested modifications, research workflow and analysis rather than invention of those architectures. Positive, neutral and negative findings are separate contributions. Do not imply every training job was personally executed.")

qa("Why not solve training cost with freezing or cloud?", "The saved RF-DETR speed screens suggested limited benefits from some options, without establishing full-run accuracy gains.", "Local batch 4 improved short-probe throughput about 15.6%. Freezing the early prefix saved only about 2–3% per update. Cloud smoke and resume passed, but the full cloud run never started. Cloud/local projections used different data populations.", ["E10"], note="These are bounded engineering screens, not evidence of a newly trained cloud detector or a freezing-related generalisation improvement. The RF-DETR local recipe adopted physical batch 4, accumulation 4 and validation batch 8. MobileNet has separate batch/worker parity checks and does not automatically inherit RF-DETR settings.")

qa("How much statistical certainty do we have?", "The results support practical decisions for the tested runs, with limited replication.", "One seed per intervention and three ChimpACT validation components limit general claims. Many nearby frames are correlated. Use paired outcomes and recording-clustered uncertainty where available. A 0.5-point practical tolerance is not a statistical non-inferiority test.", ["E17","E20","E22","E25"], note="The initial recording-gap bootstrap was exploratory, especially for ChimpACT. Augmentation section 8 intervals concern target recall at fixed thresholds and do not give AP uncertainty or seed variability. Optional exact AP bootstrap was not required to call tiny single-seed overall changes approximately unchanged. Outcome-selected images illustrate mechanisms rather than prevalence.")

qa("How do label density and empty frames affect training?", "Explicitly unannotated footage cannot automatically supply detector background negatives.", "ChimpACT labels about every tenth source frame, while PanAf boxes are dense before training-pool thinning. Use frozen source-appropriate eligibility and timestamps. Preserve complete native scene boxes and verified empties. Missing action labels do not invalidate a detector box.", ["E08","E09","E21"], note="PanAf training frames were already thinned to a 0.4-second gap, while validation retained all eligible frames. Equal-source sampling therefore equalises source presentation probability, not independent scene diversity or source-video duration. ChimpBehave native focal labels do not establish absence of other animals. Native empty annotations still require visual interpretation if model outputs reveal plausible missed animals.")

# Navigation needs short labels, so it can remain readable at normal slide size.
slides[0]["table"]=[row[:2] for row in slides[0]["table"]]

# A frozen copy of every original embedded image is allowed: it does not redraw evidence.
for s in slides:
    if s["image"] and not Path(s["image"]).is_file():
        raise FileNotFoundError(s["image"])

# Measure table wrapping with the same typeface and approximate CSS pixel size.
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 23)
for s in slides:
    if not s.get("table"):
        continue
    w = 1160 if s["layout"] == "wide" else 670
    c = len(s["table"][0])
    widths = ([w*.61,w*.39] if c == 2 else [w*.39,w*.28,w*.33] if c == 3 else [w*.40,w*.20,w*.20,w*.20] if c == 4 else [w*.34] + [w*.66/(c-1)]*(c-1))
    heights = []
    for row in s["table"]:
        count = 1
        for value, cw in zip(row, widths):
            lines, line = 1, ""
            for word in str(value).split():
                candidate = (line + " " + word).strip()
                if font.getlength(candidate) > cw - 20 and line:
                    lines += 1
                    line = word
                else:
                    line = candidate
            count = max(count, lines)
        heights.append(count * 28 + 16)
    s["tableRowHeights"] = heights

manifest={"title":"Chimpanzee detector: progression and Q&A", "slides":slides, "cover_exists":True, "slide_count":len(slides)+1, "main_last_slide":30, "appendix_first_slide":31}
(DEST/"slide_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
index=[{"slide":i+2,"section":s["stage"],"title":s["title"]} for i,s in enumerate(slides)]
(DEST/"slide_index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"slide_count":len(slides)+1,"main":30,"appendix":len(slides)-29,"images":sum(bool(s["image"]) for s in slides)},ensure_ascii=False))
