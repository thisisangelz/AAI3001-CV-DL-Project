"""Revise the detector deck from cached results. No inference or training."""
import csv
import json
import re
import runpy
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/detector_presentation"
runpy.run_path(str(ROOT / "tools/prepare_detector_slides.py"))
base = json.loads((DEST / "slide_manifest.json").read_text(encoding="utf-8"))
old = {s["title"]: s for s in base["slides"]}
slides = []
inventory = json.loads((DEST / "evidence_inventory.json").read_text(encoding="utf-8"))
W = "notebooks/work/"
RF = W + "chimp_rfdetr_tuning_artifacts/"
MERGE = W + "chimp_rfdetr_merged_training_artifacts/"
COMPARE = W + "detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/"
RANK = W + "mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/"
SAMPLE = W + "mobilenet_experiment_sampling_artifacts/recording_balance_seed42_v1/pilot/runs/9aff61c73fec5e73/"
BUDGET = W + "mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/"

def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def pct(value, scale=1):
    return f"{float(value)*scale:.2f}%"

def source_note(paths):
    return "\n\nADDITIONAL EVIDENCE\n" + "\n".join((ROOT / p).as_posix() for p in paths)

def use(title, **changes):
    s = deepcopy(old[title]); s.update(changes); slides.append(s); return s

def add(title, refs=(), **kwargs):
    notes = "\n\n".join(old[r]["notes"] for r in refs if r in old)
    s = dict(title=title, stage="Progression", layout="study", purpose="", method="", finding="", decision="", table=None, image=None, caption="", notes=notes)
    s.update(kwargs)
    s["notes"] = notes + "\n\n" + kwargs.get("notes", "")
    if s.get("image"):
        s["image"] = str(ROOT / s["image"])
        if not Path(s["image"]).is_file(): raise FileNotFoundError(s["image"])
    slides.append(s); return s

use("Detector section: slide guide")
add("Detector metrics and priorities", ["Why use AP50:95?"], layout="wide", stage="Metrics",
    purpose="The detector must find each visible chimp and provide boxes suitable for individual-animal crops.",
    table=[["Metric", "Purpose"],
           ["AP50:95 (primary)", "Balances false detections, misses and box quality across IoU .50–.95"],
           ["Recall (coverage)", "Shows how many annotated chimps the detector finds"],
           ["AP75 / IoU .75 recall", "Checks tighter localisation when loose boxes remain a problem"],
           ["False positives and latency", "Guard against unusable detections and excessive execution cost"]],
    finding="A gain in loose-box recall can coexist with poor localisation. Report accuracy and coverage together.",
    decision="Keep AP50:95 as the main measure. Add the recall definition and experiment-specific diagnostics beside each result.",
    caption="AP50:75 was exploratory in some notebooks. It differs from AP50:95 and from AP75.")
add("Recall definitions and fair comparisons", ["Why use AP50:95?", "Which baseline is the comparison using?"], layout="wide", stage="Metrics",
    table=[["Label in this deck", "Meaning"],
           ["Recall50 @ score .5", "One-to-one matched GT at IoU ≥ .50 and confidence ≥ .50"],
           ["AR100", "COCO average recall over IoU .50–.95, up to 100 detections per image"],
           ["Affected-target hits", "Correctly detected marked chimps / reviewed targets, with stated cutoffs"],
           ["Equal-source mean", "Arithmetic mean of separate ChimpACT and PanAf scores"]],
    finding="Later MobileNet reports consistently saved AP50:95 and AR100. Fixed-score recall is available for selected full evaluations and target audits.",
    decision="Compare within the same frames and scoring protocol. Different splits and recall definitions cannot form one continuous improvement curve.",
    caption="Early E04 used score .85 and saved fixed-threshold metrics, without a COCO AP result.",
    notes="AR100 remains subject to the prediction score floor and output cap used by the saved evaluation. It is not fixed-score recall. AP50:95 averages ten IoU thresholds .50, .55, …, .95. AP50:75 averages six thresholds .50 through .75. Neither equals AP75. The presentation preserves the actual historical AP50:95 checkpoint policy rather than retroactively choosing a different metric.")

baseline = rows(W + "chimp_detector_tracker_baseline_artifacts/detector_metrics.csv")[0]
s = use("Initial detector baseline")
s['purpose']='Problem: detection errors could damage per-chimp tracks.'
s['purposeLabel']='Purpose'
s['notes']=re.sub(r'HYPOTHESIS:.*?\nEXPERIMENT:', 'EXPLORATORY AIM: Establish a starting point and inspect detector/tracker limitations.\nEXPERIMENT:',s['notes'],flags=re.S)
s["table"] = [["Validation statistic", "Result"], ["Recall50 @ score .85", pct(baseline["recall_iou_0.5"],100)], ["Precision50 @ score .85", pct(baseline["precision_iou_0.5"],100)], ["Never-matched tracks", "51 / 100% GT coverage"], ["Custom ID switches", "7 GT / 24 detector"]]
s["table"][3] = ["Track coverage", "100% GT / 56.10% detector"]
s["table"].append(["Never-matched tracks", "51 with detector boxes"])
s["finding"] = "The initial detector misses many animals and produces false boxes. Perfect-box tracking exposes a substantial detector bottleneck."
s["notes"] += source_note([W+"chimp_detector_tracker_baseline_artifacts/detector_metrics.csv"])
add("Baseline errors in a real validation frame", ["Initial detector baseline"], layout="evidence",
    image=W+"chimp_detector_tracker_baseline_artifacts/detector_error_gallery.png",
    crop={"left":.66,"right":0,"top":.065,"bottom":.525},
    finding="Three annotated chimps. The baseline has 1 true positive, 3 false positives and 2 missed targets at score .85.",
    decision="Improve detection before relying on detector-generated crop tracks.",
    caption="Red dashed: missed GT. Green: matched GT. Cyan: matched prediction. Magenta: unmatched prediction.",
    notes="Outcome-selected baseline validation example: Natascha 2018-06-29, clip 17000–17712, frame 600. The native gallery reports TP=1, FP=3, FN=2 and matched IoU .69. Cropping isolates the top-right panel without changing pixels or box coordinates. This establishes an example, not prevalence or a single cause.")

pilot = rows(W+"chimp_detector_tracker_comparison_artifacts/pilot_10ep/metrics/validation_detectors.csv")
s=use("Initial model and tracker selection")
s["table"]=[["Pilot detector", "AP50:95", "Recall50*"], *[[name,pct(r["AP50_95"],100),pct(r["recall50"],100)] for name,r in zip(["Faster R-CNN ResNet","YOLO26m","RF-DETR Small"],pilot)]]
s["finding"]="ResNet precision is 38.56% versus RF-DETR's 87.09%, despite higher recall. RF-DETR + ByteTrack reaches HOTA 52.49%."
s["caption"]="579 pilot validation frames. *Confidence .5 and IoU .5. Ten epochs per recipe."
s["notes"]+=source_note([W+"chimp_detector_tracker_comparison_artifacts/pilot_10ep/metrics/validation_detectors.csv"])

full=rows(RF+"full_baseline_v1/metrics/full_validation_detector_comparison.csv")
by={r["model"]:r for r in full}
add("RF-DETR with the full training pool", ["RF-DETR refinement"],
    purpose="Problem: the ten-epoch pilot used a small subset. Hypothesis: broader exposure could improve animal coverage.",
    method="Train RF-DETR Small at 512 on the full eligible ChimpACT pool. Re-evaluate the pilot and selected full model on the same 1,671 validation frames.",
    table=[["Matched validation", "Pilot", "Full pool"], *[[label,pct(by['pilot'][key],100),pct(by['full_baseline'][key],100)] for label,key in [("AP50:95","AP50_95"),("Recall50 @ .5","recall50"),("AR100","AR100"),("AP75","AP75")]]],
    finding="AP rises only 0.29 points, while fixed-score recall rises 5.66 points. Extra exposure improves coverage more than tight-box AP.",
    decision="Investigate localisation and difficult scenes before committing to more training.",
    caption="Selected full model: epoch 5 of 20 completed. Data amount and training schedule both changed.",
    notes=source_note([RF+"full_baseline_v1/metrics/full_validation_detector_comparison.csv"])+"\nThe pilot score 54.94% uses only 579 frames and cannot be compared directly with 45.11%. Matched pilot AP is 44.82%.")
add("RF-DETR errors after broader training", ["RF-DETR refinement"], layout="evidence",
    image=RF+"full_baseline_v1/figures/failure_gallery.png",
    crop={"left":.325,"right":.325,"top":0,"bottom":0},
    finding="In this overlapping group, the full model still misses 3 GT boxes and produces 1 unmatched box at score .5.",
    decision="Test more image detail. More training frames alone did not remove the localisation and separation problem.",
    caption="Red: missed GT. Magenta: unmatched prediction. Grey: all native GT. Validation illustration, not a controlled occlusion label.",
    notes="Selected native failure gallery, Natascha clip 16000–17000 frame170. The central panel includes physical overlap, pose and enclosure structures. The image does not isolate which factor caused the error. The gallery uses the full-baseline native fixed confidence .5 evaluation.")

res=rows(RF+"resolution640_v1/metrics/resolution_comparison.csv")
add("RF-DETR input resolution: 512 and 640", ["RF-DETR refinement"],
    purpose="Hypothesis: more retained detail will improve localisation and separation of nearby animals.",
    method="Start from the same generic initialization. Change resolution to 640 and retain the data, seed, effective batch, optimizer, augmentation and selection policy.",
    table=[["Same 1,671 validation frames", "512", "640"], *[[label,pct(res[0][key],100),pct(res[1][key],100)] for label,key in [("AP50:95","AP50_95"),("Recall50 @ .5","recall50"),("AP75","AP75")]], ["False positives @ .5",res[0]["FP"],res[1]["FP"]],["Mean call time", "28.98 ms", "34.20 ms"]],
    finding="AP gains 1.97 points and recall gains 7.26 points. False positives increase and detector calls take about 18% longer.",
    decision="Retain 640 as an accuracy-oriented reference with a measured cost and false-positive trade-off.",
    caption="AR100 is essentially unchanged: 71.78% vs 71.38%. Fixed-score recall and AR100 can move differently.",
    notes=source_note([RF+"resolution640_v1/metrics/resolution_comparison.csv"])+"\nAP delta uses unrounded values. Selected 640 checkpoint epoch11, 20 completed. Timing is detector-call mean, not full video latency.")
s=add("Resolution changes separation in the same frame", ["RF-DETR refinement"], layout="paired_evidence",
    image=RF+"resolution640_v1/figures/same_frame_512_vs_640.png",
    crop={"left":0,"right":.666,"top":0,"bottom":.08},
    finding="512 retains one box here. The 640 model retains more boxes, with different localisation.",
    decision="Use the full-validation AP and recall results to establish benefit. Additional boxes alone do not prove correct separation.",
    caption="Same frame f000000. Green dashed: GT. Cyan: prediction, score ≥ .5. Native annotations and image proportions are preserved.",
    notes="Native three-frame comparison, cropped to the first column. This image illustrates a change in behaviour, not a manually adjudicated count of unique correctly detected animals. Nearby GT can overlap or be nested. One-to-one aggregate matching supports the statistical conclusion.")
s['imagePanels']=[
    dict(label='512 input',crop=dict(left=14/2086,right=(2086-686)/2086,top=58/968,bottom=(968-437)/968),position=dict(left=60,top=190,width=560,height=560*379/672)),
    dict(label='640 input',crop=dict(left=14/2086,right=(2086-686)/2086,top=518/968,bottom=(968-897)/968),position=dict(left=660,top=190,width=560,height=560*379/672))]

use("Detector consequences of the merged dataset")
merged=rows(MERGE+"merged512_v3_draw75_v1/metrics/validation_detectors.csv")
src={r['scope']:r for r in merged}
add("RF-DETR on the frozen merged dataset", ["Detector consequences of the merged dataset", "Does the gap prove overfitting?"],
    purpose="Hypothesis: source-balanced training can support zoo-like ChimpACT and wild PanAf under a revised recording split.",
    method="Train fresh RF-DETR Small at 512. Equal expected source exposure, 15,264 presentations per epoch and full validation. Select epoch 12 of 17 completed.",
    table=[["V3 validation", "AP50:95", "Recall50*"], *[[label,pct(src[k]['AP50_95'],100),pct(src[k]['recall50'],100)] for label,k in [("ChimpACT","chimpact"),("PanAf","panaf500_chimp")]], ["Equal-source mean",pct(src['source_macro']['AP50_95'],100),pct(sum(float(src[k]['recall50']) for k in ['chimpact','panaf500_chimp'])/2,100)]],
    finding="Matched-condition train-minus-validation AP gaps persist: 21.17 points on ChimpACT and 6.54 on PanAf.",
    decision="Use this fresh v3 baseline for the next comparison. Investigate recording transfer rather than crediting cross-split score changes to merging alone.",
    caption="*IoU .5, confidence .5. Source mean recall is calculated from the two saved source recalls.",
    notes=source_note([MERGE+"merged512_v3_draw75_v1/metrics/validation_detectors.csv",MERGE+"merged512_v3_draw75_v1/diagnostics/fit_gap/0bc45b1a73015ece/gaps.csv"])+"\nDo not compare the historical 640 AP directly with this run. The old model saw 900 frames now assigned to v3 validation.")

crop_rows=rows(MERGE+"merged512_v3_contextcrop20_v1/metrics/validation_detectors.csv")
crop_lookup={(r['model'],r['scope']):r for r in crop_rows}
add("RF-DETR targeted context crops", ["RF-DETR refinement"],
    purpose="Hypothesis: closer views of small animals or whole overlap groups will improve detail and reduce reliance on familiar background.",
    method="Retain the v3 512 recipe. Attempt a safe targeted crop on 20% of training draws, then resize. Reject crops that newly truncate an animal.",
    table=[["V3 AP50:95", "Baseline", "Context crop"], *[[label,pct(crop_lookup[('baseline_512',k)]['AP50_95'],100),pct(crop_lookup[('contextcrop_512',k)]['AP50_95'],100)] for label,k in [("ChimpACT","chimpact"),("PanAf","panaf500_chimp"),("Source mean","source_macro")]]],
    finding="Source-mean AP gains 0.28 points. PanAf gains 1.05 points, while ChimpACT loses 0.50. This is a source-dependent trade-off.",
    decision="Retain the checkpoint as a reference. Do not claim that context crops fixed generalisation.",
    caption="Selected crop model: epoch 13 of 18 completed. Twenty percent attempted differs from actual application.",
    notes=source_note([MERGE+"merged512_v3_contextcrop20_v1/metrics/validation_detectors.csv",MERGE+"merged512_v3_contextcrop20_v1/metrics/baseline_delta_percentage_points.csv"]))
add("Context crops: coverage and tighter boxes", ["RF-DETR refinement"], layout="wide",
    table=[["Equal-source validation", "Baseline", "Context crop"],
           ["Recall50 @ score .5", *[pct(sum(float(crop_lookup[(m,k)]['recall50']) for k in ['chimpact','panaf500_chimp'])/2,100) for m in ['baseline_512','contextcrop_512']]],
           ["AR100", *[pct(sum(float(crop_lookup[(m,k)]['AR100']) for k in ['chimpact','panaf500_chimp'])/2,100) for m in ['baseline_512','contextcrop_512']]],
           ["AP75", *[pct(crop_lookup[(m,'source_macro')]['AP75'],100) for m in ['baseline_512','contextcrop_512']]]],
    finding="Coverage gains are small: +0.38 fixed-score recall points and +0.14 AR100 points. The mean still hides ChimpACT's AP loss.",
    decision="Choose later interventions from measured failure mechanisms and deployment conditions, rather than adding augmentation indiscriminately.",
    caption="Source means for recall50 and AR100 are calculated from the saved source rows.",
    notes=source_note([MERGE+"merged512_v3_contextcrop20_v1/metrics/validation_detectors.csv"]))
add("Safe context crops preserve complete animals", ["RF-DETR refinement"], layout="evidence",
    image=MERGE+"merged512_v3_contextcrop20_v1/figures/preflight/context_crop_preflight.png",
    crop={"left":0,"right":0,"top":0,"bottom":.66},
    finding="The examples retain 2/2 and 8/8 complete native boxes. The overlap group remains together in the closer view.",
    decision="Preserve annotation validity while changing context. These previews explain the method, not validation performance.",
    caption="Training geometry preview. Orange: crop region. Green: native GT. Left: original. Right: crop resized to 512.",
    notes="Forced safe-crop geometry previews before native flip/normalization. Actual training attempts are probabilistic. First two rows of the source figure are shown. This is code-produced training evidence, not an AI illustration or an inference result.")
add("RF-DETR training-efficiency screens", ["Why not solve training cost with freezing or cloud?"],
    purpose="Problem: long runs limited iteration. Hypothesis: batching or partial freezing could shorten training without another large data collection effort.",
    method="Run bounded native timing probes, verify cloud smoke/resume, and compare repeated unfrozen/frozen disposable copies with matching draws.",
    table=[["Screen", "Observed result"],["Physical batch 4 vs 2", "About 15.6% better throughput"],["Validation batch 8", "36.62 images/s"],["Freeze early encoder prefix", "About 2–3% saving per update"],["Cloud smoke / resume", "Passed, no full accuracy run"]],
    finding="Batch settings offered a useful execution improvement. Freezing saved little, and cloud checks did not establish a completed faster training run.",
    decision="Use measured batch settings. Keep training-cost evidence separate from claims about detector accuracy.",
    caption="Short probes do not establish full-run thermal behaviour or final accuracy. Cloud/local projections used different data populations.")

s=use("Seven-detector reassessment")
s['finding']="MobileNet is the fastest measured path, while RF-DETR remains substantially more accurate. This motivates an efficiency-focused MobileNet branch."
s['table'][3][3]="38.53"  # common-evaluation re-score, rather than the stale stored 38.53/38.53 history
comparison=rows(COMPARE+"comparison.csv")
recall_table=[["Detector recipe", "AP50:95", "AR100", "Recall50*", "Median ms"]]
for c in comparison:
    model=c['model']; val=rows(COMPARE+f"models/{model}/validation_metrics.csv")
    source_rows=[r for r in val if r.get('source') in ['chimpact','panaf500_chimp']]
    name={'fasterrcnn_mobile':'MobileNet','fasterrcnn_resnet':'ResNet','rfdetr_small':'RF-DETR Small*','rfdetr_nano':'RF-DETR Nano'}.get(model,model.upper())
    recall_table.append([name,f"{float(c['source_macro_mAP']):.2f}%",pct(sum(float(r['AR100']) for r in source_rows)/2,100),pct(sum(float(r['recall50']) for r in source_rows)/2,100),f"{float(c['p50_ms']):.2f}"])
add("Detector selection: recall and execution cost", ["Seven-detector reassessment"], layout="wide", table=recall_table,
    finding="The MobileNet branch trades substantial accuracy and coverage for lower measured latency. RF-DETR stays a strong deployment candidate.",
    decision="Make the final choice against an explicit end-to-end quality and latency requirement.",
    caption="Equal-source means. *Recall50 uses score .5. Small uses a distinct native/EMA/context-crop recipe.",
    notes=source_note([COMPARE+'comparison.csv']+[COMPARE+f"models/{c['model']}/validation_metrics.csv" for c in comparison]))

use("MobileNet control and comparison protocol")
s=use("External evaluation and the generalisation gap")
external=rows(W+"mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1/reports/comparison.csv")
ers=[external[0],external[1],next(r for r in external if r['group']=='all_reviewed_frames')]
s['table']=[["Frozen model assessment", "AP50:95", "Recall50*"], *[[label,pct(r['AP50_95']),pct(r['recall50'])] for label,r in zip(['ChimpACT validation','PanAf validation','External pooled'],ers)]]
s['finding']="Recording-mean train–validation AP gaps are 40.57 points for ChimpACT and 19.45 for PanAf. External transfer is also weaker."
s['caption']="*Score .5, IoU .5. External pooled and separate-source validation scores describe different populations."
s['notes']+=source_note([W+"mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1/reports/comparison.csv"])
use("Where do accurate candidates disappear?")
use("Soft-NMS: a change without retraining")

s=use("Frozen box-quality head")
head_rows=rows(W+"detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/evaluation/full_validation_e116f4838cc9/comparison.csv")
mac=[r for r in head_rows if r['scope']=='source_macro']
head_names={'native_hard_nms':'Native detector','quality_keep_score':'Replace scores','quality_cluster_score':'Cluster scoring','soft_linear':'Linear Soft-NMS'}
s['table']=[["Frozen model method","AP50:95","AR100"], *[[head_names[r['method']],pct(r['AP50_95']),pct(r['AR100'])] for r in mac]]
s['notes']+=source_note([W+"detector_box_quality_head_artifacts/frozen_mobile_quality_v1/runs/873efbdbe52c5688/evaluation/full_validation_e116f4838cc9/comparison.csv"])
s=use("Quality-aware classification targets")
qrows=rows(W+"mobilenet_boxquality_artifacts/quality_loss_epoch0_seed42_v1/runs/850a0270ef9e423c/reports/full_validation/epoch_0020/comparison.csv")
s['table']=[["Selected model","AP50:95","AR100"], *[[{'reference':'Native control','quality_ce':'Quality-aware CE'}[r['method']],pct(r['AP50_95']),pct(r['AR100'])] for r in qrows if r['source']=='source_macro']]
s['notes']+=source_note([W+"mobilenet_boxquality_artifacts/quality_loss_epoch0_seed42_v1/runs/850a0270ef9e423c/reports/full_validation/epoch_0020/comparison.csv"])
s=use("Recording-balanced exposure")
original=rows(SAMPLE+"original_epoch12_reference/780ec856694e0431/predictions/original_source_frame/epoch_0012/val/metrics.csv")[-1]
balanced=rows(SAMPLE+"predictions/source_component/epoch_0012/val/metrics.csv")[-1]
s['table'].append(["Source-mean AR100",pct(original['AR100']),pct(balanced['AR100'])])
s=use("Sampling postmortem: a tighter box loses",layout="evidence",finding="Original retains a tight IoU .892 box. Balanced retains a looser .556 box. Its .880 candidate scores only .199 and loses selection.")
s['crop']={"left":0,"right":0,"top":.14,"bottom":.10}
s['caption']="Gold dashed: focus GT. Original and balanced epoch-12 checkpoints, same ChimpACT frame."
s=use("Promotion-only ranking supervision")
s['finding']="AR100 gains 0.56 points, but AP gains only 0.06 and recording fit gaps persist."
rrows=rows(RANK+"reports/full_validation/comparison.csv")
s['table'].append(["Source-mean AR100",* [pct(next(r for r in rrows if r['source']=='source_macro' and r['method']==m)['AR100']) for m in ['historical_control','ranking']]])
use("Ranking postmortem: did ordering improve?")
add("Ranking still leaves accurate boxes below competitors", ["Ranking postmortem: did ordering improve?"], layout="evidence",
    image=RANK+"reports/ranking_pipeline_audit/3cd4f3993d6172ea/visuals/AUTO_NMS_scope.png",
    crop={"left":.333,"right":0,"top":.07,"bottom":0},
    finding="Before selection: control IoU .948, score .011. Ranking IoU .911, score .014. Accurate candidates still score poorly and final focus boxes are looser.",
    decision="Do not infer that an active loss solved inference ordering. Check geometry, scores and competitor eligibility separately.",
    caption="Top: control. Bottom: ranking. Left: refined candidates. Right: final output at score .5. Yellow: focus GT.",
    notes="Outcome-selected AUTO_NMS_scope, ChimpACT Natascha2018-07-16clip1000–2000 frame510, targetG6. Control best .948 IoU / score .010821; ranking best .911 / .014231. Control final best .685, ranking .657, according to the saved trace. The ranking suppressor's original proposal is background-assigned, excluding that pair from the ranking gates. This is a fresh inference trace, not proof of its sampling history. Native source figure supplies IDs and candidate labels. Cyan other GT, lime accurate candidate, red competitor, magenta final predictions.")
use("ChimpACT and PanAf under comparable conditions")
use("Is enough training-frame redundancy present?")
use("Reduced-budget selection design")
s=use("Informed selection recovers part of the loss")
brows=rows(BUDGET+"reports/completed_budget_analysis/3cbde4459ef7a6fb/selected_checkpoint_metrics.csv")
s['table']=[["Selected model","AP50:95","AR100","ChimpACT AP","Updates"], *[[name,pct(r['AP50_95']),pct(r['AR100']),pct(next(x for x in brows if x['arm']==r['arm'] and x['source']=='chimpact')['AP50_95']),updates] for name,r,updates in zip(['Historical full','Reduced random','Reduced informed'],[r for r in brows if r['source']=='source_macro'],['23,850','17,875','17,875'])]]
s['notes']+=source_note([BUDGET+"reports/completed_budget_analysis/3cbde4459ef7a6fb/selected_checkpoint_metrics.csv"])
use("Why did informed training take so long?")
use("Domain-specific augmentation study", purpose="Hypothesis: training with zoo-relevant visual difficulties can improve robustness without increasing updates.")
use("Augmentation exposure and safety")
add("Overlap augmentation in the actual training preview", ["Domain-specific augmentation study","Augmentation exposure and safety"], layout="evidence",
    image=W+"mobilenet_augmentation_artifacts/overlap_appearance_seed42_v2/chimp_overlap/runs/879ac472a88ceee9/augmentation_preview.png",
    crop={"left":0,"right":0,"top":0,"bottom":.875},
    finding="This preview pastes a small foreground chimp with 4% target-box coverage. Safety rules limit coverage and preserve original boxes.",
    decision="Treat paste strength and realism as limits on transfer. The full experiment tests overlap plus appearance together.",
    caption="Actual code preview. Left: shared flip. Right: paste plus photometric change. Cyan: original GT. Yellow: donor GT.",
    notes="First row of the completed owner's run augmentation_preview.png. The source labels box coverage 4%, donor cutout_046_refined_1.png, flip true, scale .52. This is a preview draw, not an estimate of the whole training distribution. No generated illustration is used as experiment evidence.")

# Derive common-matcher recall directly from cached frame counts, without inference.
counts=defaultdict(lambda:[0,0])
for r in rows("notebooks/work2/aug_compare/9bb01cde4d41/frame_detection_counts.csv"):
    if r['target']=='all':
        counts[(r['method'],r['source'])][0]+=int(r['GT']);counts[(r['method'],r['source'])][1]+=int(r['hit50'])
recalls={m:sum(100*counts[(m,k)][1]/counts[(m,k)][0] for k in ['chimpact','panaf500_chimp'])/2 for m,k in counts}
aug=rows("notebooks/work2/chimp_aug_analysis/received_audit_v1/full_metrics.csv")
s=use("Overall augmentation performance")
s['table']=[["Selected model","AP50:95","Recall50*","AR100"], *[[{'original_control':'Control','obstruction':'Obstruction','lighting':'Lighting','chimp_overlap':'Overlap + appearance'}[r['method']],pct(r['AP50_95']),pct(recalls[r['method']]),pct(r['AR100'])] for r in aug if r['source']=='source_macro']]
s['finding']="Overall AP changes are −0.49 obstruction, +0.03 lighting and +0.07 overlap. Fixed-score coverage improves only for lighting."
s['caption']="Equal-source means. *Common one-to-one matcher at confidence .5 and IoU .5, calculated from saved counts."
s['notes']+=source_note(["notebooks/work2/chimp_aug_analysis/received_audit_v1/full_metrics.csv","notebooks/work2/aug_compare/9bb01cde4d41/frame_detection_counts.csv"])+"\nThe common matcher gives control PanAf TP17652, whereas an older native summary reports17653. This tiny matcher difference is preserved rather than silently mixing protocols. All four fixed-recall values on this slide use the same cached common matcher."
use("Real difficult cases: modest targeted gains")
use("Synthetic cases: learning does not guarantee transfer")
s=use("Real examples: gains and a regression",layout="evidence")
s['finding']="Obstruction and lighting recover two previously sub-threshold boxes. The overlap model loses a previously qualifying detection in the third case."
add("A regression on a relatively ordinary scene", ["Real examples: gains and a regression","Did ordinary scenes or precision regress?"],layout="evidence",
    image="notebooks/work2/aug_compare/9bb01cde4d41/visuals/CHANGE_obstruction_chimpact_regression_477ab4a4.png",
    crop={"left":.335,"right":0,"top":.022,"bottom":.49},
    finding="Control finds 4/4 chimps at IoU .5. Obstruction finds 3/4. Tight IoU .75 hits fall from 2/4 to 1/4.",
    decision="Keep ordinary scenes and tighter localisation as safeguards. Targeted augmentation can trade off performance elsewhere.",
    caption="Selected validation regression. Left: control epoch20. Right: obstruction epoch17. Same score cutoff .5.",
    notes="Source ChimpACT Azibo_ObsChimp_2017_05_27_b_clip0–1000 frame130. Upper middle/right source panels only. Scene has four fairly separated animals, with ropes, mesh and partial structures. This is not a clean difficulty-free control or frequency estimate. Cyan native GT, lime assigned predictions. Selected from changed per-frame recall after inference.")
use("What the detector experiments established")
use("Remaining decisions and future work")
main_last=len(slides)+1

# Preserve the Q&A appendix and add a direct answer about the available evidence.
appendix=False
for original in base['slides']:
    if original['title']=='Detector Q&A appendix': appendix=True
    if appendix:
        s=deepcopy(original)
        if s['title']=='Why use AP50:95?':
            s['method']="AP75 checks tighter boxes. Recall50 at score .5 measures coverage at one operating point. AR100 averages recall across IoU thresholds. AP50:75 is a separate exploratory average used in some earlier analyses."
        if s['title']=='Was the ranking signal too weak or absent?':
            s['purpose']="Fresh probes found active pairs and gradients, but no consistent improvement in inference ordering."
        slides.append(s)
add("Which statistics are still missing?", ["Where is the original validation-loss curve?"], layout="wide",stage="Q&A",
    table=[["Evidence gap", "Effect on the presentation"],["No consistent AP50:75 series", "Use the actual AP50:95 checkpoint and evaluation policy"],["E04 has no saved COCO AP", "Use its fixed-score recall and tracking diagnostic"],["Some later reports save recall as AR100", "Label AR100 rather than inventing fixed-score recall"],["One training seed per arm", "Tiny differences do not establish reliable broad gains"]],
    finding="Saved evidence is sufficient for the experiment conclusions. A uniform fixed-confidence recall audit would improve a final deployment comparison.",
    decision="Calibrate a shared false-positive budget on validation, freeze the thresholds, then assess finalists on reserved recordings. No retraining is required.",
    caption="Original per-epoch validation loss also remains unavailable. Later fixed-checkpoint probes cannot reconstruct it.",
    notes="Do not run a new historical reevaluation merely to fill every table. E04 saved detector_metrics.csv has precision, recall and custom tracking metrics at validation-selected score .85, not COCO AP. For the full augmentation comparison, fixed recall was calculated from existing common-matcher counts, not new model inference. To choose a deployment model, per-source recall at a matched false-positive budget and full-pipeline latency are more useful than manufacturing a retrospective universal metric curve.")

# Requested side-by-side GT/prediction views, built only from saved results.
pair_path=DEST/'gt_prediction_pairs/evidence.json'
if pair_path.exists():
    import re
    for case in json.loads(pair_path.read_text(encoding='utf-8')):
        # Keep the detailed baseline on slide 5. Its visual comparison belongs on slide 6.
        s=slides[(6 if case['slide']==5 else case['slide'])-2]
        s['notes']+='\n\nFULL VALIDATION TABLE\n'+json.dumps(s.get('table'),ensure_ascii=False)+'\n\nPAIR PROVENANCE\n'+json.dumps(case,ensure_ascii=False)
        s.update(layout='gt_prediction_pair',table=None,image=None,panelAssets=case['panels'])
        if case['slide']==5:
            s['purpose']='Exploration: establish initial detector performance and inspect its impact on individual-animal tracking.'
            s['method']='Faster R-CNN ResNet-50/FPN: 2,000 training frames and 372 validation frames. Example cutoff: 0.85.'
            s['finding']='Validation: recall 56.10%, precision 48.81%. Example: 1 correct box, 3 false boxes and 2 misses.'
            s['decision']='Compare stronger detectors and association methods. The baseline establishes the starting point for that investigation.'
            s['notes']=re.sub(r'HYPOTHESIS:.*?\nEXPERIMENT:', 'EXPLORATORY AIM: Establish a starting point and inspect detector/tracker limitations.\nEXPERIMENT:',s['notes'],flags=re.S)
            s['notes']='This was exploratory baseline work, not a predeclared hypothesis test.\n\n'+s['notes']
        else:
            s['purpose']='Purpose: test whether broader RF-DETR training improves animal coverage beyond the pilot.'
            s['method']='Full-pool RF-DETR at 512. Matched evaluation on 1,671 validation frames. Example cutoff: 0.50.'
            s['finding']='Matched AP50:95: 44.82% to 45.11%. Recall50: 63.29% to 68.95%. Example: 3 misses.'
        n=case['counts']
        s['caption']=f"Selected validation example, frame {case['frame']}: {n['GT']} GT, {n['TP']} TP, {n['FP']} FP, {n['FN']} FN. Green: GT. Cyan: matched prediction. Magenta: unmatched prediction."
    slides[4]['notes']=re.sub(r'HYPOTHESIS:.*?\nEXPERIMENT:', 'EXPLORATORY AIM: Establish a starting point and inspect detector/tracker limitations.\nEXPERIMENT:',slides[4]['notes'],flags=re.S)

# Navigation reflects the final locations.
def number(title): return next(i+2 for i,s in enumerate(slides) if s['title']==title)
nav=slides[0]
nav['table']=[["Stage","Slides"],
 ["Metrics and interpretation",f"3–{number('Recall definitions and fair comparisons')}"],
 ["Baseline and initial selection",f"{number('Initial detector baseline')}–{number('Initial model and tracker selection')}"],
 ["RF-DETR development and reselection",f"{number('RF-DETR with the full training pool')}–{number('Detector selection: recall and execution cost')}"],
 ["MobileNet diagnosis and interventions",f"{number('MobileNet control and comparison protocol')}–{number('ChimpACT and PanAf under comparable conditions')}"],
 ["Training budget and augmentation",f"{number('Is enough training-frame redundancy present?')}–{number('A regression on a relatively ordinary scene')}"],
 ["Findings and future work",f"{number('What the detector experiments established')}–{main_last}"],
 ["Q&A appendix",f"{main_last+1} onward"]]
nav['finding']="The progression starts at E04 after the metrics. Each experiment has a purpose, method, Findings and Decision."
nav['decision']="Select the experiments needed for the presentation. Evidence and fuller explanations remain available in the supporting slides and speaker notes."

# Recalculate table row heights using native Arial text measurement.
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22.7)
for s in slides:
    if s.get('image'):
        with Image.open(s['image']) as im: iw,ih=im.size
        crop=s.get('crop',{})
        iw*=1-crop.get('left',0)-crop.get('right',0)
        ih*=1-crop.get('top',0)-crop.get('bottom',0)
        ratio=iw/ih
        width=min(790,425*ratio);height=width/ratio
        s['imageFrame']={"left":55+(790-width)/2,"top":148+(425-height)/2,"width":width,"height":height}
    if not s.get('table'):continue
    width=1160 if s['layout']=='wide' else 670
    n=len(s['table'][0])
    ratios=([.60,.40] if n==2 else [.46,.27,.27] if n==3 else [.40,.20,.20,.20] if n==4 else [.36]+[.64/(n-1)]*(n-1))
    s['tableWidths']=[width*r for r in ratios]
    heights=[]
    for row in s['table']:
        maxlines=1
        for cell,cw in zip(row,s['tableWidths']):
            lines=1;line=''
            for word in str(cell).split():
                trial=(line+' '+word).strip()
                if line and font.getlength(trial)>cw-20:lines+=1;line=word
                else:line=trial
            maxlines=max(maxlines,lines)
        heights.append(27*maxlines+14)
    s['tableRowHeights']=heights
    if s['layout']=='wide' and sum(heights)>370:
        s['tableFontSize']=16.5
        s['tableRowHeights']=[h-2 for h in heights]

manifest=dict(title=base['title'],slides=slides,cover_exists=True,slide_count=len(slides)+1,main_last_slide=main_last,appendix_first_slide=main_last+1)
(DEST/'slide_manifest_v2.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(DEST/'slide_index_v2.json').write_text(json.dumps([dict(slide=i+2,title=s['title'],section=s['stage']) for i,s in enumerate(slides)],ensure_ascii=False,indent=2),encoding='utf-8')
(DEST/'revision_metrics.json').write_text(json.dumps(dict(augmentation_common_recall50=recalls,source_counts={f'{m}/{k}':v for (m,k),v in counts.items()},no_training_or_inference=True),indent=2),encoding='utf-8')
print(json.dumps(dict(slides=len(slides)+1,main=main_last,appendix_first=main_last+1,images=sum(bool(s.get('image')) for s in slides))))
