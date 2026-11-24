"""Render completed cached traces and derive documentation/presentation facts."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"notebooks"))
from video_pipeline import mobilenet_ranking_pipeline_audit as audit
from video_pipeline import mobilenet_ranking_pipeline_visuals as visuals
from video_pipeline import mobilenet_ranking_gradient_probe as gradient


def main():
    report = audit.open_report(ROOT)
    print("Rendering saved paired traces", flush=True)
    visuals.build_visuals(report)
    sensitivity = visuals.iou_sensitivity(report)
    probe = gradient.load(report)
    stages = report["stage_summary"].query("split == 'val' and cohort == 'all'")
    stage_table = stages.pivot(index=["source", "method"], columns="stage", values="potential_recall75")
    failures = report["failure_breakdown"].query("split == 'val'").groupby(["source_id", "method", "failure"])["size"].sum()
    replay = report["postprocessing_replay"].query("split == 'val' and cohort == 'all'")
    macros = replay.groupby(["method", "postprocess"])[["AP50_95", "AP50", "AP75", "AR100"]].mean()
    macros.to_csv(report["directory"]/"replay_source_macro.csv")
    order = report["paired_ordering"].query("cohort == 'all'")
    order_md = "| Split / source | Comparable GT | Control correct order | Ranking correct order |\n|---|---:|---:|---:|\n"
    for r in order.itertuples():
        order_md += f"| {r.split} / {r.source} | {r.paired_comparable_GT} | {r.original_control_correct_pct:.2f}% | {r.ranking_correct_pct:.2f}% |\n"
    stage_md = "| Validation source / model | Before NMS | After NMS |\n|---|---:|---:|\n"
    for (source, method), row in stage_table.iterrows():
        stage_md += f"| {source} / {method} | {row.roi_before_nms:.2f}% | {row.roi_after_nms_uncapped:.2f}% |\n"
    failure_md = "| Validation source / model | GT | Final hits | No accurate refined candidate | Lost accurate boxes at NMS | Below score .5 |\n|---|---:|---:|---:|---:|---:|\n"
    for source in audit.conditions.SOURCES:
        for method in audit.METHODS:
            f = failures.loc[(source, method)]
            failure_md += (f"| {source} / {method} | {int(f.sum())} | {int(f.get('hit75', 0))} | "
                           f"{int(f.get('no_accurate_refined_candidate', 0))} | {int(f.get('all_accurate_candidates_lost_NMS', 0))} | "
                           f"{int(f.get('confidence_below_0.50', 0))} |\n")
    replay_md = "| Model | Native AP50:95 | Linear Soft-NMS | Delta | Gaussian Soft-NMS | Delta |\n|---|---:|---:|---:|---:|---:|\n"
    for method in audit.METHODS:
        m = macros.loc[method]
        replay_md += f"| {method} | {m.loc['native','AP50_95']:.3f} | {m.loc['linear','AP50_95']:.3f} | {m.loc['linear','AP50_95']-m.loc['native','AP50_95']:+.3f} | {m.loc['gaussian','AP50_95']:.3f} | {m.loc['gaussian','AP50_95']-m.loc['native','AP50_95']:+.3f} |\n"
    ratio = probe["summary"].set_index("method").loc["ranking", "median_auxiliary_over_native"]
    text = f"""**Question and method.** Why did the promotion-only ranking experiment barely change AP50:95, and which next intervention is justified? We compared frozen epoch-20 control/ranking checkpoints on 64 TRAIN and 64 VAL images, matched within source/condition/count/size/edge bins, plus eight reviewed validation illustrations. Overlap was deliberately enriched. We reused 48 verified original-control traces and ran 224 new eval forwards. Two native-sampler repeats gave 256 fresh checkpoint/image observations, with native-loss/pair-selection parity and state/RNG restoration. A separate 16-image-per-checkpoint shared-head gradient probe made no optimiser updates.

**Observation 1: inference ordering did not improve consistently, including on training images.**

{order_md}
Only GT instances with a qualifying good/loose pair in BOTH models contribute to these percentages. Candidate identities differ between models. These small changes do not establish significance. In particular, the evidence does not support the simple explanation that better inference ordering was learned on training frames but failed to transfer to validation.

**Observation 2: accurately placed candidates still disappear during final NMS.** Values below are maximum one-to-one candidate recall at IoU .75, not AP.

{stage_md}
The ranking checkpoint did not reduce the ChimpACT NMS availability drop. The saved sensitivity plot checks the other COCO IoU thresholds too, so the interpretation is not restricted to one displayed threshold.

**Observation 3: NMS is only part of the failure.** Counts below concern final score-.5, IoU-.75 target outcomes on the selected validation sample.

{failure_md}
For the original ChimpACT control, 27 of 55 final misses lose accurate boxes at NMS, while 24 have no IoU-.75 refined candidate at all. Reordering cannot rescue an accurate box that does not exist in that candidate pool. These are descriptive target categories, not an additive causal decomposition of AP.

**Observation 4: the auxiliary loss is active but covers a restricted situation.** In overlap training-mode probes, the ranking checkpoint has eligible pairs for 42.25% of ChimpACT and 45.00% of PanAf GT observations. Repeated observations are not unique animals. Training-mode ordering is mixed; it is kept separate from eval-mode ordering above. Among sampled validation targets losing all accurate boxes at NMS, 17/27 control ChimpACT suppressor pairs and 15/27 ranking ChimpACT pairs meet the hypothetical all-proposal geometry rules. Thus scope exclusions matter, but they cannot alone explain the failure. Examples include cross-GT assignments, originally background proposals and quality gaps below .10. The actual training sampler can further restrict exposure.

The ranking checkpoint's weighted auxiliary/native gradient-norm ratio has median **{100*ratio:.1f}%** in eligible batches on the inspected shared RoI box-head/classifier parameters. This shows a nonzero signal; it does not describe the whole network, reconstruct historical gradients or identify the optimal loss weight. The audit therefore does not justify saying the term was inactive, or assuming a larger weight or more epochs would fix the problem.

**Observation 5: fixed Soft-NMS replays offer modest training-free gains on this sample.** Equal-source macro AP50:95:

{replay_md}
Linear Soft-NMS improves sample AP50:95 on both sources for both checkpoints. Its sample macro AP50 changes by {macros.loc[('original_control','linear'),'AP50']-macros.loc[('original_control','native'),'AP50']:+.3f} points for the control and {macros.loc[('ranking','linear'),'AP50']-macros.loc[('ranking','native'),'AP50']:+.3f} for ranking. Recovery of candidate recall does not translate one-for-one into AP improvement: confidence ordering and duplicate/false-positive costs remain. Fixed score-.5 operating points are not calibration-matched after score decay.

**Visual evidence.** In `NEW_chimpact_substantial_box_overlap_1`, focus G0 has best pre-NMS IoU .776 in the control and .810 in ranking, falling to .598 and .564 after NMS. The actual suppressors have different original-GT assignments, placing that competition outside the implemented same-GT loss rule. This is an illustration, not the dominant error type in the statistical sample. In OV01, focus G4 has no refined candidate reaching IoU .75 in either model (.687 control, .731 ranking), illustrating the separate visibility/localisation limitation. The automatically selected dense Natascha scene mixes overlap, small visible targets and uncertain body boundaries; it must not be presented as a clean isolated occlusion example.

**Recommended next action.** First evaluate the predeclared **linear Soft-NMS** option on the full original validation set using frozen weights. It is the lowest-cost actionable candidate supported by these replays and needs no retraining. Keep AP50:95 primary and check per-source AP, AP50, recall, background false alarms and inference latency. The enriched sample does not establish a full-validation improvement, and no deployment change is made here.

If a further training experiment is undertaken, prioritise **localisation/recognition robustness in the reviewed occluded/overlapping conditions**, within the existing update budget. Targeted augmentation is a reasonable hypothesis to design next; it must respect the datasets' box/visibility conventions. The current evidence does not select an exact augmentation or prove that a different regression loss will help. Another ranking-weight sweep is a lower priority because the present loss is active yet produces no consistent inference-ordering improvement.

**Limitations.** This is a single-seed, historical-control comparison at selected checkpoints, not a causal reconstruction of training. The sample is small, coarsely matched and overlap-enriched; conditions and recording groups remain uneven. Native annotations include visibility/boundary uncertainty. Inference scope is hypothetical; actual sampling probes are fresh and conditional. No significance claim, population prevalence or external-test conclusion is made. AP50:95 remains the primary performance metric; candidate recall at IoU .75 is diagnostic. Friend-labelled external frames remain untouched.

**Presentation outline.**

1. **Why inspect the pipeline?** Ranking was active but full-validation AP50:95 was essentially unchanged.
2. **What remained broken?** Accurate boxes still disappear at NMS; other occluded targets lack accurate candidates before NMS. Show one trace for each.
3. **Why not just train longer?** No consistent inference-ordering gain, restricted supervision coverage, and a measurable gradient signal provide no evidence that extra epochs alone address the failure.
4. **What happens next?** Full-validation linear Soft-NMS check with frozen weights; then one focused, budget-matched robustness experiment if warranted. Report limitations and AP50 trade-offs explicitly.
"""
    audit.write(report["directory"]/"presentation_notes.json", dict(report_id=report["status"]["identity"], markdown=text))
    audit.write(report["directory"]/"visual_review_notes.json", [
        dict(case_id="NEW_chimpact_substantial_box_overlap_1", reviewer="assistant visual inspection", verdict="Useful largely isolated overlap example",
             notes="Large interior animals; mesh/image softness remain. Trace establishes candidate suppression and cross-assignment scope; do not call it the most frequent failure."),
        dict(case_id="AUTO_NMS_scope", reviewer="assistant visual inspection", verdict="Useful mixed dense-scene suppression example",
             notes="Focus G6 is in a tightly interleaved group. Overlap and body-boundary ambiguity coexist; not an isolated overlap control."),
        dict(case_id="AUTO_missing_candidate", reviewer="assistant visual inspection", verdict="Reject as clean isolated occlusion example",
             notes="Focus G3 is a small visible face/portion inside intertwined bodies. Exact full-body attribution is uncertain in this still. Valid native-annotation failure, not proof of an unambiguous full-body regression error."),
        dict(case_id="AUTO_ranking_gain", reviewer="assistant visual inspection", verdict="Useful largely visible single-target gain example",
             notes="The visible chimp is interior, with enclosure mesh/structures. Control retains an IoU .799 box at score .401, below the display cutoff; ranking retains an IoU .884 box at score .768. This is a confidence/localisation gain, not evidence that the auxiliary loss directly corrected NMS ordering. Outcome-selected; no prevalence claim.")])
    audit.write(report["directory"]/"visual_identity.json", dict(report_id=report["status"]["identity"],
        visual_helper_sha256=audit.file_hash(visuals.__file__), finalizer_sha256=audit.file_hash(__file__)))
    print("Saved statistical figures, 11 annotated traces, all-IoU sensitivity and presentation notes", flush=True)


if __name__ == "__main__": main()
