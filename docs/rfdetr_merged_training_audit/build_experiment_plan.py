"""Generate the ranked experiment plan and reconcile every audited decision."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]

# Ordered by expected decision value for this project, not predicted AP gain.
# Each tuple: title, primary goal, first candidate, justification, implementation, IDs.
FAMILIES = [
    ("Balance recordings within each source", "Generalization / overfitting", "Change sampler balance from source to source_recording; retain source mixture and draw budget.", "Directly reduces the dominance of long recordings; already implemented; valuable against the large ChimpACT fit gap.", "Existing config option", "S02 S08"),
    ("Mild photometric augmentation", "Generalization / overfitting", "Add brightness/contrast variation, probability 0.3, bounded to about +/-15%; preserve native geometry, flip and normalization.", "Tests appearance robustness with a modest transform. This strength is a proposed starting point, not an established optimum.", "Adapter needed: preserve backend/pixel path", "P07 P08"),
    ("Higher-resolution 640 training", "Small animals / visual detail", "Train at 640 instead of 512 using the same draw/update budget and otherwise the same recipe.", "Direct detail hypothesis; the historical 640 checkpoint is not a controlled substitute. 640 has 1.5625x as many image pixels; runtime is not implied by that ratio.", "Existing config option; memory probe", "P03"),
    ("Moderately stronger weight decay", "Generalization / overfitting", "Change weight_decay from 1e-4 to 5e-4; preserve the existing parameter exclusions.", "A simple, interpretable regularization test. A lower training score alone is not success.", "Recipe override", "T09"),
    ("Remove the native random-crop branch", "Small animals / visual detail", "Set scale_jitter=False; preserve horizontal flips, input size and other settings.", "Tests whether clipping/removing animals in native crops hurts the task. Native decoding extent is derived from this setting, so report this as a pipeline treatment; lock draft policy too for a geometry-only claim.", "Recipe override; verify resolved transforms", "P04 P06"),
    ("Freeze a small encoder prefix", "Generalization / overfitting", "Freeze input embeddings and blocks 0-1 before optimizer construction; keep later blocks and detection components trainable.", "Tests constrained adaptation against the fit gap. Existing short trials measured speed only and did not establish accuracy benefit.", "Training adapter needed", "M12 B01"),
    ("Small-animal-only safe crops", "Small animals / visual detail", "From the matched crop control, target only boxes with reference-512 projected short side below 64; retain the 0.20 attempt gate and geometry.", "Separates small-object targeting from overlap targeting after the mixed policy produced opposite source trends.", "Crop adapter plus matched control", "C03 C09 C10"),
    ("Overlap-group-only safe crops", "Overlapping animals / localization", "From the matched crop control, target connected overlap groups only; retain all group members and the 0.20 attempt gate.", "Tests crowd separation directly. Baseline ChimpACT small-and-overlap recall is weak; targeting is still a geometric proxy, not verified occlusion.", "Crop adapter plus matched control", "C03 C04 C08"),
    ("Source-balanced coverage without replacement", "Generalization / overfitting", "Use source-specific shuffled queues, retaining 50:50 expected source exposure and 15,264 draws; reset a queue only after that source pool is exhausted.", "Avoids within-queue repeats while retaining the complete pool. Requires new sequence/recovery auditing; there is no claim that fewer repeats always help.", "Sampler and recovery adapter", "S03 S10"),
    ("Small stochastic-depth regularization", "Generalization / overfitting", "Compare drop_path=0.05 with 0.0; retain architecture and pretrained weights.", "A focused regularization test after checking learning curves; it can also cause underfitting.", "Model/train-config plumbing needed", "M14"),
    ("Align LR decay and stopping", "Optimization / general quality", "At the existing 954 updates/epoch, compare StepLR step_size=10 versus 15, keeping patience, eligibility, max budget and gamma unchanged.", "A narrow initial test lets decay occur before some possible plateau stops. More general update-based schedules are follow-ups, not extra changes in this first run.", "Recipe override", "S04 T10 T16 T17"),
    ("Retain more context in targeted crops", "Generalization / overfitting", "From the crop-control family, compare margin range 0.30-0.50 with 0.15-0.35, changing no other crop factor.", "Tests whether lost scene/body context contributes to ChimpACT regressions. Larger margins can lower crop success and magnification; audit both.", "Crop adapter plus matched control", "C06 C07"),
    ("Difficulty-aware training mixture", "Overlapping animals / localization", "Replace 20% of draws within each source with GT-defined difficult examples; preserve source probabilities and sample ordinary examples in the other 80%.", "Raises exposure to small/overlap cases without changing crop geometry. 20% is a proposed screen, not a measured optimum.", "Sampler adapter; predeclare difficulty", "S07 C05"),
    ("Tiled inference on the existing checkpoint", "Small animals / visual detail", "Compare full-frame prediction with 2x2 overlapping tiles plus the original full frame; declare tile overlap and cross-tile fusion before scoring.", "Can test a detail hypothesis without retraining, but may lose context, duplicate objects and cost many detector calls. This is inference enhancement, not a learned-weight improvement.", "Inference/fusion adapter; no training", "E17"),
    ("Full-detail JPEG decode for all training draws", "Small animals / visual detail", "Disable native draft decoding throughout training; preserve the JPEG bytes and all downstream transforms.", "Separates source-detail handling from targeted framing. Benefit is conditional on the original JPEG actually being draft-reduced.", "Dataset adapter needed", "P11 C11"),
    ("Lower encoder learning rate", "Generalization / overfitting", "Compare encoder base LR 5e-6 versus 1e-5 with layer/component decay unchanged.", "Tests less backbone adaptation. Ranked below sampling/appearance regularization because current early-block rates are already very small.", "Recipe override", "T07"),
    ("Less aggressive layer-wise LR decay", "Optimization / general quality", "Compare lr_vit_layer_decay=0.9 versus 0.8 with base/component LRs unchanged.", "Tests under-adaptation of early features; raising early-layer updates can worsen generalization, especially on ChimpACT.", "Recipe override", "T08"),
    ("Adjust localization-loss balance", "Overlapping animals / localization", "Compare GIoU coefficient 3 versus 2, keeping L1=5, class=1 and matching costs unchanged.", "Useful if AP75/localization remains weaker than AP50. Coefficient 3 is a proposed bounded test; it may not improve missed-animal recall.", "Criterion/default plumbing needed", "T02"),
    ("Change source mixture", "Generalization / overfitting", "If both sources are equally important, compare ChimpACT:PanAf 60:40 with 50:50; declare the actual deployment objective first.", "Can protect a source that regresses, but intentionally trades source exposure; sampling alone cannot repair label inconsistency.", "Sampler adapter needed", "S01"),
    ("Correct verified training-label issues", "Data quality / false positives", "Create a versioned training-only correction release for independently verified omissions/box extents; retain the common frozen validation benchmark and report its limitations.", "Potentially high value when a material error rate is established. Conditional rank reflects review/release work, not a belief that known wrong labels should be ignored.", "Review and versioned release required", "D04 D05 D11 C15"),
    ("Reviewed negative-frame quota", "Data quality / false positives", "After reviewing negatives, test a predeclared per-source empty/positive quota at the same draw budget.", "Tests false-alarm learning while protecting positive exposure. Repeatedly oversampling 14 ChimpACT native-empty frames would be a poor first implementation.", "Review and sampler adapter required", "D08 S08"),
    ("Temporal-diversity selection", "Generalization / overfitting", "Version a training pool using a wider PanAf gap or motion/diversity selection, preserving validation and the update budget.", "Tests redundant backgrounds/views, but removes data and changes coverage; not a free augmentation.", "New training snapshot/export needed", "D06"),
    ("Multi-scale model inputs", "Small animals / visual detail", "Compare a declared compatible input-resolution range with fixed 512; report its actual sampled resolutions and compute.", "Tests scale robustness; final-input multi-scale and native crop jitter are different switches.", "Recipe override; hardware probe", "P09"),
    ("Aspect-preserving resize and padding", "Small animals / visual detail", "Implement a consistent aspect-preserving training/inference path with verified original-coordinate restoration.", "Tests distortion at the cost of padding and altered pretrained attention geometry; high implementation/verification burden.", "Data/inference adapter needed", "P03 P13"),
    ("Higher encoder learning rate", "Optimization / general quality", "Compare encoder base LR 3e-5 versus 1e-5 with layer/component decay unchanged.", "A bounded under-adaptation test; current fit evidence does not justify assuming stronger adaptation fixes overfitting.", "Recipe override", "T07"),
    ("Main learning-rate adjustment", "Optimization / general quality", "Compare main LR 5e-5 versus 1e-4 while leaving encoder LR/decay unchanged; inspect actual parameter groups.", "Tests head/decoder optimization. It changes convergence, and any apparent gain must respect the declared stopping/budget rule.", "Recipe override", "T07"),
    ("Targeted-crop attempt frequency", "Small animals / visual detail", "Only after selecting a useful targeting policy, compare probability 0.30 versus 0.20 with all geometry held fixed.", "Lower priority than separating small/overlap targeting: more attempts do not fix no-candidate or unsafe geometry cases.", "Crop policy option; matched control", "C02 C12"),
    ("Crop safety/geometry family", "Overlapping animals / localization", "Test one of overlap threshold, attempt budget, size limits or box-safe native-crop replacement at a time; preserve valid pixel/label correspondence.", "Can improve eligible exposure but easily changes context, object count and magnification together. Do not loosen correctness checks just to increase success rate.", "Crop/native-transform adapter", "P05 P06 C04 C05 C07 C08 C09 C10"),
    ("Warmup or gradient-clipping sensitivity", "Optimization / general quality", "If gradients/early loss show instability, test 500-update LR warmup; assess clip-norm changes separately after measuring clipping frequency.", "A conditional optimization family; stable training is not evidence that either switch needs changing.", "Scheduler/diagnostic adapter; one factor per run", "T11 T13"),
    ("Larger released detector", "Optimization / general quality", "Compare RF-DETR Medium with Small under the declared update/data budget and compatible released initialization.", "Tests capacity and cost, not a novel adaptation mechanism. Larger capacity can increase overfitting and may need a distinct fair tuning budget.", "Model adapter and hardware probe", "M01"),
    ("Finer projector feature scale", "Small animals / visual detail", "Prototype a compatible P3/finer feature path while preserving the rest of the model as far as weight interfaces allow.", "Direct spatial-resolution hypothesis but considerable engineering and pretrained-compatibility risk; later than input-detail tests.", "Architecture work required", "M05"),
    ("EMA sensitivity", "Optimization / general quality", "Compare EMA decay 0.997 versus 0.993, retaining tau, interval, training budget and EMA selection rule.", "Can change averaging/selection behavior; small improvements need seed repeats and one common inference adapter.", "Recipe override", "T14"),
    ("LoRA or progressive unfreezing", "Generalization / overfitting", "Choose one adaptation strategy and compare with full fine-tuning; specify rank/targets or unfreezing schedule in advance.", "Could constrain adaptation, but needs a new training contract and follow-up tuning. Do not combine with crop or sampler changes initially.", "Training/model adapter required", "M12"),
    ("Explicit task-head initialization", "Optimization / general quality", "Compare a documented fresh class-head initialization with the native pretrained-row truncation/repetition; retain class mapping and backbone weights.", "A clean initialization question; it may reduce useful priors or slow convergence rather than improve AP.", "Weight-loading adapter required", "M15"),
    ("Optimizer alternative", "Optimization / general quality", "Only after the AdamW controls are understood, compare another optimizer using its own predeclared fair LR-tuning budget.", "A single badly tuned SGD/AdamW comparison would be uninformative; less task-specific than data/detail interventions.", "Recipe option plus fair tuning", "T06"),
    ("Classification/matching/auxiliary supervision family", "Overlapping animals / localization", "Test one compatible classification-loss, matcher-cost, auxiliary-loss or Group-DETR group-count change at a time.", "These alter how detections receive supervision; broad searches are expensive and coupled, so follow measured localization/ranking failures.", "Criterion/model adapter required", "T01 T03 T04 T05"),
    ("Decoder and head capacity family", "Overlapping animals / localization", "Choose one supported decoder-depth, query-count, cross-attention-point, reference-refinement, head-depth or feature-tap change.", "Potential crowd/localization work, but more queries alone have little rationale with 300 existing slots. Check checkpoint shapes and controlled latency.", "Architecture work required", "M04 M06 M07 M08 M09 M10 M11"),
    ("Backbone, patch or attention-window redesign", "Optimization / general quality", "Choose one compatible backbone/patch/window variant with explicit weight transfer and parameter/compute accounting.", "Largest pretrained-interface and attribution burden among single-frame options; not a first-batch ablation.", "Substantial architecture work", "M02 M03"),
    ("Additional reviewed data or auxiliary task", "Data quality / false positives", "Choose either a fully reviewed extra source or a separately labelled class/mask/pose task; each is a different experiment.", "Can provide new information but requires supervision and a new protocol. Focal-only boxes cannot simply be admitted as complete scenes.", "New labels/data and model work", "D03 D10 M13"),
    ("Temporal detection or downstream temporal fusion", "Overlapping animals / localization", "Choose a temporal detector or explicitly separate tracker/fusion stage, then score detection and temporal consistency separately.", "May help video continuity, but cannot recover invisible detail by assumption and expands the original single-frame scope.", "Major pipeline change", "M16"),
    ("Image encoding or normalization study", "Small animals / visual detail", "First verify a real pixel limitation; compare lossless encoding or alternative normalization individually, with consistent train/inference preprocessing.", "Low priority given quality-95 sources and pretrained normalization; avoid disrupting a useful input convention without evidence.", "New export or normalization adapter", "P02 P10"),
]

SUPPORT = [
    ("Q1", "Refresh fixed-checkpoint evidence", "Use the existing broad/matched fit cohorts and full-GT object slicing; repeat the same cohort protocol for finalists. This is a diagnostic, not a new trainable model.", "F01 F02 F03 F04 F05 F06 F07 F08 F09"),
    ("Q2", "Recording-stratified annotation review", "Review suspected missing animals and inconsistent extents, plus random recording-stratified examples. Review work can proceed while unchanged-data candidates train; publish corrections as a separate experiment.", "D04 D05 D11 D15 C15 E12 R04"),
    ("Q3", "Preprocessing parity diagnostic", "Compare native validation and standalone prediction on identical checkpoint/images before attributing small metric drift to learning.", "P12 E09"),
    ("Q4", "Matched crop-control infrastructure", "Build a no-targeted-crop control using the same per-draw native RNG wrapper; preserve baseline draft behavior and force full decode only when the corresponding targeted treatment requires it. The existing policy rejects probability zero, so this requires a supported adapter. Ranks 7,8,12,27,28 depend on this control. A crop-detail mechanism claim needs an additional full-decode control.", "C01 C10 C11 C13 C14 C16"),
    ("Q5", "Repeated seeds and recording-level uncertainty", "Retain seed 42 for screening; repeat promising baseline/candidate pairs with seeds 43 and 44. Report all repeats, including regressions. Evaluate recording-level uncertainty, noting ChimpACT has only three validation components.", "S06 E15"),
    ("Q6", "Matched source-only controls for the contribution claim", "Train a fresh v3 ChimpACT-only control if claiming that adding PanAf helps; a PanAf-only control is informative too. Use the same initialization, declared updates and common validation protocol. The existing historical 640 model is not that control.", "D02 D14"),
    ("Q7", "Threshold and cache-floor sensitivity", "Using saved scores, choose a validation operating point against a predeclared recall/FP objective; retain confidence 0.5 as the common comparison too. Investigate lower cache floor or caps only with a demonstrated need, preserving geometry validity and matching definitions.", "E02 E03 E05 E10 R02"),
    ("Q8", "Physical batch, accumulation and loader throughput", "Benchmark physical batches/workers while retaining effective batch, consumed draws, recovery semantics and validation coverage. An effective-batch learning study is separate. Any new worker policy must preserve auditable sampling.", "S05 S09 T12 T19"),
    ("Q9", "Precision, compiled/exported inference and memory", "Benchmark explicit precision, fusion, gradient checkpointing, compile/graphs or exports separately; measure accuracy with the same artifact and record runtime. Fixed seeds do not establish bit identity across GPUs.", "T18 T20 T21 E01"),
    ("Q10", "Paired complete-stage timing", "Use representative warmups, opposite-order repeats and comparable power/thermal conditions. Include validation and preprocessing when claiming whole-run savings. The existing freeze benchmark is timing-only and its calibration is not an accuracy trial.", "E13 B01 B02 B03 B04 B05 B06 R09"),
]


def build() -> None:
    register_path = DEST / "decision_register.md"
    rows = {}
    for line_number, line in enumerate(register_path.read_text(encoding="utf-8").splitlines(), 1):
        if re.match(r"^\| [A-Z][0-9]{2} \|", line):
            fields = [s.strip() for s in line.split("|")[1:-1]]
            rows[fields[0]] = {"choice": fields[1], "kind": fields[4], "line": line_number}
    assert len(rows) == 134
    families = [dict(rank=i, title=t, goal=g, first_candidate=c, rationale=r,
                     readiness=s, register_ids=ids.split())
                for i, (t, g, c, r, s, ids) in enumerate(FAMILIES, 1)]
    support = [dict(id=i, title=t, action=a, register_ids=ids.split()) for i, t, a, ids in SUPPORT]
    mapping = {}
    for decision, record in rows.items():
        ranks = [f["rank"] for f in families if decision in f["register_ids"]]
        checks = [q["id"] for q in support if decision in q["register_ids"]]
        if not ranks and not checks and "Keep" not in record["kind"]:
            raise ValueError(f"Unaccounted experimental decision: {decision}")
        mapping[decision] = {"ranks": ranks, "support": checks,
                             "disposition": "candidate experiment" if ranks else "supporting work" if checks else "preserve common protocol"}
    referenced = {i for f in families for i in f["register_ids"]} | {i for q in support for i in q["register_ids"]}
    assert referenced <= set(rows), referenced - set(rows)
    out = dict(date="2026-11-11", ranking_basis="Project-specific decision value; not predicted gain or an empirical optimal order",
               decision_register_sha256=hashlib.sha256(register_path.read_bytes()).hexdigest(),
               experiment_families=families, supporting_work=support, decision_map=mapping)
    (DEST / "experiment_priorities.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    intro = (DEST / "experiment_plan_intro.md").read_text(encoding="utf-8")
    text = [intro, "", "## Complete global order", "",
            "Ranks are shared across categories. They prioritize plausible benefit, task evidence, clean attribution, implementation effort and training cost. Neighbouring ranks are judgment calls. Later rows are experiment families: run one change at a time, not all options together.", "",
            "| Global rank | Experiment | Primary target | First comparison | Readiness | Register IDs |",
            "|---|---|---|---|---|---|"]
    for f in families:
        text.append(f"| {f['rank']} | {f['title']} | {f['goal']} | {f['first_candidate']} | {f['readiness']} | {', '.join(f['register_ids'])} |")
    text += ["", "## The same ranking grouped by problem", "",
             "The category is the main hypothesis. Most interventions can affect several problems; none guarantees that overfitting, small-object misses or overlap errors will be fixed."]
    for goal in dict.fromkeys(f["goal"] for f in families):
        text += ["", f"### {goal}", "", "| Global rank | Experiment | Why this position / limitation |", "|---|---|---|"]
        for f in families:
            if f["goal"] == goal:
                text.append(f"| {f['rank']} | {f['title']} | {f['rationale']} |")
    text += ["", "## Supporting work: do not spend a full training run on every register row", "",
             "Q1-Q4 can start immediately and in parallel with simple unchanged-data training candidates. Q5 is finalist validation. Q6 is required for a claim about the benefit of merging sources. Q7 is an operating-point study, while Q8-Q10 are execution/deployment studies. Their value is not captured by expected training AP gain.", ""]
    for q in support:
        text += [f"**{q['id']}: {q['title']}.** {q['action']} Register: {', '.join(q['register_ids'])}.", ""]
    text += ["## Complete reconciliation of all 134 decisions", "",
             "The original register contains decisions and guardrails, not 134 independent training experiments. Every ID appears below. Preserve common-protocol rows across all candidates; support rows are evidence/engineering work. IDs can map to several hypotheses without implying those changes belong in the same run.", "",
             "| Register ID | Decision | Assigned priority / work |", "|---|---|---|"]
    for decision, record in rows.items():
        m = mapping[decision]
        assignment = ", ".join([f"rank {r}" for r in m["ranks"]] + m["support"]) or "Keep fixed across comparisons"
        text.append(f"| [{decision}](<{register_path.as_posix()}:{record['line']}>) | {record['choice']} | {assignment} |")
    (DEST / "ranked_experiments.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps({"ranked_families": len(families), "supporting_workstreams": len(support),
                      "decisions_reconciled": len(mapping),
                      "preserve_protocol": sum(m["disposition"] == "preserve common protocol" for m in mapping.values())}))


if __name__ == "__main__":
    build()
