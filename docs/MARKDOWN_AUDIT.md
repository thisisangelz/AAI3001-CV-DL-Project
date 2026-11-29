# All-Markdown assessment audit

Audit date: 29 November 2026. The root README is the complete grading narrative.
This record is optional maintenance evidence and is not linked as required reading.

## Scope and outcome

- Reviewed **49 existing Markdown files** in the current tracked/pending project
  tree, including upstream reference scope. Virtual environments, downloaded
  packages and ignored generated run/build documents are outside this audit.
- Promoted only assessment-relevant decisions, methods, results and limitations.
  Code registers/static snapshots were classified as implementation evidence;
  proposed plans were not treated as evaluated experiments. This was not a new
  independent reproduction of every experiment or every embedded code line.
- Retired five redundant/obsolete guides. Primary notebooks/scripts, historical
  evidence, upstream attribution and operational contracts remain available.
- The root now has **two links to two local Markdown documents**, each once,
  inside one optional technical-instructions expander: evaluation/retraining and
  cloud deployment. Its scientific explanations require no other narrative page.
  Direct notebooks, CSV/JSON, code and official-source links provide proof.

## Important information promoted

| Topic | What is now explained in the root README | Evidence basis |
| --- | --- | --- |
| Label design | Full 16-class priority, why it exists, animal-specific roles, 516 training exclusions and unchanged validation/test. | Single-label specification and v3 target implementation. |
| Dataset/evaluation integrity | Local ChimpBehave 1,021 vs published earlier 1,121 segments; unresolved reason; candidate eligibility vs human approval; weak per-class recording support; saved rebuild/checksum evidence. | Source audit, pinned v3 protocol/validation and annotation records. |
| Annotation contribution | Recorded nine-clip/245-frame pilot flagged 135 suspicion frames; proposals are not GT, accuracy or full-source coverage. | Missing-detection validation record. |
| Detector progression | Frozen quality head, quality-target replacement, recording balancing and promotion-only ranking have distinct changes, outcomes and trade-offs. | Saved full-validation/latency tables and experimental notebooks. |
| Diagnostic decisions | Matched-source gap persists; ranking activity did not establish learned ordering; pair gates miss relevant competitors and some accurate candidates are absent. | Conditional source/matched-target reports, not population AP or historical training replay. |
| Classifier choice | Architecture-matched PriVi/V-JEPA advantage, lack of reliable MLP gain, per-class weaknesses and the temporal-CNN/shuffled control (run table recovered from the team Drive). | Saved recording-CV outputs (including cell 19), the classifier evidence tables in `docs/classifier_review/evidence/` and execution-status checks. Exact per-class figures were not newly promoted without their primary table. |
| Early work | Joint prompted detection, pose/object/count/proximity fusion, whole-video/per-chimp RGB progression; old pacing/partner assumptions are not deployed claims. | Surviving early scripts/index; unhydrated/unverified outputs were not promoted. |
| Augmentation meaning and deployment trade-off | Synthetic occluders, shadow/gamma changes, eight reviewed train donors, actual exposure, equal update budgets and paired recall/precision/TP/FP for the chosen variant. | Augmentation implementation plus retained exposure/count/uncertainty CSVs. |

No loss/metric values were recomputed by training or inference. New promoted
numbers were checked against retained result tables/saved outputs, with population,
metric, threshold and uncertainty qualifications kept alongside them.

## File-by-file decisions

| Audited Markdown file | Disposition | Why / assessment coverage |
| --- | --- | --- |
| `README.md` | Main assessment document | Promoted missing methods, results and caveats; removed narrative-document dependencies. |
| `UI/README.md` | Keep technical instructions | Root README covers grading-level behaviour; exact operations/reproduction remain optional. Only the latter two are linked from the root. |
| `data/chimp_merge_v2/LEGACY_PROTOCOL.md` | Keep legacy protocol record | Old run/build provenance only; root describes the actual v3 and pinned classifier/detector views. |
| `data/chimp_merge_v2/VALIDATION.md` | Keep legacy protocol record | Old run/build provenance only; root describes the actual v3 and pinned classifier/detector views. |
| `data/chimp_merge_v2/chimpbehave_missing/REVIEW_GUIDE.md` | Keep legacy review evidence | Root distinguishes the 245-frame pilot/135 review candidates from annotations or all-source coverage; exact cache/schema instructions remain specialist. |
| `data/chimp_merge_v2/chimpbehave_missing/VALIDATION.md` | Keep legacy review evidence | Root distinguishes the 245-frame pilot/135 review candidates from annotations or all-source coverage; exact cache/schema instructions remain specialist. |
| `data/chimp_merge_v2/inputs/ANNOTATION_INPUTS.md` | Keep legacy protocol record | Old run/build provenance only; root describes the actual v3 and pinned classifier/detector views. |
| `data/chimp_merge_v3/ANNOTATION_INPUTS.md` | Keep reproducibility contract | Root includes split rationale/counts, 16-class coverage, candidate-vs-approval caveat, immutable sources and independent build checks. Exact schemas/checks remain reproducible. |
| `data/chimp_merge_v3/PROTOCOL.md` | Keep reproducibility contract | Root includes split rationale/counts, 16-class coverage, candidate-vs-approval caveat, immutable sources and independent build checks. Exact schemas/checks remain reproducible. |
| `data/chimp_merge_v3/VALIDATION.md` | Keep reproducibility contract | Root includes split rationale/counts, 16-class coverage, candidate-vs-approval caveat, immutable sources and independent build checks. Exact schemas/checks remain reproducible. |
| `deployment/space/README.md` | Keep technical instructions | Root README covers grading-level behaviour; exact operations/reproduction remain optional. Only the latter two are linked from the root. |
| `docs/BOX_QUALITY_HEAD.md` | Keep experiment/recovery protocol | Root now distinguishes interventions and their findings. Switches/cache layouts/exact recovery rules stay available without being mandatory reading. |
| `docs/CLASSIFIER_V3.md` | Retired (29 Nov) | All content moved into the root README's classifier section, with its tables in `docs/classifier_review/evidence/`. |
| `docs/Colab_Guide_Evaluation_and_Prediction.md` | Retired | Obsolete setup/demo narrative; important scope/contribution moved into the README and primary code retained. |
| `docs/DOCUMENTATION_MAP.md` | Retired | Superseded by this all-Markdown audit. |
| `docs/END_TO_END_VIDEO.md` | Retired | Obsolete setup/demo narrative; important scope/contribution moved into the README and primary code retained. |
| `docs/EVAL_DATASETS.md` | Retired | Duplicate upstream reference; vendor original retained. |
| `docs/EXPLORATION_INDEX.md` | Keep artifact index | Root now summarises feasibility routes and what was not established; this file is optional artifact navigation. |
| `docs/FUSION_BASELINE.md` | Retired | Obsolete setup/demo narrative; important scope/contribution moved into the README and primary code retained. |
| `docs/MOBILENET_BOXQUALITY.md` | Keep experiment/recovery protocol | Root now distinguishes interventions and their findings. Switches/cache layouts/exact recovery rules stay available without being mandatory reading. |
| `docs/MOBILENET_EXTERNAL_EVALUATION.md` | Keep experiment/recovery protocol | Root now distinguishes interventions and their findings. Switches/cache layouts/exact recovery rules stay available without being mandatory reading. |
| `docs/MOBILENET_RANKING_EXPERIMENT.md` | Keep experiment/recovery protocol | Root now distinguishes interventions and their findings. Switches/cache layouts/exact recovery rules stay available without being mandatory reading. |
| `docs/MOBILENET_SAMPLING_EXPERIMENT.md` | Keep experiment/recovery protocol | Root now distinguishes interventions and their findings. Switches/cache layouts/exact recovery rules stay available without being mandatory reading. |
| `docs/PROJECT_EVIDENCE.md` | Keep claim/evidence index | Corrected-label and incomplete-evaluation boundaries remain in the root. Index is optional traceability, not required narrative. |
| `docs/REPRODUCIBILITY.md` | Keep technical instructions | Root README covers grading-level behaviour; exact operations/reproduction remain optional. Only the latter two are linked from the root. |
| `docs/SUBMISSION_CHECKLIST.md` | Keep internal checklist | Unresolved access, identity, integration and attribution items are already stated in the root; no root link needed. |
| `docs/VIDEO_VIEWER.md` | Keep specialist viewer manual | Root explains synchronised review and annotation/proposal scope. Widget APIs and data contracts are implementation reference. |
| `docs/chimpbehave_review_audit/submission_audit.md` | Keep dated annotation evidence | Root includes counts, frame mapping, spot-check limits and later completeness confirmation without rewriting old flags. |
| `docs/dataset_review/source_audit.md` | Keep source/provenance audit | Local release discrepancies, metadata-vs-visual limits and native-vs-reviewed example scope are now explicit in the root. |
| `docs/detector_difficult_video_review.md` | Keep diagnostic protocol | Root explains selected-case bias, full-GT matching, geometry proxies, confidence cuts and annotation uncertainty; exact case IDs remain evidence. |
| `docs/detector_metrics_review/detector_experiment_metrics_review.md` | Keep full evidence ledger | Root has major progression, controls, key numbers, diagnostic limits and decisions; detailed E04–E25 ledger remains proof. |
| `docs/detector_metrics_review/evidence/e08_merge_design.md` | Keep historical evidence snapshot | Frozen source/protocol snapshot, not a live narrative or current policy. Do not rewrite historical measurements. |
| `docs/detector_metrics_review/evidence/e08_v3_dataset.md` | Keep historical evidence snapshot | Frozen source/protocol snapshot, not a live narrative or current policy. Do not rewrite historical measurements. |
| `docs/detector_model_comparison.md` | Keep benchmark/recovery protocol | Root states common population, source-macro metrics, recipe/latency scope and historical-control limits; mechanics are specialist reference. |
| `docs/detector_model_comparison_validation.md` | Keep dated preflight evidence | Explicitly marked initial preflight; do not confuse smoke/interface validation with completed model performance. |
| `docs/merged_chimpwatch_audit/DETECTOR_USE_REVIEW.md` | Keep historical audit evidence | Root explains source-only AP shortcut, unsupported classes, identity semantics and why task-aware views were needed. Historical recommendations are not current protocol. |
| `docs/merged_chimpwatch_audit/NOTEBOOK_REVIEW.md` | Keep historical audit evidence | Root explains source-only AP shortcut, unsupported classes, identity semantics and why task-aware views were needed. Historical recommendations are not current protocol. |
| `docs/merged_chimpwatch_audit/PRIORITIZED_ISSUES.md` | Keep historical audit evidence | Root explains source-only AP shortcut, unsupported classes, identity semantics and why task-aware views were needed. Historical recommendations are not current protocol. |
| `docs/merged_chimpwatch_audit/initial_export_audit.md` | Keep historical audit evidence | Root explains source-only AP shortcut, unsupported classes, identity semantics and why task-aware views were needed. Historical recommendations are not current protocol. |
| `docs/primate_merge_design/BUILD_READINESS.md` | Keep historical design record | Root covers implemented native semantics, task roles, windows, groups and corrections. Proposed heads/splits are not deployed features. |
| `docs/primate_merge_design/source_design.md` | Keep historical design record | Root covers implemented native semantics, task roles, windows, groups and corrections. Proposed heads/splits are not deployed features. |
| `docs/rfdetr_merged_training_audit/decision_audit.md` | Keep dated audit/proposals | Root retains actual crop/schedule/quality findings and justified future work; per-code alternatives are hypotheses, not completed runs. |
| `docs/rfdetr_merged_training_audit/decision_register.md` | Keep dated audit/proposals | Root retains actual crop/schedule/quality findings and justified future work; per-code alternatives are hypotheses, not completed runs. |
| `docs/rfdetr_merged_training_audit/experiment_plan_intro.md` | Keep generator input | Duplicates the plan introduction but is actively read by build_experiment_plan.py; not an extra project chapter. |
| `docs/rfdetr_merged_training_audit/notebook_source.md` | Keep code evidence snapshot | Embedded code is an inspectable historical snapshot, not a completed experiment or material to copy into the root. |
| `docs/rfdetr_merged_training_audit/ranked_experiments.md` | Keep dated audit/proposals | Root retains actual crop/schedule/quality findings and justified future work; per-code alternatives are hypotheses, not completed runs. |
| `docs/v3_single_label_rule.md` | Retired (29 Nov) | Priority order, motivation, 516 training exclusions, class counts and untouched val/test are in the root README; the rule itself is `single_label_targets()` in `notebooks/video_pipeline/v3_windows.py`. |
| `notebooks/privi-main/README.md` | Keep upstream reference | Attribution/reference only; preserved unchanged, not project commands or project results. |
| `notebooks/privi-main/docs/EVAL_DATASETS.md` | Keep upstream reference | Attribution/reference only; preserved unchanged, not project commands or project results. |

## Interpretation corrections

The supporting classifier report now distinguishes its small positive unsmoothed
track-bootstrap test estimate from uncertain recording-CV superiority. Historical
quality/sampling/ranking instructions and initial benchmark preflight have scope
notices, so AP50:75 reporting, an already-used external set and a not-started
preflight dashboard cannot be mistaken for current project status. The prebuild
checklist is explicitly historical rather than a claim v3 was never implemented.

The original README edits, scientific evidence and notebook outputs were retained.
No dataset, checkpoint, training code path, deployment or model inference was
changed. One legacy trainer docstring now points to the surviving environment guide.

## Link-check boundary

Current main/technical documents use working repository-relative links. Two old
relative links inside `detector_metrics_review/evidence/e08_v3_dataset.md` still
assume the original dataset folder; that verbatim evidence snapshot was not
rewritten. Its current protocol and verification are accessible through the
reproduction guide. Historical absolute machine/code-line references in the
RF-DETR audit snapshots are also retained as dated provenance; they are not
dependencies of the main README. Saved output/provenance hashes were not rewritten.
