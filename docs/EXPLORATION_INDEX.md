# Early joint feasibility work

[Project overview](../README.md) · [Current application](../UI/README.md) · [Evidence boundaries](PROJECT_EVIDENCE.md)

`notebooks/exploration/` records joint work before responsibilities and evaluation protocols were settled: data/model compatibility, prompted detection, pose-trained detection, fusion features and video statistics. This index does not infer individual ownership, completion or quality from filenames.

| File | Evidence available in this checkout | Status and interpretation |
| --- | --- | --- |
| [Grounding DINO exploration](../notebooks/exploration/grounding_dino/grounding_dino_chimpact.ipynb) | Loads Grounding DINO Tiny, uses chimp/enrichment-object prompts, samples every 15 frames and exports inventories; saved logs show inference. | Implemented and exercised. Object frequencies/confidence are not detection AP, unique-object counts or behaviour accuracy. Some cells retain local paths. |
| [Enrichment inventory](../notebooks/exploration/grounding_dino/enrichment_inventory.csv) and [object summary](../notebooks/exploration/grounding_dino/enrichment_object_summary.csv) | Prompted-detection inventories. | Descriptive model output, not human-verified occurrence or accuracy. |
| [Fusion implementation](../notebooks/exploration/fusion_baseline.py) | Joins pose/box/displacement, object proximity and chimp count/distance/overlap; supports classifier fitting and oracle/predicted statistics. | Implementation exists; a command/export does not prove completed valid evaluation. Explicit count/proximity concepts already appeared here, but are not current classifier inputs. |
| [Pose detector trainer](../notebooks/exploration/train_chimpact_pose.py) | Keypoint R-CNN training/resume entrypoint. | Capability predates the focused detector narrative; completion needs run logs/checkpoints. Do not claim E04 was first-ever training. Relocated imports require consolidation. |
| [Early raw-video pipeline](../notebooks/exploration/predict_raw_video.py) | Pose/tracking, prompted objects, fusion and statistics wiring. | Historical implementation, not current classifier v3. Still references old `privi.*` imports; not a verified fresh-checkout CLI. |
| [Classifier notebook](../notebooks/exploration/chimp_classification.ipynb) | Git LFS pointer rather than hydrated notebook JSON. | No scores used; inspect the recovered object before drawing conclusions. |
| [Prediction notebook](../notebooks/exploration/chimp_predict_1.ipynb) | Git LFS pointer. | Output/completion not verified from this checkout. |
| [Evaluation notebook](../notebooks/exploration/chimpact_evaluate.ipynb) | Git LFS pointer. | A filename containing “evaluate” does not prove a completed/current evaluation. |
| [ChimpACT notebook](../notebooks/exploration/chimpact_wy.ipynb) | Git LFS pointer. | Historical context; no numeric evidence reused. |
| [Colab training notebook](../notebooks/exploration/train_chimpact_colab.ipynb) | Git LFS pointer. | Old root README paths/branch commands are not current setup. |
| [Loader adaptation](../notebooks/exploration/modified_privi_files/model_loader.py), [logging adaptation](../notebooks/exploration/modified_privi_files/wandb.py) | Compatibility/logging changes to upstream code. | Implementation contribution, not an accuracy gain itself. |
| [Old tests](../notebooks/exploration/tests_old/) | Historical fusion/pipeline test intent. | Not proof that the current complete application was validated. |

## Concepts revisited and claims to avoid

Early fusion inferred a nearby social partner geometrically; this was not labelled interaction-edge GT or enforced grooming/being-groomed classification. Oracle statistics check aggregation, not recognition from raw video.

The later [local-plus-global classifier](../notebooks/privi_local_global_context.ipynb) revisited context as concatenated visual features. It still classified a target chimp, not a group of huddled chimps jointly. Its historical cached-target provenance needs checking before reusing numeric outputs; the README describes the study without a validated gain/failure claim.

“Not carried forward” means absent from the current system, not necessarily rejected in a controlled experiment. Retrospective reasons for preferring RGB clips must be labelled as interpretation where no historical decision record establishes that connection.

## Reopening this material

Start with [reproduction instructions](REPRODUCIBILITY.md), not Run all across exploration. `TODO_VERIFY` LFS recovery and moved-path tracking rules after organisation. Prioritise the README-linked evidence notebooks. Preserve historical protocols and obsolete-output notices instead of silently relabelling old results.

## Retired historical guides

The long Colab evaluation/prediction, pose/object-fusion and raw-video setup
guides were retired during consolidation. Their project-level contribution and
limitations are now in the root README; the original notebooks/scripts remain
the primary implementation record. Old commands refer to a former package layout
and old classifier/cadence, not current v3 setup. Historical quoted Colab scores
were not revalidated from the unhydrated notebooks and are not current accuracy
evidence. The duplicate dataset-evaluation reference is retained in the upstream
PriVi package. The earlier README-only consolidation record is superseded by
the all-Markdown audit record.
