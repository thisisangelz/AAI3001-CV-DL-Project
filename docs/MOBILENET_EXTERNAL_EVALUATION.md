# MobileNet external evaluation

Open `notebooks/mobilenet_external_evaluation.ipynb` with the existing **cvdl**
kernel. It evaluates the original `fasterrcnn_mobile` control on Friend 1 and
Friend 2's manually reviewed ChimpBehave annotations. All expensive switches
default to false. No training, optimizer, downloads or package installations
are included.

The selected control is
`notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/best.pt`:
epoch **20**, SHA256
`17853bd501c45ffeb950f01ca2bd3bd43efc6f0b7156ab34165e38942b9b876d`.
The original parent folder contains an earlier epoch-12 selection. The completed
continuation stopped at epoch 25. Its selected development pool contains only
ChimpACT and PanAf; ChimpBehave video IDs, video hashes and recording components
must be disjoint from that actual pool.

## Reviewed scope

The user confirmed on 21 November 2026 that every visible chimp was checked in
the intended evaluation frames. The run identity records that confirmation;
legacy JSON approvals, the master dataset and original split assignments are
not changed.

- Friend 1 defaults to frames containing a saved correction, addition or coverage
  edit. Original focal boxes and saved approved corrections are combined through
  the existing native adapter. Untouched frames elsewhere in a clip are excluded.
  Alternative declared scopes are legacy explicitly approved frames or complete
  reviewed clips; either scope change gets a different experiment identity.
- Friend 2's 20 repeated batch entries are deduplicated into 40 clips. Submitted
  annotation results, percentage-to-pixel conversion, delivery-specific one-based
  frame mapping and enabled/disabled linear interpolation reuse the existing
  `chimpbehave_review.py` adapter. Missing action/track labels do not block detection.
- All occurrences of repeated `(parent recording, parent frame)` endpoints are
  excluded before inference. Their complete exclusion list is saved. No choice
  between annotations depends on predictions or accuracy.

At stride 1 with the edited-frame scope, the current submissions select **46,604
frames** after excluding six occurrences of three repeated parent-frame positions:
3,168 Friend 1 frames and 43,436 Friend 2 frames. The notebook recomputes its counts
from the actual inputs. Adjacent video frames remain correlated.

## Run

1. Run sections 1–4. Check the frozen control, scope, counts, output path and GPU.
2. Enable `RUN_SMOKE_TEST`; run section 6 to check two native prediction/loss
   forwards and complete model-state preservation.
3. Enable `RUN_IMAGE_EXPORT`; run section 5 until complete. JPEG95 matches the
   original export recipe. This may consume several GB for the full set.
4. Enable `RUN_EXTERNAL_INFERENCE`; run section 7 until complete.
5. Optionally enable the fixed training-frame inference sample in section 8.
6. Enable `BUILD_REPORTS`; run section 9. It rescores only validation predictions
   matching the selected control, and refuses incomplete external coverage.
7. Optionally run section 10's fresh no-update loss measurements and section 11's
   cached-prediction viewer. Turn costly switches off when reopening.

`MAX_NEW_EXPORT_VIDEOS`, `MAX_NEW_PREDICTION_SHARDS` and `MAX_NEW_LOSS_BATCHES`
limit a session without changing the declared population. Rerun to resume.
Use one active kernel per output folder. Scope, stride, threshold, code, device,
runtime and diagnostic changes create a distinct fingerprint.

## Outputs and interpretation

Section **8A** adds a small recording-balanced confirmation of the train/validation
gap. Run sections 1–3 and then its cell: it samples 512 frames per source per split
(2,048 total), covering all original recording components with approximately equal
frame quotas and spread-out positions. Validation predictions are reused; the
1,024 selected training frames use resumable 64-frame inference shards. No external
frames, retraining or new losses are involved. Existing run fingerprints and saved
reports are preserved. New artifacts go under `recording_gap_check/<id>/`.

Its summaries distinguish pooled sample mAP from equal-component mean AP. A cheap
bootstrap resamples complete independent components and reports an approximate
95% interval for the difference in mean component AP, not pooled AP. Background-only
components remain in pooled AP/FP counts but cannot supply a component AP. The
ChimpACT validation split has only three components, so its interval is exploratory;
this check does not match all aspects of recording difficulty or prove overfitting.
Use `RUN_RECORDING_GAP_CHECK=False` to reopen saved results without new inference.
The section is inserted by `tools/add_mobilenet_recording_gap_check.py`, which keeps
all existing notebook cells and outputs intact.

Outputs live under
`notebooks/work/mobilenet_external_evaluation_artifacts/<experiment>/runs/<id>/`.
`LATEST.json` points to the prepared run. The run contains identity/control audits,
external/development/diagnostic manifests, excluded endpoints, review counts,
per-video image hash ledgers, resumable prediction shards, reports, figures,
optional loss batches and viewer exports. Original datasets, control artifacts,
histories and shared development images are read-only inputs.

Reports use the existing COCO evaluator for mAP50:95, AP50, AP75 and AR100. AP and
precision/recall/F1 are percentages. Counts use the original greedy IoU>=0.50
matching at a confidence cutoff fixed to 0.50 before external evaluation. AP
uses the original native score floor 0.001, independent of that cutoff. Empty
frames remain in FP/frame. Pooled, reviewer and parent-recording results are
separate; reviewer differences do not measure annotation quality.

The original history contains training loss and validation AP, **not validation
loss**. Its two-panel figure labels those quantities separately. A full original
per-epoch validation-loss curve cannot be recovered from selected/latest weights.
Optional fresh losses use fixed seeded frame subsets, the same batch-2 no-flip
protocol across train/validation/external pools, native training proposals/targets,
frozen normalisation/dropout, no gradients and no optimizer. Buffers, module modes
and RNG are restored even on failure. Three sampler repetitions report a mean
and sampler-repeat SD; these are not historical losses or independent-frame
confidence intervals. Full summaries require all declared loss batches.

Lower external performance establishes a generalisation limitation; it does not
alone distinguish overfitting from domain shift. Keep the validation-selected
checkpoint and threshold frozen. If these external results guide later tuning,
reserve another untouched test portion by parent recording.

Implementation: `notebooks/video_pipeline/mobilenet_external_evaluation.py`.
Rebuild an unexecuted notebook with
`python tools/build_mobilenet_external_evaluation_notebook.py`. The builder refuses
to overwrite saved outputs. Verify scope, resume guards, metrics and loss-state
preservation with
`python -m unittest discover -s tests -p test_mobilenet_external_evaluation.py -v`.
