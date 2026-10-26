# Full ChimpACT session-grouped OOF report

## Population

44,668 official-training samples; 127 videos; 19 parent sessions; 23 native ChimpACT classes. The validated [44668,1024] frozen feature tensor was reused; no feature extraction or PriVi execution occurred.

All corrected targets were independently checked against raw JSON: moving=2640; truly empty samples=2; no dropped raw ID 0 or class shift.

## Fold-design decision

**4 GroupKFold folds**, selected and locked before fitting. See OOF_FOLD_DESIGN_REPORT.md for the complete 3/4/5 comparison. All attain the unavoidable zero-positive support bound; four folds uniquely has no avoidable conservative support gaps and the fewest masked sample/class pairs. No model scores were used. The earlier structural-only 5-fold files are preserved under previous_structural_design_v1/ with SHA-256 records.

| Folds | Zero-positive combos (unavoidable) | Avoidable conservative gaps | Masked sample/class pairs |
|---|---:|---:|---:|
| 3 | 11 | 4 | 372338 |
| 4 | 13 | 0 | 312676 |
| 5 | 15 | 1 | 321876 |

## Final fold composition

| Fold | Train samples / sessions | Held-out samples / sessions | Final training loss | Training seconds |
|---|---:|---:|---:|---:|
| 0 | 33316 / 14 | 11352 / 5 | 0.118766 | 12.34 |
| 1 | 33831 / 15 | 10837 / 4 | 0.125225 | 12.33 |
| 2 | 33215 / 14 | 11453 / 5 | 0.122244 | 12.38 |
| 3 | 33642 / 14 | 11026 / 5 | 0.102130 | 7.38 |

### Fold 0 session membership

Training: Azibo_ObsChimp_2015_11_26_a; Azibo_ObsChimp_2016_05_29_d; Azibo_ObsChimp_2016_08_02_c; Azibo_ObsChimp_2016_08_15_b; Azibo_ObsChimp_2017_02_27_a; Azibo_ObsChimp_2017_05_27_b; Azibo_ObsChimp_2017_06_14_c; Azibo_ObsChimp_2017_06_23_a; Azibo_ObsChimp_2017_09_04_a; Azibo_ObsChimp_2017_09_07_a; Azibo_ObsChimp_2017_09_13_b; Azibo_ObsChimp_2017_11_10; Azibo_ObsChimp_2018_06_26_a; Azibo_ObsNatascha_2018_07_16_c.

Held out: Azibo_ObsChimp_2015_11_25_d; Azibo_ObsChimp_2016_08_04_a; Azibo_ObsChimp_2016_10_07_b; Azibo_ObsChimp_2016_10_27_c; Azibo_ObsChimp_2017_06_22_c.

### Fold 1 session membership

Training: Azibo_ObsChimp_2015_11_25_d; Azibo_ObsChimp_2015_11_26_a; Azibo_ObsChimp_2016_05_29_d; Azibo_ObsChimp_2016_08_04_a; Azibo_ObsChimp_2016_08_15_b; Azibo_ObsChimp_2016_10_07_b; Azibo_ObsChimp_2016_10_27_c; Azibo_ObsChimp_2017_02_27_a; Azibo_ObsChimp_2017_05_27_b; Azibo_ObsChimp_2017_06_22_c; Azibo_ObsChimp_2017_09_04_a; Azibo_ObsChimp_2017_09_07_a; Azibo_ObsChimp_2017_11_10; Azibo_ObsChimp_2018_06_26_a; Azibo_ObsNatascha_2018_07_16_c.

Held out: Azibo_ObsChimp_2016_08_02_c; Azibo_ObsChimp_2017_06_14_c; Azibo_ObsChimp_2017_06_23_a; Azibo_ObsChimp_2017_09_13_b.

### Fold 2 session membership

Training: Azibo_ObsChimp_2015_11_25_d; Azibo_ObsChimp_2016_08_02_c; Azibo_ObsChimp_2016_08_04_a; Azibo_ObsChimp_2016_10_07_b; Azibo_ObsChimp_2016_10_27_c; Azibo_ObsChimp_2017_02_27_a; Azibo_ObsChimp_2017_05_27_b; Azibo_ObsChimp_2017_06_14_c; Azibo_ObsChimp_2017_06_22_c; Azibo_ObsChimp_2017_06_23_a; Azibo_ObsChimp_2017_09_04_a; Azibo_ObsChimp_2017_09_13_b; Azibo_ObsChimp_2018_06_26_a; Azibo_ObsNatascha_2018_07_16_c.

Held out: Azibo_ObsChimp_2015_11_26_a; Azibo_ObsChimp_2016_05_29_d; Azibo_ObsChimp_2016_08_15_b; Azibo_ObsChimp_2017_09_07_a; Azibo_ObsChimp_2017_11_10.

### Fold 3 session membership

Training: Azibo_ObsChimp_2015_11_25_d; Azibo_ObsChimp_2015_11_26_a; Azibo_ObsChimp_2016_05_29_d; Azibo_ObsChimp_2016_08_02_c; Azibo_ObsChimp_2016_08_04_a; Azibo_ObsChimp_2016_08_15_b; Azibo_ObsChimp_2016_10_07_b; Azibo_ObsChimp_2016_10_27_c; Azibo_ObsChimp_2017_06_14_c; Azibo_ObsChimp_2017_06_22_c; Azibo_ObsChimp_2017_06_23_a; Azibo_ObsChimp_2017_09_07_a; Azibo_ObsChimp_2017_09_13_b; Azibo_ObsChimp_2017_11_10.

Held out: Azibo_ObsChimp_2017_02_27_a; Azibo_ObsChimp_2017_05_27_b; Azibo_ObsChimp_2017_09_04_a; Azibo_ObsChimp_2018_06_26_a; Azibo_ObsNatascha_2018_07_16_c.

## Rare-class support

Begging and erection have no positive official-training examples. Aggressing, being begged from, taking object, losing object and displaying each occur in exactly one training session; their all-positive-session holdouts are inevitably unsupported.

Zero-positive class/fold combinations: **13**. Conservatively masked combinations (zero/one/two positive sessions): **28**. Masked sample/class entries: 312,676. All 23 probability columns remain.

The conservative oof_class_supported_mask.npy is true only for >=3 positive training sessions and some negative examples. oof_class_has_training_examples_mask.npy separately distinguishes nonzero positive/negative example support. The stricter mask is intentional and differs from the pilot's less restrictive has-examples mask.

- Fold 0: NO_POSITIVE_TRAINING_SUPPORT = begging, erection; ONE_POSITIVE_SESSION = aggressing, being begged from, taking object, losing object, displaying; TWO_POSITIVE_SESSIONS = none.
- Fold 1: NO_POSITIVE_TRAINING_SUPPORT = aggressing, begging, taking object, losing object, erection; ONE_POSITIVE_SESSION = being begged from, displaying; TWO_POSITIVE_SESSIONS = none.
- Fold 2: NO_POSITIVE_TRAINING_SUPPORT = begging, erection; ONE_POSITIVE_SESSION = aggressing, being begged from, taking object, losing object, displaying; TWO_POSITIVE_SESSIONS = none.
- Fold 3: NO_POSITIVE_TRAINING_SUPPORT = begging, being begged from, erection, displaying; ONE_POSITIVE_SESSION = aggressing, taking object, losing object; TWO_POSITIVE_SESSIONS = none.

## Training

Fresh LayerNorm(1024) -> Linear(1024,23), 25,623 parameters per fold. No old or pilot head initialization. 20 fixed epochs; AdamW lr=3e-4, weight_decay=1e-3; batch=256; BCEWithLogitsLoss. Outer-training-only pos_weight=min(50, negatives/positives), neutral 1 for zero positives. Seeds 42+fold. FP32 heads on CUDA; deterministic algorithms; TF32 disabled. Held-out data only used after fitting for predictions/diagnostics. No early stopping, thresholding, calibration or hyperparameter/model selection.

Head fitting total 44.42 seconds; whole training/verification stage including source hashing 108.34 seconds.

## Basic diagnostics

| Fold | Probability min | Probability max | Probability mean |
|---|---:|---:|---:|
| 0 | 1.137857e-11 | 0.9998017 | 0.085618258 |
| 1 | 5.6830465e-12 | 0.99998987 | 0.072299421 |
| 2 | 1.8572129e-09 | 0.99991357 | 0.068871252 |
| 3 | 9.752239e-10 | 0.99995756 | 0.091337919 |

Per-class mean predicted probability, outer-train and held-out label prevalence, and support status are recorded for every fold/class in fold_probability_diagnostics.csv. These are pipeline checks, not final project performance or selection scores.

## OOF integrity

| Check | Result |
|---|---|
| Matrix | [44668, 23] |
| Missing / duplicate predictions | 0 / 0 |
| Session leakage violations | 0 |
| NaN/Inf / values outside [0,1] | 0 / 0 |
| Population / targets / features / predictions | 44,668 each, exact ordered unique IDs |
| Class order | verified all 23; 0=moving, 22=displaying |
| CSV / NPY / fold predictions / masks | aligned; exact round trips |
| Saved-head reload | all 4 heads independently reloaded; atol=1e-07, rtol=1e-06 |

- Fold 0 replay: max absolute difference=0.0; bitwise identical=True.
- Fold 1 replay: max absolute difference=0.0; bitwise identical=True.
- Fold 2 replay: max absolute difference=0.0; bitwise identical=True.
- Fold 3 replay: max absolute difference=0.0; bitwise identical=True.

Source integrity: **33,550 protected SHA-256 checks passed**. Includes raw videos/JSON, original artifacts/audits/pilot and all existing feature extraction files. Only the eight explicitly superseded structural outputs were replaced after byte-for-byte archival; source and feature files were not modified.

Checkpoints/configs contain exact ordered train/heldout IDs, session lists, settings, loss weights and class/feature/target/fold fingerprints. Run/environment and output fingerprints are in head_oof_provenance.json. Hard gates and mask policy are in CLEANLAB_READINESS.json.

## Limitations

1. OOF guarantees separation at the supervised-head parent-session level, not biological identity or all pretraining stages.
2. PriVi remains a fixed pretrained feature extractor; existing embeddings include documented historical FP32/FP16 provenance.
3. PriVi pretraining provenance does not establish complete ChimpACT session exclusion from encoder training.
4. Rare/unsupported classes cannot support strong automatic label-error conclusions; masks must accompany any downstream review.
5. Weighted-BCE independent sigmoids are not guaranteed calibrated posterior probabilities; no calibration was performed. Any later calibration must itself be leakage-safe.
6. Official validation/test remain untouched and were not used for fitting, model selection or calibration. Split-file video names were read only to check training membership.
7. Readiness means OOF artifact integrity passed, not proof every class is learnable or that Cleanlab will identify true annotation errors.

## Final verdict

READY FOR CLEANLAB

STOPPED. Cleanlab not installed/run; no suspicious-label ranking, relabelling, sample removal, clean_v1 or baseline retraining.
