# Classifier v3: results

> **Reporting boundary, 29 November 2026:** original final-test tables below are **unsmoothed component results**. The app now applies within-track smoothing; the [later test notebook](../notebooks/classifier_v3_final_test_smoothed.ipynb) shows lower main-model macro-F1 despite less flicker. See Section 10. Annotated-crop results are not full predicted-track application accuracy. [Evidence guide](PROJECT_EVIDENCE.md).

The behaviour classifier trained on **chimp_merge_v3**: for each tracked chimp, one behaviour out of 16 classes, from a short video clip of that chimp. This page collects the results for the report. The notebooks named below hold the full tables. Their outputs and files are on the team Drive in `ChimpACT_release_v1/classifier_v3_phase_a/full/`.

**Chosen model: frozen PriVi + logistic regression.** Cross-validated macro-F1 **0.249** [95% interval 0.170–0.293] over the 19 train + validation recordings; **0.157 on the 4 test recordings**. It is the default in the UI. The average of PriVi and a fine-tuned VideoMAE-B scored a little higher in both (CV 0.267, test 0.181) and is offered in the UI as an option.

## 1. Data and clip design

| | |
|---|---|
| Classes | 16 ChimpACT behaviours (below). The other 7 ChimpACT behaviours (aggressing, begging, being begged from, taking object, losing object, erection, displaying) are not in v3. |
| One label per window | When a chimp has several behaviours at once, a fixed priority picks one (nursing > grooming > carrying > eating > embracing > playing > manipulating object > solitary object playing > touching > the four postures). Windows where two behaviours tie (including mutual grooming) are left out. See `docs/v3_single_label_rule.md`. |
| Clip ("window") | **16 frames over 0.8 s** around a labelled frame (−0.40 s … +0.35 s), **one square crop** for all 16 frames: the union of the chimp's boxes over the window, longest side × 1.3, resized to 224 × 224. Windows are 0.4 s apart. |
| Train + validation | 39,395 windows, 19 recordings, 663 chimp-tracks |
| Test | 7,067 windows, 4 recordings, 128 chimp-tracks; excluded from fitting but examined in several reporting stages |

Historical alignment checks reported matching frame selections across 46,978 windows and a median PriVi feature difference of 0.05%, with the same top class on 24/24 checked windows. These are compatibility checks, not end-to-end accuracy: runtime uses predicted boxes, boundary-frame repetition and now every-frame anchors.

## 2. How the models were compared

- **Cross-validation over recordings** (`classifier_v3_phase_a_cv_recordings.ipynb`): the 19 recordings are split into 4 folds, 3 times with different splits. Each model is trained on 3 folds and scored on the recordings of the 4th, so every score is on recordings the model never saw.
- **Why not the validation split:** it has only 3 recordings, and its ranking did not hold on test. PriVi was 1st on validation and 5th on test; MViT-v2-S was 5th and then 1st (`cv_vs_single_split.csv`). With cross-validation every recording is used for scoring.
- **Main metric: macro-F1**, the average F1 over the 16 behaviours, so rare behaviours count as much as common ones. Intervals are 95% bootstrap intervals over recordings. A difference is called reliable only if its whole interval is above (or below) zero.
- **Test history:** recordings stayed outside fitting but were examined in earlier single-split/fold reports before later CV/final-model reporting. They are not a pristine one-shot project holdout. Final-model and common smoothing settings were stated as fixed before their respective comparisons; do not choose new settings from these test results.

## 3. Frozen backbones (cross-validation, 19 recordings)

Each backbone's features are averaged over the clip, then a logistic regression or a small MLP is trained on them. Best head per backbone:

| Backbone | Type | Pretrained on | Best head | CV macro-F1 [95%] | GPU ms per clip (T4) |
|---|---|---|---|---|---|
| **PriVi (ViT-L)** | video transformer | primate videos | logreg | **0.249** [0.170, 0.293] | 89 |
| V-JEPA ViT-L | video transformer | general videos | logreg | 0.204 [0.146, 0.237] | 96 |
| VideoMAE-B | video transformer | Kinetics-400 | MLP | 0.201 [0.144, 0.226] | 33 |
| MViT-v2-S | video transformer | Kinetics-400 | logreg | 0.199 [0.146, 0.226] | 49 |
| X3D-M | 3D CNN | Kinetics-400 | logreg | 0.181 [0.132, 0.208] | 59 |
| DINOv2 ViT-B/14 | image transformer | images | logreg | 0.174 [0.136, 0.190] | 69 |
| R(2+1)D-18 | 3D CNN | Kinetics-400 | logreg | 0.173 [0.128, 0.193] | 12 |
| MobileNetV3-Large | 2D CNN, per frame | ImageNet | logreg | 0.148 [0.101, 0.181] | 6 |

- **PriVi is clearly ahead.** Its lead over every other backbone is reliable, except over MViT-v2-S (0.050 [−0.005, +0.100]).
- **PriVi features were useful in this protocol:** the architecture-matched PriVi/V-JEPA comparison favoured PriVi by +0.045 [+0.012, +0.072]. This supports its use here without isolating every difference in upstream pretraining.
- **Logistic regression is enough:** the MLP is never reliably better, and it is reliably worse for MViT-v2-S and R(2+1)D-18 (`cv_mlp_vs_logreg.csv`).

## 4. Fine-tuning vs frozen (`classifier_v3_phase_a2_finetune_*`)

The whole network is trained end to end on our clips: 8 epochs of 8,000 windows, one model per held-out fold (partition 1). Compared on the same held-out windows, paired over recordings:

| | Fine-tuned | Frozen same backbone | Frozen PriVi + logreg |
|---|---|---|---|
| VideoMAE-B (4 folds, 19 recordings) | 0.240 | 0.193 → fine-tuned **+0.047** [+0.021, +0.080] | 0.255 → fine-tuned −0.015 [−0.043, +0.029] |
| MViT-v2-S (fold 1, 7 recordings) | 0.151 | 0.143 → +0.009 [−0.040, +0.046] | 0.152 → −0.001 [−0.026, +0.026] |

(Frozen PriVi scores 0.255 here because this uses partition 1 only; 0.249 is the average over the 3 partitions.)

- **Fine-tuning helps VideoMAE-B over its own frozen features,** but it **does not beat frozen PriVi**, at 2–3 GPU hours per fold.
- **The two get different behaviours right.** Fine-tuned VideoMAE-B is better on eating, touching and solitary object playing; frozen PriVi is better on sleeping, nursing and embracing.

**Combination** (average of the two models' probabilities, fixed in advance): 0.267, vs PriVi +0.012 [−0.008, +0.040]. That is **not reliably better**, so PriVi stays the default and the combination is offered in the UI as an option.

## 5. Temporal-head implementation and missing evaluation evidence

`classifier_v3_temporal_heads.ipynb` implements an ordered-versus-shuffled temporal CNN comparison on PriVi features. In this checkout its five code cells have no execution counts or saved outputs. The previous narrative quoted numeric CNN results without a directly inspectable run table here. Those numbers are not retained as verified project findings; recover the run outputs/provenance before reporting them.

The implementation is an experiment capability, not proof of a completed negative result. Current time-averaged features do not establish that frame order or motion is irrelevant.

## 6. Per behaviour

F1 per behaviour on held-out recordings (partition 1), sorted by number of training windows:

| Behaviour | Train + val windows | Frozen PriVi + logreg | Fine-tuned VideoMAE-B | Combination |
|---|---|---|---|---|
| resting | 11,560 | 0.47 | 0.52 | 0.52 |
| solitary object playing | 5,585 | 0.14 | 0.25 | 0.22 |
| embracing | 3,156 | 0.40 | 0.20 | 0.37 |
| eating | 2,760 | 0.08 | 0.20 | 0.11 |
| playing | 2,560 | 0.18 | 0.21 | 0.18 |
| touching | 2,385 | 0.19 | 0.29 | 0.26 |
| sleeping | 2,293 | 0.39 | 0.06 | 0.33 |
| grooming | 2,196 | 0.34 | 0.31 | 0.39 |
| being groomed | 2,089 | 0.21 | 0.11 | 0.11 |
| moving | 1,599 | 0.49 | 0.50 | 0.54 |
| nursing | 908 | 0.13 | 0.03 | 0.02 |
| being nursed | 724 | 0.29 | 0.27 | 0.32 |
| climbing | 569 | 0.27 | 0.30 | 0.32 |
| manipulating object | 540 | 0.03 | 0.03 | 0.01 |
| carrying | 327 | 0.18 | 0.20 | 0.19 |
| being carried | 144 | 0.29 | 0.34 | 0.38 |

- **Easiest:** postures and whole-body behaviours (resting, moving, embracing, sleeping).
- **Hardest:** behaviours that depend on small objects or hands (manipulating object, eating) and nursing. These are hard to see in a 224 × 224 crop of the whole chimp.

## 7. Test (4 held-back recordings)

**Final models** (`classifier_v3_final_test.ipynb`): trained on all 19 recordings, the ones in the UI. 7,067 test windows, 128 chimp-tracks; intervals over chimp-tracks.

| Model | macro-F1 | Well supported | Balanced accuracy | macro AP | vs frozen PriVi [95%] |
|---|---|---|---|---|---|
| **frozen PriVi + logreg** (UI default) | **0.157** | 0.199 | 0.169 | 0.205 | |
| fine-tuned VideoMAE-B | 0.183 | 0.241 | 0.192 | 0.209 | +0.026 [−0.013, +0.065] |
| combination (PriVi + fine-tuned VideoMAE-B) | 0.181 | 0.240 | 0.186 | 0.236 | **+0.024 [+0.000, +0.049]** |
| frozen V-JEPA ViT-L + logreg | 0.170 | 0.199 | 0.168 | 0.201 | +0.013 [−0.021, +0.041] |
| frozen MViT-v2-S + logreg | 0.162 | 0.193 | 0.187 | 0.167 | +0.005 [−0.028, +0.037] |
| frozen DINOv2 ViT-B/14 + logreg | 0.139 | 0.172 | 0.161 | 0.145 | −0.018 [−0.053, +0.016] |
| frozen VideoMAE-B + logreg | 0.131 | 0.174 | 0.141 | 0.155 | −0.025 [−0.057, +0.004] |
| frozen X3D-M + logreg | 0.125 | 0.169 | 0.177 | 0.164 | −0.032 [−0.071, +0.007] |
| frozen R(2+1)D-18 + logreg | 0.120 | 0.153 | 0.178 | 0.142 | −0.037 [−0.070, −0.004] |
| frozen MobileNetV3-Large + logreg | 0.119 | 0.185 | 0.133 | 0.149 | −0.038 [−0.080, +0.008] |

- **Every model scores lower on test** (0.12–0.18) than in cross-validation (0.15–0.25). This supports substantial recording dependence; intrinsic difficulty versus other distribution/selection effects was not isolated.
- **The unsmoothed combination has a small positive test estimate under the track bootstrap** (unrounded interval [+0.0004, +0.049]), while its CV interval includes zero: +0.012 [−0.008, +0.040]. Four test recordings and the different resampling units limit a general superiority claim; this does not establish a universal ensemble advantage or apply to the smoothed application.
- **The fine-tuned VideoMAE-B trained on all 19 recordings** scores 0.183, much better than its 4 fold models averaged (0.138), and level with or above frozen PriVi (interval includes zero).
- **Per behaviour, test differs from cross-validation.** Grooming, being groomed, embracing and playing fall to 0.01–0.02 for PriVi on test (0.34, 0.21, 0.40 and 0.18 in cross-validation), and stay at 0.14 or below for every model. Moving (0.62), resting (0.47), solitary object playing (0.33) and touching (0.26) hold up. Six behaviours have too few chimp-tracks or recordings in test to score reliably (eating, nursing, being nursed, manipulating object, carrying, being carried).
- **The decision is unchanged,** as fixed before the test: frozen PriVi + logistic regression stays the default, chosen on the 19 cross-validation recordings. Fine-tuned VideoMAE-B and the combination are offered as UI options.

**Fold models** (`classifier_v3_phase_a2_finetune_test.ipynb`): each model trained on 3 of the 4 folds, then averaged. This was the first look at test, before the final models existed.

| Model | macro-F1 | Balanced accuracy | macro AP | vs frozen PriVi [95%, chimp-tracks] |
|---|---|---|---|---|
| frozen PriVi + logreg | 0.158 | 0.167 | 0.196 | |
| fine-tuned VideoMAE-B (4 models) | 0.138 | 0.136 | 0.223 | [−0.054, +0.020] |
| frozen VideoMAE-B + logreg | 0.120 | 0.131 | 0.153 | [−0.069, −0.005] |
| fine-tuned MViT-v2-S (fold 1 only) | 0.145 | 0.179 | 0.194 | [−0.052, +0.025] |
| frozen MViT-v2-S + logreg | 0.161 | 0.187 | 0.168 | [−0.032, +0.038] |

With the fold models, fine-tuning did not beat frozen PriVi on test, and frozen MViT-v2-S was level with it (within noise).

## 8. Main findings

1. **Frozen PriVi + logistic regression is the best single frozen model** (CV macro-F1 0.249; test 0.157). The architecture-matched pretraining comparison favoured its features by +0.045 in this CV protocol; this does not isolate all upstream training differences.
2. **Fine-tuning a general video model gets level with frozen PriVi, not clearly past it.** Fine-tuning VideoMAE-B improves it a lot over its own frozen features (+0.047 in CV; 0.183 vs 0.131 on test). Against frozen PriVi it is −0.015 in CV and +0.026 on test, both within noise, and it costs 2–3 GPU hours per model to train.
3. **Combination gains depend on metric and population:** the matched CV gain interval includes zero. The unsmoothed test gain over PriVi was +0.024 under a track bootstrap, while fine-tuned VideoMAE had a slightly higher macro-F1 point estimate than the combination. No universal winner is established. PriVi remains the source-configured default.
4. **The frozen-head CV did not establish an MLP advantage.** A simple logistic-regression head was retained. The separate temporal-CNN evaluation is not verified from this checkout.
5. **Temporal-head evaluation needs recovered evidence.** An unexecuted notebook is not a completed null result or proof that motion is unimportant.
6. **Evaluate on recordings, not windows.** Neighbouring windows of one recording are nearly identical, and a 3-recording validation split gave a ranking that did not hold on test. Cross-validation over recordings is what every decision here is based on.

## 9. Where things are

| What | Where |
|---|---|
| Features of the 8 backbones | `classifier_v3_phase_a_extract_features_set1/2.ipynb` → Drive `full/features/` |
| Cross-validation | `classifier_v3_phase_a_cv_recordings.ipynb` → Drive `full/cv_recordings/` |
| Fine-tuning | `classifier_v3_phase_a2_finetune_videomae_fold1–4.ipynb`, `..._mvit_v2_s_fold1.ipynb`, `..._videomae_all.ipynb`, `..._finetune_test.ipynb` → Drive `full/finetune/` |
| Temporal heads | `classifier_v3_temporal_heads.ipynb` → Drive `full/temporal_heads/` |
| Final models (all 19 recordings) | `classifier_v3_final_models.ipynb` → Drive `full/final_models/`; fine-tuned VideoMAE-B in `full/finetune/videomae_b/all/` |
| Final test | `classifier_v3_final_test.ipynb` → Drive `full/final_test/` |
| UI integration | `UI/v3_classifier.py`, `UI/models.json`; current classifier summary in the root README and operational instructions in `UI/README.md` |

## 10. Current smoothing and its trade-off

[Development smoothing](../notebooks/classifier_v3_temporal_smoothing.ipynb) used existing partition-1 out-of-fold predictions. Individually best windows differed: PriVi 12.4 s, VideoMAE 4.4 s, combination 8.4 s. The [test report](../notebooks/classifier_v3_final_test_smoothed.ipynb) used a common 8.4 s, stated as fixed before that comparison.

| Model; same 7,067 test windows | Macro-F1 none → smoothed | Switches/chimp-minute none → smoothed |
| --- | --- | --- |
| PriVi/logreg | 0.157 → 0.128 | 29.349 → 3.753 |
| Fine-tuned VideoMAE | 0.183 → 0.152 | 21.735 → 2.820 |
| Combination | 0.181 → 0.158 | 21.562 → 2.495 |

Less flicker did not transfer into higher chosen-label F1. PriVi's macro AP increased 0.205 → 0.280 while macro-F1 fell. Runtime still enables smoothing; documentation does not change it. Default smoothing averages within each track ID over approximately ±4 seconds, can bridge short gaps under that ID and uses future context. Test used annotated tracks at 0.4-second cadence; runtime uses predicted tracks and every-frame anchors. These are not end-to-end application scores. See [evidence/intervals](PROJECT_EVIDENCE.md).
