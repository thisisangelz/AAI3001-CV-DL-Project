"""Professor-facing questions grounded in saved project evidence."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/detector_presentation'
RANK='notebooks/work/mobilenet_experiment_rankingloss_artifacts/ranking_seed42_v1/runs/8d5fedbadbdcd1ae/reports/ranking_pipeline_audit/3cd4f3993d6172ea'
BUDGET='notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/runs/51632351877d7e70/reports'
EXT='notebooks/work/mobilenet_external_evaluation_artifacts/control_epoch20_reviewed_v1/runs/ee1710cbcf7ce1f1'
AUG='notebooks/work2/aug_compare/9bb01cde4d41'
ITEMS=[]
def add(q,title,answer,rows,explain,caveat,sources,main,**extra):
 ITEMS.append(dict(q=q,title=title,answer=answer,rows=rows,explain=explain,caveat=caveat,sources=sources,main=main,**extra))

add(1,'What does the detector actually predict?',
 'Chimp locations and confidence scores. Identity tracking and behaviour classification are separate stages.',
 [['Stage','Output / responsibility'],['Detector','Chimp boxes and chimp-versus-background scores'],['Tracker','Anonymous within-video associations between detections'],['Behaviour classifier','Behaviour labels from the selected visual / temporal input'],['Not established here','Biological identity recognition or final behaviour accuracy']],
 'MobileNetV3-Large is the backbone inside Faster R-CNN. A better detection score does not by itself prove a better behaviour prediction.',
 'Detector architecture and task scope, not a new end-to-end accuracy result.',
 ['notebooks/video_pipeline/mobilenet_sampling_experiment.py','notebooks/detector_model_comparison.ipynb'],[3,4,15,44])

add(2,'Why is E04 the baseline if Grounding DINO exists?',
 'Grounding DINO was earlier exploratory inference. E04 is the first supervised detector baseline in this progression.',
 [['Reference','What was actually evaluated'],['Grounding DINO exploration','Text-prompted chimp and enclosure-object discovery'],['Exploration output','Inventories across 155 videos; no saved supervised chimp AP benchmark'],['E04 supervised baseline','Recall 56.10%, precision 48.81% on 372 validation frames'],['Later MobileNet control','46.11% equal-source AP50:95 under the merged-data protocol']],
 'These are different references for different questions. The record does not show that a quantified Grounding DINO accuracy failure caused the move to E04.',
 'Grounding DINO inventory detections are occurrences, not ground-truth accuracy measurements.',
 ['notebooks/exploration/grounding_dino/grounding_dino_chimpact.ipynb','docs/detector_journey_audit/journey_records.json: E01 and E04'],[4,6,15])

add(3,'How do AP50:95, AP75 and recall differ?',
 'They answer different questions about confidence ranking, coverage and localisation. They are not interchangeable.',
 [['Metric','Interpretation'],['AP50:95','Average precision over IoU .50–.95, sweeping confidence'],['AP75','Average precision at the single IoU threshold .75'],['AP50:75','A separate earlier exploratory average over .50–.75'],['Recall50 at score .5','Matched GT at score ≥ .5 and IoU ≥ .5'],['AR100','Average recall across IoUs; at most 100 detections/image']],
 'Example from the external set: 2/2 chimps match at IoU .5, but only 1/2 at IoU .75. Coverage can therefore hide a poor crop boundary.',
 'The main deck prioritises AP50:95. Every fixed-cutoff count states its confidence and IoU rules.',
 ['notebooks/mobilenet_augmentation_comparison.ipynb','docs/detector_presentation/journey_image_evidence/final_evidence.json'],[3,18,35])

add(4,'Why use equal-source AP instead of pooled AP?',
 'Equal-source AP prevents the much larger PanAf validation set from dominating the headline comparison.',
 [['Summary','Meaning in this project'],['Validation population','ChimpACT: 1,900 frames; PanAf: 20,144 frames'],['Equal-source mean','(ChimpACT AP + PanAf AP) / 2 = 46.11% for the control'],['Pooled AP','One evaluation over all images; AP is not a frame-weighted arithmetic mean'],['Mean-recording AP gap','AP is computed per recording and averaged; the gap compares those averages']],
 'The external 28.12% is pooled AP. The train–validation gap uses recording summaries. Neither is numerically interchangeable with the 46.11% equal-source headline.',
 'Source means balance dataset importance; they do not balance every recording or guarantee deployment representativeness.',
 [AUG+'/overall_metrics.csv',EXT+'/recording_gap_check/21a6694df68454a3/gaps.csv'],[14,16,27])

add(5,'How did you reduce train–validation leakage?',
 'Known related recordings stay in indivisible components, rather than splitting neighbouring frames randomly.',
 [['Protection','Saved implementation / boundary'],['Recording components','Known parent footage, hashes and reviewed links remain together'],['Split allocation','ChimpACT components: 16 train / 3 val / 4 test'],['Split allocation','PanAf components: 121 train / 26 val / 26 test'],['Training-only processing','Selection descriptors and donor assets use training data'],['Limits','Unseen identities, sites and unknown shared events are not certified']],
 'The frozen manifest and task eligibility are part of the experiment. A frame-level random split would allow related scenes into both training and validation.',
 'Test is reserved by protocol. A final untouched-test claim still requires checking how the actual recordings were used.',
 ['data/chimp_merge_v3/PROTOCOL.md','data/chimp_merge_v3/inputs/split_manifest.json'],[11,15,16,44])

add(6,'Why not carry the old 640 checkpoint forward?',
 'The v3 split changed. The old checkpoint had already trained on part of the new validation population.',
 [['Checkpoint / comparison','Valid use'],['Old ChimpACT-only 640','Historical result on its original 1,671-frame evaluation'],['Exposure under the later split','900 of 1,900 new ChimpACT validation frames were in its training data'],['New merged-data 512 control','Fresh initialization under the frozen v3 split'],['Matched crop experiment','Compare against that new merged control, not the old 640 score']],
 'The jump from roughly 47 AP to roughly 69 AP crosses data and evaluation protocols. It is not a measured 22-point gain from merging datasets or cropping.',
 'Exposure is historical overlap under a revised split, not a claim that the original 640 evaluation was contaminated.',
 ['notebooks/chimp_rfdetr_merged_training.ipynb','docs/detector_journey_audit/journey_records.json: E09'],[9,11,14])

add(7,'Was the seven-detector comparison fair?',
 'It compares usable detector recipes on a common evaluator. It does not isolate architecture as the only variable.',
 [['Held common for comparison','Important remaining differences'],['Frozen v3 validation frames and 512 evaluation','Training recipes and selected checkpoints differ'],['Common-machine FP32 batch-1 latency','Historical training hardware and elapsed time differ'],['Same reported AP / recall definitions','RF-DETR Small retains native EMA and context crops'],['Provenance recorded per recipe','No repeated-seed architecture-only ablation']],
 'Use the table to select practical candidates. Do not attribute every AP difference solely to the backbone or compare historical training hours as a clean speed benchmark.',
 'Latency is detector-call latency, not whole-video throughput or end-to-end behaviour latency.',
 ['notebooks/detector_model_comparison.ipynb','notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/compatible_analysis_v1/78fe7681766b/comparison.csv'],[13,14])

add(8,'Why MobileNet when RF-DETR Nano was nearly as fast?',
 'MobileNet had the lowest measured detector latency. The small gap does not establish it as the best deployment choice.',
 [['Benchmark recipe','AP50:95','Median detector ms'],['MobileNet Faster R-CNN','46.11%','20.07'],['RF-DETR Nano','66.86%','24.69'],['RF-DETR Small reference','69.14%','26.09']],
 'Nano costs 4.62 ms more than MobileNet here but gains 20.75 AP points. That makes it a serious accuracy–latency candidate for an application-level comparison.',
 'Same-machine FP32 batch 1. The application has not established that saving these milliseconds outweighs missed or loose boxes.',
 ['notebooks/detector_model_comparison.ipynb','docs/detector_presentation/qna_source_snapshot.json: slide14'],[14,43,44])

add(9,'Which RF-DETR model does 69.14% describe?',
 'The context-crop benchmark reference. Do not transfer that score to an RF-DETR control checkpoint in the demo.',
 [['Saved result','Recipe / evaluation'],['68.76% source-mean AP','Merged 512 native control, original matched evaluator'],['69.04% source-mean AP','Context-crop model, original matched evaluator'],['69.14% source-mean AP','That context-crop reference under the common seven-model evaluator'],['Deployed RF-DETR control','Check its checkpoint identity and evaluate it before assigning a benchmark score']],
 'The crop recipe was carried into model reassessment, not inherited by MobileNet. MobileNet interventions restart from their own original pretrained initialization.',
 'A changed evaluator can change a reported value; it is not another training improvement.',
 ['notebooks/chimp_rfdetr_merged_training.ipynb','notebooks/detector_model_comparison.ipynb','docs/detector_journey_audit/journey_records.json: E11–E12'],[11,14,15,43])

add(10,'Does the generalisation gap prove overfitting?',
 'It establishes a substantial gap on these recordings. It does not uniquely identify the cause or prove that an intervention fixed it.',
 [['Source','Train–val gap, points','Exploratory 95% interval'],['ChimpACT','40.57','35.08 to 46.43'],['PanAf','19.45','10.04 to 29.39']],
 'The larger check sampled 512 frames per source/split with recording coverage. Recording appearance, visibility and annotation differences remain possible contributors.',
 'Intervals concern mean-recording AP gaps, conditional on this checkpoint/sample. ChimpACT has only 3 validation components.',
 [EXT+'/recording_gap_check/21a6694df68454a3/gaps.csv',EXT+'/recording_gap_check/21a6694df68454a3/report_provenance.json'],[16,19,43])

add(11,'Where is the validation-loss curve?',
 'The original run saved training loss and validation AP each epoch. It did not save validation loss each epoch.',
 [],
 'Later fixed-checkpoint loss probes are fresh measurements. They cannot reconstruct the historical 25-epoch validation-loss progression.',
 'Falling augmented training loss and plateauing validation AP are compatible with a gap, not a unique causal diagnosis.',
 [EXT+'/figures/original_training_history.png','notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/history.csv'],[15,16],
 mode='wide',images=[dict(path=ROOT/EXT/'figures/original_training_history.png',label='Original saved history; selected checkpoint marked at epoch20')])

add(12,'Is ChimpBehave still an unseen final test?',
 'It was excluded from detector training. Once inspected and used to guide development, it is no longer an untouched final assessment.',
 [['Evidence / distinction','Interpretation'],['46,604 reviewed external frames','Frozen control: 28.12% pooled AP50:95, 54.75% Recall50'],['Native ChimpBehave annotations','Focal-animal boxes are not automatically complete scene labels'],['Collaborator-reviewed exports','Both reviewers checked all visible chimps'],['Subsequent inspection','Useful development evidence; reserve other recordings for final claims']],
 'Manual completion makes full-scene evaluation meaningful. It does not make adjacent frames independent or preserve test independence after repeated result-driven decisions.',
 'Do not retrain on these exports and still call them unseen. Repeated inspection alone also changes their role in evaluation.',
 ['notebooks/mobilenet_external_evaluation.ipynb',EXT+'/external_manifest.csv','User confirmation: every visible chimp was checked'],[16,17,18,44])

add(13,'Why not just lower the confidence cutoff?',
 'It can reveal an accurate retained box, but poorer boxes remain. It cannot restore a candidate already removed by NMS.',
 [],
 'Same frozen outputs: cutoff .50 retains 2 partial boxes, best IoU .355. Cutoff .05 also reveals a box with score .062 and IoU .879.',
 'Gold dashed: GT. Magenta: existing high-score boxes. Cyan: additional box. Selected final-output example, not an AP gain.',
 ['docs/detector_presentation/loss_edit_evidence/confidence_evidence.json'],[17,19,20,21],
 mode='pair',images=[dict(path=DOC/'loss_edit_evidence/confidence_1.png',label='Confidence ≥ .50'),dict(path=DOC/'loss_edit_evidence/confidence_2.png',label='Confidence ≥ .05')])

add(14,'Why not adopt Soft-NMS immediately?',
 'It is a useful measured option on the original control, with threshold, precision and integration trade-offs still to check.',
 [['Original control, full validation','Hard NMS','Linear Soft-NMS'],['AP50:95','46.11%','47.07%'],['AP75','46.69%','49.14%'],['AR100','54.18%','60.64%'],['AP50','78.35%','77.78%']],
 'High-score recall did not improve in the saved comparison. The final augmentation checkpoint plus Soft-NMS has not been evaluated, and its runtime must be measured.',
 'The +0.97-point AP change uses unrounded values. Soft-NMS cannot improve missing candidate geometry.',
 ['notebooks/detector_box_quality_head.ipynb','docs/detector_journey_audit/journey_records.json: E14'],[21,22,44])

add(15,'Could NMS fix all of the remaining misses?',
 'No. In the mechanism sample, some targets have no accurate refined candidate for any selection method to preserve.',
 [['Control validation targets','ChimpACT','PanAf'],['No refined candidate at IoU .75','24','19'],['All accurate candidates lost at NMS','27','13'],['Final candidate below score .50','4','6'],['Hit at score .50 and IoU .75','50','29']],
 'These disjoint trace categories distinguish geometry, suppression and cutoff problems. Only the suppression branch can be addressed by changing NMS alone.',
 '64 selected validation images with enriched difficult conditions. Counts are mechanism evidence, not population frequencies.',
 [RANK+'/failure_breakdown.csv','notebooks/video_pipeline/mobilenet_ranking_pipeline_audit.py'],[19,25,26])

add(16,'Can IoU classification targets weaken positives?',
 'Yes. A foreground box with a low IoU target can be pushed toward a lower chimp probability even though it is labelled as foreground.',
 [['Illustrative two-class example','Hard CE target','Quality target'],['Chimp probability p','0.70','0.70'],['Target','y = 1.00','q = 0.20'],['Logit-margin derivative p − target','−0.30: raises score','+0.50: lowers score'],['Actual run AP50:95','46.11% control','45.93% quality CE']],
 'This is a mechanism illustration, not a measured causal attribution. The next experiment preserved hard CE and added a separate ranking penalty.',
 'The example gradient is derived from the implemented binary softmax CE. Geometry and q are detached.',
 ['notebooks/video_pipeline/mobilenet_boxquality.py: quality_ce_loss and assigned_quality','notebooks/mobilenet_boxquality.ipynb'],[23,24])

add(17,'Was the ranking penalty inactive?',
 'The saved fresh probe found a nonzero auxiliary gradient. Activity alone does not show adequate coverage or improved inference ordering.',
 [['Fresh ranking probe','Observed result'],['Paired-image batches','8 batches, 2 images each'],['Nonzero auxiliary head gradient','6 of 8 batches'],['Median auxiliary/native head gradient','13.1% among nonzero batches'],['Final AP change','About +0.06 points']],
 'The probe rules out a zero signal in those tested batches. It does not reconstruct past sampled RoIs or establish that the weight and pair rules were sufficient.',
 'No optimizer update was applied by the diagnostic. The norm ratio concerns the classification head, not the entire model.',
 [RANK+'/gradient_probe/c5a8700b9f21d294/batches.csv',RANK+'/probe_summary.csv'],[24,25])

add(18,'Which harmful competitors could ranking exclude?',
 'The auxiliary term only covers sampled same-animal foreground pairs that pass assignment, quality and overlap gates.',
 [['Gate','Potentially excluded competitor'],['RPN-origin sampled foregrounds','Appended GT, background-like proposals or unsampled candidates'],['Same assigned animal; refined assignment agrees','Cross-animal conflicts or changed assignments'],['Tight quality ≥ .75; both ≥ .50; gap ≥ .10','Poor-quality or small quality-gap pairs'],['Mutual box IoU > native NMS threshold','Pairs outside the intended suppression relationship']],
 'In the ranking validation trace, only 20/42 NMS-lost targets had a pair compatible with these hypothetical geometry/assignment rules. Actual past sampling remains unknown.',
 'Inference-pair scope is a diagnostic proxy, not historical training eligibility. Native CE still supervises all native sampled RoIs.',
 [RANK+'/loss_scope_summary.csv','notebooks/video_pipeline/mobilenet_ranking_pipeline_audit.py: pair_scope','notebooks/video_pipeline/mobilenet_ranking_experiment.py: promotion_loss'],[24,25,26])

add(19,'Did ranking learn on train but fail on validation?',
 'That explanation is not supported by the ordering audit. Training-image inference ordering also failed to improve consistently.',
 [['Shared comparable targets','Count','Control correct order','Ranking correct order'],['Train / ChimpACT','64','71.88%','67.19%'],['Train / PanAf','43','60.47%','55.81%'],['Validation / ChimpACT','75','36.00%','34.67%'],['Validation / PanAf','38','52.63%','55.26%']],
 'A measurable training-mode auxiliary gradient and correct inference ordering are different outcomes. This result argues for checking coverage and geometry before another broad weight sweep.',
 '64 train and 64 validation images plus illustrations. Counts are shared comparable targets, not numbers of independent images.',
 [RANK+'/presentation_notes.json',RANK+'/probe_summary.csv','docs/detector_presentation/qna_source_snapshot.json: slide25'],[24,25,26])

add(20,'Why is ChimpACT harder than PanAf here?',
 'Scene mixtures and recording support differ substantially. The evidence does not isolate one unique cause of the AP gap.',
 [['Validation property','ChimpACT','PanAf'],['Control AP50:95','38.55%','53.66%'],['Frames','1,900','20,144'],['Recording components','3','26'],['Frames with GT rectangle overlap','56.9%','5.5%']],
 'ChimpACT is more deployment-relevant, so its source-specific result matters. Label density also differs: roughly one labelled frame in ten versus dense frame labels in PanAf.',
 'Rectangle overlap and brightness are proxies. Neither certifies physical occlusion, target visibility or a causal explanation.',
 [AUG+'/overall_metrics.csv',AUG+'/recording_metrics.csv',AUG+'/condition_metrics.csv','docs/detector_journey_audit/journey_records.json: E08 and E20'],[16,27,29,31])

add(21,'How did the original and budget samplers differ?',
 'Budget selection reduced updates while retaining approximate source and recording exposure. It did not simply discard long videos.',
 [['Sampler','Exposure / selection rule'],['Original control','Equal expected source exposure; frame sampling with replacement'],['Consequence','Within a source, recordings with more eligible frames receive more expected draws'],['Reduced random','Proportional source/recording/condition quotas; without replacement'],['Reduced informed','Same quotas; refreshed distinct groups, random representatives and exploration']],
 'The earlier recording-balanced experiment asked a different question: equalising recording exposure. The budget experiment aimed to reduce repetition while preserving exposure proportions.',
 'Frame counts are not independent observations. Different label densities make raw video length a poor exposure unit.',
 ['notebooks/video_pipeline/mobilenet_budget_experiment.py','notebooks/mobilenet_experiment_budget.ipynb','notebooks/mobilenet_training_redundancy_inventory.ipynb'],[15,28,29])

add(22,'Did the budget simply leave out important videos?',
 'Wholesale recording exclusion is not supported: all training recordings were seen, and only two ChimpACT frame IDs remained unseen in the informed run.',
 [['Exposure over 25 epochs','Full control','Reduced random','Reduced informed'],['ChimpACT components seen','16 / 16','16 / 16','16 / 16'],['PanAf components seen','121 / 121','121 / 121','121 / 121'],['ChimpACT frame IDs unseen','0','0','2'],['PanAf frame IDs unseen','0','0','0']],
 'The important change was fewer presentations per frame and fewer optimizer updates, with different repetition patterns. Seeing a frame once is not equivalent to equal optimisation exposure.',
 'Exposure counts describe coverage, not the training value of each selected frame.',
 [BUDGET+'/completed_budget_analysis/3cbde4459ef7a6fb/exposure_summary.csv'],[28,29,30])

add(23,'Why did informed training take almost as long?',
 'The update reduction was real. A broad execution slowdown, not the selection calculation, erased a clean time-saving comparison.',
 [['Recorded experiment work','Optimizer updates','Train + validation hours'],['Historical full control','23,850','8.60'],['Reduced random','17,875','4.22'],['Reduced informed','17,875','8.48']],
 'Selection cost 9.54 seconds over 25 epochs. A 4.8–4.9× slowdown affected training, validation and CPU scoring; current probes have similar seconds/update.',
 'Recorded work excludes some overhead. The past trigger was not logged; battery, throttling or background load are not proven causes.',
 [BUDGET+'/timing_diagnosis/b97e259785dd83c7/conclusions.json',BUDGET+'/completed_budget_analysis/3cbde4459ef7a6fb/actual_runtime.csv'],[29,30,43])

add(24,'Does 25 epochs mean equal optimisation?',
 'No. The reduced-budget arms had fewer updates per epoch and reached the epoch-based learning-rate change after fewer updates.',
 [['Quantity','Full control','Each reduced arm'],['Epochs completed','25','25'],['Image presentations per epoch','15,264','11,440'],['Updates per epoch','954','715'],['Total updates','23,850','17,875']],
 'Informed versus random is the matched selection test. The residual deficit versus full training couples fewer updates, changed repetition and the epoch-based schedule.',
 'Do not attribute the full-control deficit solely to frame choice, or call the methods statistically equivalent from one seed.',
 ['notebooks/video_pipeline/mobilenet_budget_experiment.py',BUDGET+'/completed_budget_analysis/3cbde4459ef7a6fb/interpretation.json'],[15,29,30])

add(25,'Is zoo-specific augmentation a form of cheating?',
 'Matching the intended task is legitimate. Leakage depends on where assets and decisions come from and how the final evaluation is protected.',
 [['Choice','Project rule'],['Zoo-relevant obstruction / lighting / overlap','Motivated by the intended deployment and observed development failures'],['Donor images and cutouts','Training-only assets; 8 approved cutouts for the paste arm'],['Choosing parameters or checkpoints','Development/validation decisions, recorded as such'],['Final performance claim','Freeze the configuration and assess untouched recordings']],
 'The same augmented model must also be checked on ordinary scenes and both sources. A domain-targeted method can still over-specialise or introduce regressions.',
 'Previously inspected external results are development evidence even when those images were never used for gradient updates.',
 ['notebooks/mobilenet_augmentation.ipynb','notebooks/video_pipeline/mobilenet_augmentation.py','notebooks/mobilenet_augmentation_comparison.ipynb'],[16,31,35,44])

add(26,'Were the augmentations strong enough?',
 'Actual application was verified, but no strength ablation established the best severity. Safety checks can make examples milder than real failures.',
 [],
 'Applied draws: obstruction 23.7%, lighting 30.0%, chimp paste 14.8%. This obstruction preview covers only 5.6% of the target box.',
 'Training-code preview. Box coverage is not visible-body occlusion. Mildness is a plausible transfer limit, not a proven cause of the result.',
 ['docs/detector_presentation/review_assets/evidence.json','notebooks/video_pipeline/mobilenet_augmentation.py','notebooks/mobilenet_augmentation_comparison.ipynb'],[31,32,33,34],
 mode='pair',images=[dict(path=DOC/'review_assets/obstruction_preview_0.png',label='Original training view'),dict(path=DOC/'review_assets/obstruction_preview_1.png',label='Obstruction transform')])

add(27,'Are the real difficult cases cleanly isolated?',
 'Not always. Visual review identifies genuine difficulties, but many frames contain mixed conditions and cannot isolate a single cause.',
 [],
 'The panels keep native GT and evaluate affected targets using a common matcher. Their difficulty labels are assistant visual reviews, not new expert occlusion annotations.',
 'Orange: focus GT. Dashed/green boxes: control outputs. These are selected mixed-condition examples, not one-factor experiments.',
 ['docs/detector_presentation/review_assets/evidence.json','notebooks/work2/aug_test/aba6c64a63/requested_table.csv','notebooks/mobilenet_augmentation_comparison.ipynb'],[27,36,39,41],
 mode='pair',images=[dict(path=DOC/'review_assets/R007_real_original_control.png',label='Post obstruction plus edge truncation'),dict(path=DOC/'review_assets/R026_real_original_control.png',label='Animal overlap plus foreground log')])

add(28,'Why was synthetic overlap AP much higher?',
 'Most extra detections were familiar pasted donors. That is not equivalent to recovering genuinely overlapping original animals.',
 [['Control → overlap model','Observed synthetic / real result'],['Original-host detections','31/39 → 35/39'],['Pasted-donor detections','2/39 → 33/39'],['Synthetic whole-frame AP50:95','28.35% → 53.19%'],['Real overlap tight recall at IoU .75','4/31 → 4/31']],
 'Donors account for 31 of 35 net additional correct detections. Report donor recovery separately from real-host transfer and tighter localisation.',
 'The count decomposition is not an AP decomposition. The fixed synthetic test reuses the training donor bank.',
 ['notebooks/work2/aug_test/aba6c64a63/requested_table.csv','notebooks/mobilenet_augmentation_comparison.ipynb: sections15–18'],[34,36,37])

add(29,'Did augmentation help deployment-relevant ChimpACT?',
 'Overlap plus appearance improved ChimpACT AP in this run, while lighting and obstruction did not. The overall mean hides source trade-offs.',
 [['AP50:95 change, points','ChimpACT','PanAf','Equal-source mean'],['Obstruction','−0.47','−0.51','−0.49'],['Lighting','−0.36','+0.43','+0.03'],['Overlap + appearance','+0.58','−0.43','+0.07']],
 'The lighting model gained 2.42 AP points on the dim PanAf proxy but lost 1.41 on bright PanAf. No ChimpACT frames were in the dim bin.',
 'One trained run per arm. Deltas use unrounded AP. Brightness and rectangle overlap remain proxy conditions.',
 [AUG+'/overall_metrics.csv',AUG+'/lighting_proxy_metrics.csv'],[27,35,36,43])

add(30,'Did targeted gains preserve ordinary scenes?',
 'They did not guarantee it. On this relatively ordinary frame, obstruction finds 3/4 chimps instead of the control’s 4/4.',
 [['This validation frame','Control','Obstruction'],['Hits at IoU .50','4 / 4','3 / 4'],['Hits at IoU .75','2 / 4','1 / 4']],
 'The focus target G2 is lost. Full-frame tight matches at IoU .75 also fall from 2/4 to 1/4. Retain ordinary-scene safeguards alongside targeted gains.',
 'Same focus crop from the annotated frame. Cyan: GT. Green: match. Score .50; control epoch20 versus obstruction epoch17.',
 ['docs/detector_presentation/qna_assets/main_42_picture_1.png','docs/detector_presentation/qna_source_snapshot.json: slide42'],[35,36,42],
 mode='pair',images=[dict(path=DOC/'qna_assets/main_42_picture_1.png',label='Control: G2 remains detected',crop=[850,180,1120,430]),dict(path=DOC/'qna_assets/main_42_picture_1.png',label='Obstruction: G2 is missed',crop=[1503,180,1773,430])])

add(31,'How reliable are differences of a few hundredths?',
 'They are descriptive results from individual runs. They do not establish a repeatable overall winner or statistical equivalence.',
 [['Evidence available','Limit on the claim'],['One trained run per augmentation arm','Training-seed variability is not estimated'],['22,044 validation frames','Adjacent frames do not create 22,044 independent trials'],['3 ChimpACT / 26 PanAf components','Recording-level support is uneven'],['Real-case panels from 7 components each','Small selected diagnostic sets, not independent final tests']],
 'Recording-aware uncertainty and repeated training seeds answer different questions. A confidence interval for a train–val gap cannot certify a +0.07-point augmentation gain.',
 'The appendix reports existing evidence. It does not invent an augmentation-effect significance test or independent replications.',
 [AUG+'/recording_metrics.csv',EXT+'/recording_gap_check/21a6694df68454a3/gaps.csv','notebooks/work2/aug_test/aba6c64a63/requested_table.csv'],[16,30,35,36,43])

add(32,'Did better detection improve behaviour prediction?',
 'The current detector experiments do not establish the final behaviour benefit. That needs a matched end-to-end assessment.',
 [['Measured evidence','What it does / does not show'],['E04: GT versus detector boxes','Early tracking coverage 100% versus 56.10%'],['RF-DETR + ByteTrack pilot','HOTA 52.49% under the pilot protocol'],['Detector AP / tighter boxes','Measures localisation and confidence ranking'],['Final behaviour performance','Requires the same tracker, crop policy and behaviour model']],
 'Detector errors can change crop content and track continuity. Their effect on the deployed behaviour predictions must be measured rather than inferred from AP alone.',
 'Early custom tracking coverage, later HOTA and classifier accuracy are different metrics and populations.',
 ['docs/detector_journey_audit/journey_records.json: E04–E05','notebooks/detector_model_comparison.ipynb'],[4,6,18,44])

add(33,'Is the deployed augmentation model the winner?',
 'Its presence in the demo does not establish a reliable overall advantage. Treat it as a supported experiment option with measured trade-offs.',
 [['Selected MobileNet model','AP50:95 value / change','Interpretation'],['Original control','46.11%','Reference for the intervention'],['Overlap + appearance','46.18%','About +0.07 points overall'],['Source-specific change','Chi +0.58 / Pan −0.43 points','Potential task-relevant trade-off; one run']],
 'The inference architecture is unchanged by training-only augmentation. Its actual deployment runtime and end-to-end behaviour should still be checked on the served checkpoint.',
 'Do not borrow the control’s measured latency or the RF-DETR context-crop score as a new deployment benchmark.',
 [AUG+'/overall_metrics.csv','User-reported demo model: MobileNet overlap + appearance'],[14,31,35,43,44])

add(34,'What can be tested without another full training run?',
 'Compare frozen deployment candidates and test post-processing first. The Soft-NMS-plus-augmentation combination is still unmeasured.',
 [['Next check','Why it follows'],['Same tracker and crop policy','Resolve accuracy versus application runtime using actual checkpoints'],['Soft-NMS with final MobileNet weights','Test whether the original-control benefit transfers'],['Predeclared validation operating points','Check recall, false positives and tighter boxes together'],['Then freeze and evaluate reserved footage','Separate development choices from the final claim']],
 'If accurate candidates are missing, score changes cannot create them. Further training should target that diagnosed geometry problem instead of an undirected loss sweep.',
 'These are proposed checks, not reported extra gains. Soft-NMS gains from different checkpoints are not additive by assumption.',
 ['notebooks/detector_box_quality_head.ipynb','notebooks/mobilenet_experiment_rankingloss.ipynb','docs/detector_presentation/qna_source_snapshot.json: slide44'],[19,21,25,44])

add(35,'What was your contribution beyond model selection?',
 'I built and evaluated project-specific training interventions, diagnostics and a reproducible comparison workflow.',
 [['Contribution','Concrete output'],['Evaluation and data provenance','Matched populations, source metrics, recording splits and exposure checks'],['Pipeline diagnosis','Parity-checked proposal/refinement/NMS traces and annotated cases'],['Training experiments','Quality targets, promotion ranking and refreshed budget selection'],['Shared augmentation study','Portable notebook/assets, overlap run and four-model real/synthetic evaluation']],
 'Friends supplied manual external reviews and ran obstruction and lighting training. The contribution is the implemented and evidenced process, including informative negative results.',
 'Known methods were adapted to the project. These experiments do not establish a new state-of-the-art algorithm.',
 ['docs/detector_journey_audit/journey_records.json','notebooks/video_pipeline/mobilenet_ranking_experiment.py','notebooks/video_pipeline/mobilenet_budget_experiment.py','notebooks/mobilenet_augmentation_comparison.ipynb'],[1,2,24,29,31,43])

add(36,'Can training resume safely after an interruption?',
 'Yes, from the last durable optimizer boundary. Interrupted work after that boundary may need replaying.',
 [['Saved / controlled state','Purpose'],['Model, optimizer and scheduler','Resume the actual training state'],['RNG state and draw cursor','Reproduce the selected draw sequence and progress'],['Pending epoch / validation shards','Continue interrupted validation without restarting all shards'],['Run identity checks','Reject incompatible settings or foreign recovery checkpoints']],
 'The augmentation engine checkpoints periodically (default 25 updates). A KeyboardInterrupt does not save partial gradients or half-updated BatchNorm buffers as valid state.',
 'Recovery means last committed progress, not a guarantee that every instant of work survives a crash.',
 ['notebooks/video_pipeline/mobilenet_augmentation.py: train, _recovery and RUNTIME','notebooks/video_pipeline/mobilenet_sampling_experiment.py'],[13,15,29,31])

assert [d['q'] for d in ITEMS]==list(range(1,37))
GROUPS=[
 dict(title='Task, metrics and split validity',lo=1,hi=6,description='What the baseline measures; averages; leakage and old checkpoint exposure.'),
 dict(title='Model choice and generalisation',lo=7,hi=12,description='Comparison fairness; the speed trade-off; the gap and external evaluation.'),
 dict(title='Scores, NMS and loss mechanics',lo=13,hi=19,description='Cutoffs; missing candidates; soft targets; ranking activity and coverage.'),
 dict(title='Source differences and training budget',lo=20,hi=24,description='Dataset mixtures; sampling coverage; runtime anomalies; update budgets.'),
 dict(title='Augmentation and reliability',lo=25,hi=31,description='Domain alignment; severity; real versus synthetic transfer; uncertainty.'),
 dict(title='Deployment, contribution and recovery',lo=32,hi=36,description='Behaviour impact; demo model choice; practical next steps; resumability.')]
