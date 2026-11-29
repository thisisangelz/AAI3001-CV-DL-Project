"""Standalone talk tracks and notes-only edits to the reviewed detector deck."""
from pathlib import Path
from copy import deepcopy
import hashlib,html,json,posixpath,re,zipfile,xml.etree.ElementTree as E

ROOT=Path(__file__).resolve().parents[1];DOC=ROOT/'docs/detector_presentation'
SOURCE=DOC/'speaker_script_baseline.pptx';OUTPUT=DOC/'detector_journey_with_speaker_script.pptx'
SNAP=json.loads((DOC/'speaker_script_source_snapshot.json').read_text(encoding='utf8'))
entries=[]
def entry(n,takeaway,say,bridge,next_slides=(),cue=''):
 entries.append(dict(n=n,title=SNAP[n-1]['texts'][0],takeaway=takeaway,say=say,bridge=bridge,next_slides=list(next_slides),cue=cue))

entry(1,'My contribution was a measured detector-development process, from the first supervised baseline to targeted experiments.',
"My detector work started with a practical problem: the behaviour pipeline needs a separate, useful crop for each chimp. I established a supervised detector baseline, compared detector and tracker combinations, developed RF-DETR, and then investigated a faster Faster R-CNN model with a MobileNet backbone. I tested specific explanations for its weaknesses using pipeline traces, loss changes, frame selection and domain augmentation. Some changes gave measured gains, while others helped rule out a proposed solution. I’ll use the relevant experiments to explain the decisions behind the models in our demo.",
"The overview gives the whole route. We can then jump to whichever experiment explains the question being asked.",[2,4,14,43])

entry(2,'The journey has three stages: establish a detector, reassess the model, then investigate the faster option.',
"This is the map of the detector work. The first stage starts at E04, our first supervised detector baseline, followed by detector and tracker selection. The second stage develops RF-DETR with broader data and targeted changes, then reassesses seven detector recipes. The third stage investigates the MobileNet-based Faster R-CNN detector: where it fails, whether changes to scoring help, whether fewer training updates can preserve performance, and whether domain augmentation helps difficult cases. These are related branches with different aims, so success means something different in each branch.",
"For the starting problem, I would open the baseline. For the model pivot, I would go straight to the seven-detector comparison.",[4,14,16,29,31])

entry(3,'AP50:95 is the main accuracy measure, with explicitly defined recall alongside it.',
"For the detector, finding an animal is only part of the requirement. Its box also needs to support a useful individual-chimp crop. My main measure is AP50:95, which summarises precision and recall across increasingly strict box-overlap thresholds. I also report coverage. Recall50 here usually means a one-to-one match at confidence 0.5 and IoU 0.5, unless the slide specifies another cutoff. AR100 is a different measure, averaged across IoU thresholds with up to 100 detections per image. Keeping these definitions separate matters because extra loose boxes can improve coverage without improving tight localisation.",
"Those priorities explain why the baseline led us to compare detectors, and why later experiments examined box quality as well as detection counts.",[4,19,35])

entry(4,'E04 established that detector errors were a substantial bottleneck in the early per-chimp pipeline.',
"E04 is our first supervised detector baseline. This was an exploration to establish the starting point. I fine-tuned Faster R-CNN with a ResNet-50 FPN backbone on 2,000 frames, then used the same IoU tracker with either ground-truth boxes or detector boxes on 372 validation frames. At the chosen 0.85 confidence cutoff, detector recall was 56.10% and precision was 48.81%. Tracking coverage was much stronger with ground-truth boxes. That showed that improving association alone would leave a substantial detection problem unresolved. The early switch counts use our custom definitions, so I keep them separate from later tracking metrics.",
"The decision was to compare stronger detectors and association methods. That leads to the initial detector–tracker selection experiment.",[5,6])

entry(5,'This baseline frame makes the detection bottleneck visible.',
"This is the early Faster R-CNN ResNet baseline on a validation frame. The left image shows three ground-truth chimps. At confidence 0.85, the predictions contain one correct match, three false boxes and two missed animals. Those errors give the tracker missing or misleading inputs before association even starts. This frame illustrates the problem; the broader validation recall and precision establish that it was not just an isolated screenshot.",
"The practical response was to compare detector–tracker combinations, rather than treat tracking as the only source of error.",[4,6],"Point first to the ground-truth animals, then to the misses and unmatched predictions. Do not count boxes without referring to the one-to-one matches.")

entry(6,'RF-DETR Small was the strongest detector in the initial pilot and was selected provisionally.',
"The initial selection compared three detectors and nine detector–tracker pipelines using ten-epoch pilot recipes and shared recording-disjoint splits. On 579 validation frames, RF-DETR Small reached 54.94% AP50:95, compared with 28.52% for Faster R-CNN ResNet and 23.92% for YOLO26m. ResNet had higher recall at the displayed cutoff, but much lower precision. RF-DETR plus ByteTrack also produced the reported HOTA of 52.49%. Together, those results supported taking RF-DETR forward as the provisional accuracy choice. It was a pilot selection under these recipes, so I still needed to check how it performed with broader training.",
"The next question was whether that promising pilot result would hold when RF-DETR was trained and evaluated more broadly.",[7])

entry(7,'Broader RF-DETR training improved fixed-cutoff coverage more than overall AP.',
"For RF-DETR, I wanted to see whether broader training would improve the pilot model. The fair comparison here evaluates both selected models on the same 1,671 validation frames. AP50:95 moved from 44.82% to 45.11%, while recall at confidence and IoU 0.5 increased from 63.29% to 68.95%. The pilot’s earlier 54.94% came from a different validation subset, so that is not the before number here. Broader training improved coverage, but the small AP change and the remaining misses suggested that localisation and difficult scenes still needed attention.",
"That led to a more specific question: would preserving more image detail help RF-DETR separate and localise the animals?",[8,9],"Use the matched 44.82-to-45.11 comparison when discussing the effect of broader training.")

entry(8,'The full RF-DETR model still had separation errors in a difficult group.',
"This frame illustrates a remaining failure after broader RF-DETR training. At confidence 0.5, the model misses three annotated boxes and produces one unmatched prediction. The overlapping group makes it plausible that the available detail and individual separation matter. The picture alone does not isolate the cause, because the scene contains several difficulties together. It gives a concrete reason to test resolution while keeping the comparison population fixed.",
"The following resolution experiment asks whether a 640 input provides more useful detail than 512 on the same validation frames.",[9,10],"Explain that red boxes mark missed ground truth. An unmatched prediction may cover animal pixels while failing the required match.")

entry(9,'Increasing RF-DETR input resolution gave a measured accuracy gain with latency and false-positive costs.',
"For RF-DETR on the original ChimpACT protocol, I tested whether a 640 input would preserve detail lost at 512. Both runs started from the same generic initialization and retained the main training settings. On the same 1,671 validation frames, AP50:95 increased from 45.11% to 47.09%, about two percentage points. Recall at confidence 0.5 increased by 7.26 points. However, false positives increased from 436 to 526, and mean detector-call time rose from about 29 to 34 milliseconds. So this was a useful measured gain with a clear cost. It did not eliminate the need to inspect detection quality.",
"I retained 640 as an accuracy-oriented reference. The later RF-DETR work also tested context variation on a new merged-data protocol.",[10,11])

entry(10,'The resolution example illustrates a changed prediction pattern; aggregate metrics establish whether that change helps.',
"These are the 512 and 640 RF-DETR models on the same validation frame. The 640 model retains more boxes and changes their placement. That is consistent with the idea that more detail can help separate nearby animals, but extra boxes alone do not establish correct separation. The matched validation results on the resolution slide provide the evidence for the overall benefit and its false-positive cost.",
"After testing image detail, the later RF-DETR work examined how training views and scene context affected the detector.",[9,11],"Compare each prediction with the dashed ground-truth boxes. Avoid describing every additional box as a recovered animal.")

entry(11,'RF-DETR context crops produced a small source-dependent gain and became the later benchmark reference.',
"This RF-DETR experiment uses merged ChimpACT and PanAf v3 data, so its scores should be compared within this table. I tested whether occasional closer views of small animals or overlap groups could improve detail and reduce dependence on background context. The crop attempt rate was 20%, with checks to prevent newly cutting off annotated animals. Source-mean AP50:95 increased by 0.28 points, but the sources moved differently: PanAf improved by 1.05 points and ChimpACT fell by 0.50. That is a modest trade-off. I kept the checkpoint as the RF-DETR reference later used in model reassessment.",
"The next larger decision was whether to keep developing this accurate RF-DETR recipe or investigate a lighter detector with lower latency.",[12,14],"Do not compare 69.04 here directly with the earlier 47.09. The data and evaluation population changed. The later common evaluator reports 69.14 for this reference.")

entry(12,'The crop previews demonstrate annotation safeguards, not a performance improvement.',
"These are training previews from the RF-DETR context-crop method. The crop must preserve complete annotated animals, including the whole overlap group where applicable. The examples retain two out of two and eight out of eight native boxes. This matters because an apparently useful augmentation can introduce contradictory training labels if it cuts animals away while leaving the original boxes. These pictures establish what the method does and how the labels are protected. The validation table establishes its small, source-dependent performance change.",
"With that RF-DETR reference established, the broader model comparison evaluated accuracy and measured detector latency together.",[11,14],"Point to the orange crop region, then the resized view. The claim is preservation of the native box extent, not recovery of hidden anatomy.")

entry(13,'Timing screens supported larger batches but did not establish accuracy-preserving gains from freezing.',
"Alongside RF-DETR accuracy work, I investigated ways to shorten iteration time. Short probes showed better training throughput at batch four and better validation throughput at batch eight. Freezing an early encoder prefix gave only a small estimated whole-epoch saving, around 1.69%. The cloud smoke test verified execution and recovery, rather than a full trained-model result. I did not evaluate final AP for these screens, so they cannot establish that freezing preserves accuracy. Their useful outcome was engineering guidance for the training setup, with the limits of the timing measurements kept explicit.",
"Training cost and detector execution cost are separate. The seven-detector reassessment examines the latter alongside accuracy.",[14],"The table’s training-only and validation-only percentage changes are not measured total-epoch savings.")

entry(14,'MobileNet was chosen as a lower-latency development path while RF-DETR remained the accuracy leader.',
"The seven-detector reassessment asked whether a lighter detector could offer a practical speed trade-off. On the shared validation protocol, MobileNet-based Faster R-CNN achieved 46.11% AP50:95 at 20.07 milliseconds median detector latency. RF-DETR Small reached 69.14% at 26.09 milliseconds, and Nano also remained much more accurate. MobileNet was the fastest measured detector, but its accuracy deficit was substantial. I chose to investigate that faster path while retaining RF-DETR as an accuracy option. The recipes also differ, especially the RF-DETR Small context-crop and EMA recipe, so this is a recipe comparison rather than a pure architecture ablation.",
"That choice required a fixed MobileNet control and specific tests of its failure mechanisms. It still needs an application-level accuracy and runtime decision.",[15,16,19],"The RF-DETR Small row is the context-crop benchmark reference. Do not assign its 69.14 score to a different RF-DETR control checkpoint in the demo.")

entry(15,'Later MobileNet experiments are controlled against a specific Faster R-CNN recipe and checkpoint.',
"The full model name is Faster R-CNN with a MobileNetV3-Large backbone and Feature Pyramid Network. I shorten that to MobileNet in the later slides. The control used original COCO initialization, a seeded chimp/background head, 512 input and native detector losses. Its sampler balanced expected exposure between the two sources and used 954 optimizer updates per epoch. Full validation ran each epoch, and the best equal-source AP selected the checkpoint. The control completed 25 epochs, selected epoch 20 and reached 46.11% source-mean AP. Training interventions restarted from the original initialization, which makes them separate experiments.",
"With that control frozen, I could evaluate transfer and investigate where its detections were being lost.",[16,19])

entry(16,'The frozen MobileNet control showed a generalisation gap, with several possible causes.',
"For the MobileNet control, I checked whether performance transferred beyond familiar training footage. The frozen epoch-20 detector reached 28.12% pooled AP50:95 on 46,604 human-reviewed ChimpBehave frames. Expanded recording-covering diagnostics also showed large train–validation gaps. Those findings support a generalisation problem, but they do not identify overfitting as the sole cause: recording conditions, dataset differences and annotation conventions may contribute. The pooled external score and equal-source validation scores describe different populations. I used this evidence to guide diagnosis, rather than assume that simply changing one regularisation setting would solve the problem.",
"The useful next question is where the pipeline fails: are good candidate boxes missing, scored poorly, or removed during selection?",[17,18,19])

entry(17,'A fixed confidence cutoff can remove every output without proving that lower-score boxes would be correct.',
"This is the frozen MobileNet control on a human-verified ChimpBehave frame. There are three annotated chimps, but none of the outputs reaches confidence 0.5. The highest output score is 0.421. So the displayed operating point misses all three animals. Lower-scored boxes exist, but their existence alone does not prove that lowering the cutoff would recover accurate detections. This example explains one observed behaviour; the full external evaluation establishes the broader performance limitation.",
"That distinction led me to inspect both scores and box geometry, rather than treat a lower confidence threshold as a complete solution.",[18,19,20],"Start with the three ground-truth animals. The blank prediction panel means no surviving output at this cutoff.")

entry(18,'Finding the animal at IoU 0.5 does not guarantee a tight crop.',
"This human-reviewed external frame shows a different MobileNet limitation. At confidence 0.5, both chimps are detected under the IoU 0.5 criterion, but only one prediction passes IoU 0.75. A coverage-only result would describe this as two out of two found. For our application, the looser box may still give a weaker individual-animal crop. That is why I kept stricter localisation measures alongside ordinary recall.",
"The next diagnostic asks whether tight boxes already exist earlier in the pipeline and disappear during scoring or suppression.",[19],"Use the same ground-truth animal when comparing the loose and tight matching criteria.")

entry(19,'Some accurate boxes disappear at final selection, while other targets lack accurate candidates earlier.',
"For the MobileNet control, I traced proposals, refinement, scores and non-maximum suppression, or NMS, with checks that the traced pipeline matched normal inference. On 128 representative validation frames per source, the geometric opportunity to match ChimpACT targets at IoU 0.75 dropped from about 73% before final NMS to 49% in final output. PanAf also dropped. These are opportunity estimates, not AP or performance we could automatically achieve. Some targets had no accurate candidate even before selection. The result therefore supports two branches: improve selection where a good box exists, and investigate geometry where it does not.",
"Soft-NMS tests the selection branch directly. Quality-aware supervision tests whether confidence can better reflect box quality.",[20,21,23])

entry(20,'This example shows a higher-scoring loose box suppressing an accurate candidate.',
"This is a same-frame MobileNet example of NMS selection. The tighter candidate has score 0.523 and IoU 0.927 with the target. A looser box has a higher score, about 0.990, and survives even though its IoU is only 0.620. The accurate candidate is already above a 0.5 confidence cutoff, so this is not simply a low-confidence display issue. Native NMS removes it. Lowering the final output cutoff cannot bring back a box that has already been deleted.",
"This gives a concrete reason to test suppression and score ordering. Soft-NMS changes suppression without retraining.",[21,23,24],"The image uses cyan for ground truth and orange for the selected candidate. Compare 0.927 versus 0.620 IoU, then 0.523 versus 0.990 score.")

entry(21,'Linear Soft-NMS produced a modest AP gain without retraining the control.',
"For the original MobileNet control, I tested whether softening suppression would preserve useful overlapping boxes. Hard NMS deletes a lower-scoring competitor, while Soft-NMS reduces its score. With unchanged model weights and full validation on 22,044 frames, linear Soft-NMS increased source-mean AP50:95 by about 0.97 points and improved AP75 and AR100. AP50 decreased, and recall at the reported high-confidence operating point did not improve. So it is a measured post-processing option with trade-offs, rather than a universal improvement at every threshold. It also cannot create accurate candidates that are missing.",
"I retained Soft-NMS as an option. Separately, the loss experiments asked whether training could improve the quality of the score ordering itself.",[22,23,24])

entry(22,'Soft-NMS can retain a tighter box that remains below the demo’s confidence cutoff.',
"These crops compare hard NMS and linear Soft-NMS using the same MobileNet weights and frame. The best retained focus box improves from IoU 0.645 to 0.859. However, the tighter Soft-NMS box has score 0.057, below the 0.5 cutoff used in these demo illustrations. This explains how score-swept AP and localisation opportunity can improve without a gain at a particular high-confidence display threshold. Soft-NMS changes selection and scores, not the box coordinates learned by the model.",
"Any adoption therefore needs a threshold and runtime check. The next training branch examined whether confidence could better reflect localisation quality.",[21,23],"Point to the box boundary and IoU first, then the low score. Do not describe this box as visible at the 0.5 demo cutoff.")

entry(23,'Replacing hard classification targets with IoU targets did not improve overall AP.',
"This MobileNet experiment changed the RoI classification target. Native cross-entropy tells every foreground proposal to predict chimp probability one. I replaced that hard target with the detached IoU of its refined box against its assigned ground truth. Better boxes therefore receive stronger chimp targets, while background targets stay zero. The other native losses and training settings remain unchanged. The intended benefit was confidence aligned with localisation. Source-mean AP instead fell from 46.11% to 45.93%. Soft targets reduce positive-class pressure, and assignment inconsistencies may also matter, although this run does not isolate one cause for the regression.",
"The next loss design kept native classification intact and added a small ranking term that only promoted the tighter box.",[24],"Read the formula as a change from hard label y to quality target q. Detached means classification does not backpropagate through the IoU target.")

entry(24,'The additive ranking loss barely changed AP despite preserving native classification.',
"This MobileNet ranking experiment kept the native losses and added a small penalty for eligible pairs from the same animal. When a tight box did not outrank a poorer overlapping competitor by the desired margin, the extra loss pushed up the tight box’s score. The loose score was detached for this auxiliary term, while native supervision stayed active. The ranking weight warmed up to 0.02, and the run started from the original pretrained initialization. AP changed by only about 0.06 points, while AR100 rose by 0.56 points. That was not convincing evidence that the main AP problem had been solved.",
"Before trying more weights or epochs, I checked whether the intended ordering change actually happened and whether the harmful competitors qualified for the loss.",[25,26],"The score in the ranking formula is the chimp-minus-background logit margin, not the displayed confidence probability.")

entry(25,'The ranking audit did not show a consistent training-side ordering benefit that simply failed to transfer.',
"To understand the near-neutral MobileNet ranking result, I compared control and ranking checkpoints on matched training and validation conditions, with 64 images in each split plus illustrations. Correct score ordering did not improve consistently even on training images. The traces also found harmful competitors outside the loss gates and targets without good refined geometry. This was a small mechanism sample, so it does not measure the prevalence of every failure. It does weaken the simple explanation that the ranking intervention learned the right ordering on training data and then only failed to generalise.",
"The remaining branches were score and NMS behaviour, pair coverage, and missing accurate boxes. Later data-use and augmentation experiments tested different parts of that broader problem.",[26,27,29,31])

entry(26,'An active ranking loss did not guarantee that tight candidates would outrank their suppressors at inference.',
"These matched images compare the original MobileNet control with the ranking model. Both produce a tight pre-selection candidate: IoU is about 0.948 for the control and 0.911 for ranking. But those candidates receive scores around 0.011 and 0.014, and poorer final focus boxes remain. This is an illustrative example of the ordering problem persisting. It does not establish that the ranking term was inactive, or that every error has the same cause. It shows why I inspected eligibility, geometry and actual suppression rather than rely on the training loss log alone.",
"The next diagnostic separates dataset conditions, helping us judge whether a targeted data intervention addresses the cases we care about.",[25,27,31],"Gold is the focus ground truth, cyan the tight candidate and magenta the suppressing competitor. The two models have separate predictions.")

entry(27,'Different scene mixtures complicate the ChimpACT–PanAf comparison.',
"ChimpACT is closer to the intended zoo setting, but MobileNet consistently scored lower there. I checked whether the sources contained different mixtures of crowding, size and overlap. In the augmentation comparison, around 57% of ChimpACT validation frames had overlapping ground-truth rectangles, compared with about 5.5% of PanAf frames. That is a substantial mixture difference. However, intersecting rectangles do not prove physical occlusion, and brightness is also only a proxy for visibility. The comparison motivated source-specific results and visual review of genuine difficulties, with ordinary cases retained as controls.",
"That provides context for the domain-augmentation branch. Separately, training cost motivated the reduced-budget frame-selection branch.",[28,29,31,36])

entry(28,'Visual similarity identifies candidate redundancy, but nearby frames can still contain useful pose changes.',
"This pair comes from the inexpensive inventory used to investigate MobileNet training efficiency. The two PanAf frames are less than a second apart and share much of the scene, but the chimp changes head pose and face visibility. That matters because a cheap similarity descriptor can group frames together even when the difference is useful for learning. The inventory therefore justified testing a refreshed reduced budget, while preserving exploration and recording coverage. It did not establish that every similar-looking frame could safely be discarded.",
"The resulting experiment compared informed selection with random selection at the same reduced number of training updates.",[29,30],"Point to the head and face change, rather than describing the entire pair as interchangeable.")

entry(29,'The budget experiment tests selection quality at a fixed reduced update budget.',
"For training efficiency, I compared two new MobileNet runs using about 75% of the control’s updates. Both used 11,440 image presentations and 715 updates per epoch for 25 epochs, with the original initialization, native losses and main training recipe. Both preserved proportional source, recording and condition quotas. The random arm sampled without replacement. The informed arm refreshed visually distinct groups and representatives each epoch and retained random exploration. Comparing those two arms asks whether informed selection uses the smaller budget better. The historical full-budget model then shows how much performance was preserved overall.",
"The decision criteria included AP, ChimpACT safeguards and execution time, so fewer updates alone would not count as complete success.",[30])

entry(30,'Informed selection beat reduced random training but did not fully preserve the full-budget result.',
"Both reduced-budget MobileNet runs used about 25% fewer updates than the full control. Informed selection reached 45.76% AP50:95 versus 44.40% for random, a 1.36-point gain. That supports the selection idea within this experiment. However, it remained 0.35 points below the historical full control overall and 0.97 points below on ChimpACT, failing the predeclared ChimpACT safeguard. A separate execution slowdown prevented a clean wall-clock saving in the informed session. I therefore describe this as partial success in information use. One seed and a historical control also limit claims of equivalence or repeatability.",
"This efficiency branch did not solve the difficult-case problem. The augmentation branch tested whether changing the training views could address it within the original update budget.",[31,43],"Keep informed versus random, informed versus full performance, and actual time versus update count distinct. Fewer updates also mean fewer updates before the epoch-based learning-rate drop. The residual gap cannot be attributed solely to the choice of frame IDs.")

entry(31,'Three shared augmentation runs targeted difficult conditions without extending the training-update budget.',
"For the final training branch, we tested three domain-relevant augmentations with a shared notebook. One added branch or foliage-style obstruction, one changed lighting, and my run combined pasted foreground chimps with mild appearance changes. Each started from the original initialization and retained the original sampler, native losses and 25-epoch budget. Training-only assets, eight approved cutouts and coverage checks protected the labels. The displayed rates are actual applications after those checks. The hypothesis was that these altered views could improve robustness to specific difficulties. We still needed to check overall performance and ordinary cases for trade-offs.",
"The previews explain what the transforms introduce. The outcome slides then separate overall AP, real difficult cases and synthetic stress tests.",[32,33,34,35,36,37])

entry(32,'The obstruction preview explains the training perturbation, including its limited strength.',
"This is the obstruction transform used in the shared MobileNet augmentation code. It adds a branch-style cover while retaining the original animal extent in the label. In this preview, coverage is only about 5.6% of the target box. That makes the transformation easier to interpret and helps protect the supervision, but it also highlights a limitation: a mild synthetic obstruction may not reproduce the appearance of a severely hidden real chimp. This picture demonstrates the method; it does not establish detection improvement.",
"The relevant outcome is whether the trained obstruction model helps genuinely obscured animals without introducing broader regressions.",[35,36,39,42],"Compare the covered region with the unchanged target box. Coverage is measured over the box, not the true visible body surface.")

entry(33,'The lighting transform changes exposure and shade while preserving geometry.',
"This preview shows the lighting augmentation from the shared MobileNet experiment. It changes exposure and uneven shading while leaving the animal count and box coordinates unchanged. That targets a nuisance variation the detector may encounter in real footage. However, synthetic darkness and a real poorly visible animal are not interchangeable. I therefore checked overall AP and real reviewed lighting cases. The broader brightness analysis also used source-specific bins, so a PanAf dim-frame benefit should not automatically be presented as a zoo-domain benefit.",
"The lighting results are most useful when shown beside both their local gains and their ordinary-condition trade-offs.",[35,36,40])

entry(34,'The overlap run tests foreground paste and appearance changes together.',
"This is an actual preview from the MobileNet overlap-plus-appearance training code. A reviewed training-derived chimp cutout is pasted into another training image, and its new ground-truth box is added. The code limits coverage to protect original labels; this example covers about 4% of the target box. The transform can introduce nearby foreground animals, but paste realism and mild coverage limit how closely it resembles severe natural overlap. The experiment also includes photometric changes, so its result cannot isolate the effect of the paste alone.",
"I evaluated the combined arm on overall AP and real overlap cases, and separately checked how much synthetic success came from recognising the pasted donors.",[35,36,37,41],"Cyan marks original ground truth and yellow marks donor ground truth. The donor assets come from training data.")

entry(35,'No augmentation arm established a broad overall AP improvement.',
"This is the overall comparison of the frozen MobileNet augmentation checkpoints against the original control. Obstruction reduced source-mean AP50:95 by about 0.49 points. Lighting changed it by about plus 0.03, and overlap plus appearance by plus 0.07. Those last two differences are too small to treat as reliable overall wins from these runs. Lighting improved fixed-cutoff coverage, while coverage fell for the other two arms. The conclusion is that none established a broad winner. That still leaves a useful question: could an arm improve its intended difficult cases while remaining approximately neutral overall?",
"The next comparisons answer that targeted question using reviewed real cases and fixed synthetic cases separately.",[36,37,38])

entry(36,'The real-case panels show small descriptive gains with limited scope.',
"For the MobileNet augmentation models, these panels contain reviewed real difficulties. At the fixed confidence and IoU 0.5 criteria, the obstruction model detects nine of twenty affected targets versus seven for the control. Lighting improves from seven of sixteen to nine, and overlap plus appearance from fifteen of thirty-one to sixteen. Whole-frame AP also improves on these selected panels. Those are useful local observations, but the panels are small, selected and not an independent final test. Other augmentation arms can also help, so the results do not isolate a unique mechanism for each transform.",
"I then compared these modest real-case changes with synthetic results, where larger gains could be driven by familiarity with the augmentation pattern.",[37,38,39,40,41],"Affected-target hit counts and whole-frame AP answer different questions. AP includes all native ground truth in those frames.")

entry(37,'Large synthetic overlap gains did not translate into comparably large gains on real overlapping chimps.',
"The MobileNet synthetic stress tests separate affected original hosts from pasted donors. In the overlap arm, original-host hits improve from thirty-one to thirty-five out of thirty-nine. Pasted-donor detections improve much more, from two to thirty-three. The donors account for thirty-one of the thirty-five net additional correct detections. Whole-frame AP rises sharply, but that count is not a mathematical decomposition of AP. On the reviewed real overlap targets, tight-box recall at IoU 0.75 remains four out of thirty-one for both models. So synthetic learning is visible, while strong transfer to real tight localisation remains unestablished.",
"That is why I kept real gains, regressions and persistent failures in the presentation, rather than select examples only from the synthetic test.",[38,41,43])

entry(38,'The visual evidence includes two local gains and a regression.',
"These selected real frames compare each intended MobileNet augmentation model with the control. The obstruction and lighting examples recover boxes that were previously below the confidence cutoff. The overlap-plus-appearance example loses a previously qualifying detection. Showing both directions matters because a transform can improve some conditions while changing behaviour elsewhere. These images explain mechanisms in the selected cases. They do not establish how often that benefit or regression occurs in deployment; the panel counts and overall validation results provide the relevant wider context.",
"The enlarged examples show what changed in score and geometry. The ordinary-scene regression then explains why we kept safeguards.",[39,40,41,42])

entry(39,'The obstruction model recovers this partly hidden target, alongside an overall AP regression.',
"For this real partly obscured target, the MobileNet control already has a reasonably accurate box: IoU 0.788, but score 0.402. The obstruction model produces a tighter box at IoU 0.866 and raises its score to 0.614, so it qualifies at confidence 0.5. This is a concrete local benefit. However, the scene also has frame-edge truncation, and the obstruction run loses about 0.49 AP points overall. I use the example to explain one recovery, not to claim that real occlusion has been solved.",
"The broader decision therefore combines these local gains with overall AP and ordinary-scene safeguards.",[36,42,43],"The grey dashed box is an existing low-score output, not an absent candidate. Point to score as well as IoU.")

entry(40,'The lighting model raises the score of a plausible box in this real low-light example.',
"In this real low-light PanAf case, the MobileNet control already produces a plausible box with IoU 0.724, but its score is only 0.094. The lighting model raises the score to 0.771 and improves IoU to 0.787, recovering the target at the fixed cutoff. This shows how a useful candidate can become an accepted detection after the training change. It is consistent with the reviewed lighting panel’s increase from seven to nine hits, but one selected image cannot establish a broad benefit or show that the same effect holds in ChimpACT-like zoo conditions.",
"The appropriate conclusion is a targeted observation alongside approximately unchanged overall AP and the other condition results.",[35,36,43])

entry(41,'The overlap model still regresses on a mixed overlap-and-log scene.',
"This real frame shows a regression for MobileNet overlap plus appearance. The control has a qualifying detection with score 0.830 and IoU 0.774. The augmentation model’s box is looser, with IoU 0.594, and its score drops to 0.467, below the fixed cutoff. There is both animal overlap and a log in the scene, so the picture does not isolate physical overlap as the sole cause. Its value is showing that the intervention did not consistently preserve detection quality in the conditions it was intended to help.",
"That supports keeping real-case regressions and tighter-box recall visible when judging the small aggregate changes.",[36,37,42,43])

entry(42,'Ordinary-scene safeguards reveal trade-offs that targeted gains can hide.',
"This selected validation frame checks a relatively ordinary scene for the MobileNet obstruction run. The control finds all four annotated chimps at IoU 0.5, while the obstruction model finds three. Tight matches at IoU 0.75 fall from two to one. The models use the same displayed confidence cutoff. One regression does not establish the population-wide cost, but it demonstrates why testing only the intended difficult cases would be incomplete. I kept ordinary scenes and tighter localisation as safeguards alongside the targeted panels and overall AP.",
"Taken together, the results support small targeted benefits with trade-offs, which is the conclusion in the final synthesis.",[35,43])

entry(43,'The work produced useful measured options and clearer bottlenecks, while the generalisation gap remains unresolved.',
"The detector journey produced several different outcomes. The model comparison exposed a substantial accuracy–latency trade-off. Higher RF-DETR resolution and MobileNet Soft-NMS gave measured AP gains within their own protocols. The two MobileNet loss changes did not give a convincing AP improvement. Informed selection used the reduced update budget better than random, but did not meet the ChimpACT safeguard or demonstrate a clean time saving. Domain augmentation produced small selected-case gains without a broad winner. My contribution was making those decisions traceable to measurements and examples. The generalisation gap remains unresolved, so I would not describe it as fixed.",
"The final slide turns those findings into practical choices for the deployed pipeline and focused future work.",[44],"The 69.14 RF-DETR benchmark refers to the context-crop recipe. Compare deltas within each protocol, rather than add them across stages.")

entry(44,'The next decision is an application-level choice, followed by a frozen assessment on reserved footage.',
"The next practical step is to compare the actual deployment candidates through the same tracker and crop policy, including crop usefulness, misses, false detections and end-to-end runtime. RF-DETR remains the stronger accuracy option in our benchmark, while MobileNet provides lower detector latency. Soft-NMS is a measured option on the original control, but its combination with the final augmentation checkpoint still needs testing. Further training changes should target the diagnosed failure: missing accurate candidates or poor score and suppression behaviour. Once the configuration is chosen, it should be frozen and assessed on recordings not used to choose changes.",
"Our demo shows integration. Previously reviewed external clips are development evidence; final robustness claims need a genuinely reserved evaluation.",[],"If no untouched recordings remain, state that limitation. Do not relabel repeatedly inspected footage as an unseen final test.")

assert [e['n'] for e in entries]==list(range(1,45))
assert SNAP[44]['texts'][0]=='Detector Q&A appendix'
for e in entries:
 e['say']=e['say'].strip();e['bridge']=e['bridge'].strip()
 e['spoken_words']=len(re.findall(r"\b[\w’'-]+\b",e['say']+' '+e['bridge']))
 for n in e['next_slides']:assert 1<=n<=44

NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
for k,v in NS.items():E.register_namespace(k,v)
def tx(e):return ''.join(t.text or '' for t in e.findall('.//a:t',NS))
def relpath(p):return posixpath.join(posixpath.dirname(p),'_rels',posixpath.basename(p)+'.rels')
def resolve(p,t):return t.lstrip('/') if t.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(p),t))
def settext(shape,value):
 body=shape.find('p:txBody',NS);proto=body.find('a:p',NS);pp=deepcopy(proto.find('a:pPr',NS));rp=deepcopy(proto.find('a:r/a:rPr',NS))
 for p in list(body.findall('a:p',NS)):body.remove(p)
 for line in value.split('\n'):
  p=E.SubElement(body,'{'+NS['a']+'}p')
  if pp is not None:p.append(deepcopy(pp))
  r=E.SubElement(p,'{'+NS['a']+'}r')
  if rp is not None:r.append(deepcopy(rp))
  E.SubElement(r,'{'+NS['a']+'}t').text=line
with zipfile.ZipFile(SOURCE) as z:parts={n:z.read(n) for n in z.namelist()}
original=dict(parts);changed_notes=[]
for e in entries:
 part=SNAP[e['n']-1]['part'];rels=E.fromstring(parts[relpath(part)]);nr=next(r for r in rels if r.get('Type').endswith('/notesSlide'));np=resolve(part,nr.get('Target'));notes=E.fromstring(parts[np])
 body=next(s for s in notes.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:nvPr/p:ph',NS) is not None and s.find('p:nvSpPr/p:nvPr/p:ph',NS).get('type')=='body')
 old=tx(body)
 connections='\n'.join(f"Slide {n}: {SNAP[n-1]['texts'][0]}" for n in e['next_slides'])
 value=f"SPEAKER SCRIPT — SLIDE {e['n']}\n{e['title']}\n\nQUICK TAKEAWAY\n{e['takeaway']}\n\nSAY\n{e['say']}\n\nDECISION AND OPTIONAL TRANSITION\n{e['bridge']}"
 if connections:value+='\n\nRELATED SLIDES\n'+connections
 if e['cue']:value+='\n\nPRESENTER REMINDER — NOT TO READ ALOUD\n'+e['cue']
 value+='\n\nORIGINAL EVIDENCE NOTES — RETAINED FOR REFERENCE\n'+old
 settext(body,value);parts[np]=E.tostring(notes,encoding='utf-8',xml_declaration=True);changed_notes.append(np)
for name,data in original.items():
 if name not in changed_notes:assert parts[name]==data,name
for s in SNAP[44:]:
 for rel in E.fromstring(parts[relpath(s['part'])]):
  if rel.get('Type').endswith('/notesSlide'):
   np=resolve(s['part'],rel.get('Target'));assert parts[np]==original[np]
with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in parts.items():z.writestr(name,data)

groups=[('Opening and baseline',1,6),('RF-DETR development and model reassessment',7,14),('MobileNet diagnosis and loss experiments',15,27),('Training budget',28,30),('Domain augmentation',31,42),('Conclusions and next steps',43,44)]
esc=html.escape
nav=''.join('<h3>'+esc(label)+'</h3>'+''.join(f'<a href="#slide-{e["n"]}">{e["n"]}. {esc(e["title"])}</a>' for e in entries if lo<=e['n']<=hi) for label,lo,hi in groups)
sections=[]
for e in entries:
 links=' · '.join(f'<a href="#slide-{n}">{n}. {esc(SNAP[n-1]["texts"][0])}</a>' for n in e['next_slides'])
 sections.append(f'''<section id="slide-{e['n']}" data-search="{esc((e['title']+' '+e['say']).lower(),quote=True)}">
 <h2><span class="number">Slide {e['n']}</span> {esc(e['title'])}</h2>
 <p class="takeaway"><strong>Quick takeaway</strong><br>{esc(e['takeaway'])}</p>
 <h3>Say</h3><p>{esc(e['say'])}</p>
 <h3>Decision and optional transition</h3><p>{esc(e['bridge'])}</p>
 {f'<p class="reminder"><strong>Presenter reminder</strong> {esc(e["cue"])}</p>' if e['cue'] else ''}
 {f'<p class="links"><strong>Related slides</strong><br>{links}</p>' if links else ''}
 <p class="back"><a href="#top">Back to navigation</a></p></section>''')

page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Detector presentation speaker script</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#fff;color:#20343b;font:18px/1.6 Arial,sans-serif}aside{position:fixed;inset:0 auto 0 0;width:305px;overflow:auto;padding:25px 24px;background:#f2f6f7;border-right:1px solid #dbe4e6;font-size:14px}aside h2{font-size:19px;color:#000;margin:0 0 16px}aside h3{font-size:14px;color:#000;margin:23px 0 8px}aside a{display:block;padding:5px 0;line-height:1.4}a{color:#006e7c;text-decoration:none}a:hover{text-decoration:underline}main{margin-left:305px;max-width:1120px;padding:45px 65px 80px}h1{font-size:34px;line-height:1.2;color:#000}h2{font-size:25px;line-height:1.35;color:#000;margin:0 0 24px}h3{font-size:17px;color:#000;margin:24px 0 5px}p{margin:10px 0 18px}.number{display:block;font-size:15px;font-weight:normal;color:#60767c;margin-bottom:6px}section{padding:42px 0 24px;border-top:1px solid #dbe4e6;scroll-margin-top:20px}.takeaway{font-size:18px}.reminder,.links,.back{font-size:15px;color:#52696f}.links a{line-height:1.9}input{font:inherit;font-size:15px;padding:9px;width:100%;border:1px solid #a7b8bd;background:white;border-radius:3px}.guide{margin-bottom:35px}.guide li{margin:7px 0}.back{margin-top:28px}button{font:inherit;font-size:15px;padding:8px 13px;background:white;border:1px solid #a7b8bd;cursor:pointer}.meta{font-size:15px;color:#52696f}
@media(max-width:1000px){aside{position:relative;width:auto;max-height:330px;border-right:0;border-bottom:1px solid #dbe4e6}main{margin-left:0;padding:30px 24px}}
@media print{aside,button,.back{display:none}main{margin:0;padding:0;max-width:none}body{font:11pt/1.4 Arial;color:#000}h1{font-size:24pt}h2{font-size:16pt;break-after:avoid}h3{font-size:11pt;break-after:avoid}section{break-inside:avoid;padding-top:18pt}p{widows:3;orphans:3}.takeaway{font-size:11pt}.reminder,.links,.meta{font-size:9pt}a{color:#000} @page{margin:0.7in}}
</style></head><body><aside><h2>Jump to a slide</h2><input id="search" type="search" placeholder="Filter by title or topic" aria-label="Filter script"><nav>'''+nav+'''</nav></aside><main id="top">
<h1>Detector presentation speaker script</h1><p class="meta">For the 44 non Q&amp;A slides in the reviewed detector presentation</p>
<div class="guide"><p>Use this as a set of independent talk tracks during the demo. Each entry supplies enough context to start at that slide, a short takeaway, and a decision that connects it to the wider detector journey.</p>
<ul><li><strong>For a quick answer</strong>, use the takeaway and the decision.</li><li><strong>For an explanation</strong>, use the Say paragraph, then the optional transition if you are moving on.</li><li><strong>For a visual</strong>, explain what changed in the same target before mentioning the aggregate result.</li><li><strong>Use actual deck slide numbers</strong> below. Some footer numbers are offset.</li></ul>
<p>The order explains the reasoning. Some research branches overlapped in time, and the budget and augmentation experiments answer different questions. Their transitions are conceptual links, not claims that every experiment directly caused the next.</p>
<p>Keep AP50:95, fixed confidence recall, AR100 and candidate opportunity distinct. Point differences are percentage points. The initial pilot, earlier ChimpACT-only runs and later merged-data benchmark use different evaluation populations.</p>
<p><strong>Useful route for a short conversation</strong>: 4 baseline, 6 initial selection, 9 resolution, 11 context crops, 14 model reassessment, 19 pipeline diagnosis, 21 Soft-NMS, 24–25 ranking and audit, 30 budget result, 35–37 augmentation results, 43 conclusion. Choose the relevant parts rather than narrate every slide.</p>
<button onclick="window.print()">Print script</button></div>'''+''.join(sections)+'''
</main><script>
document.getElementById('search').addEventListener('input',function(){const q=this.value.toLowerCase().trim();const visible=new Set();document.querySelectorAll('section[data-search]').forEach(s=>{const match=!q||s.dataset.search.includes(q)||s.id==='slide-'+q;s.hidden=!match;if(match)visible.add('#'+s.id)});document.querySelectorAll('nav a').forEach(a=>a.hidden=!visible.has(a.getAttribute('href')))});
</script></body></html>'''
(DOC/'detector_presentation_speaker_script.html').write_text(page,encoding='utf8')
(DOC/'detector_presentation_speaker_script.json').write_text(json.dumps(dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),entries=entries),indent=2,ensure_ascii=False),encoding='utf8')
report=dict(output=str(OUTPUT),html=str(DOC/'detector_presentation_speaker_script.html'),scripts=len(entries),total_spoken_words=sum(e['spoken_words'] for e in entries),changed_note_parts=len(changed_notes),all_slide_XML_and_media_byte_preserved=True,QA_notes_byte_preserved=True,slide_count=len(SNAP))
(DOC/'speaker_script_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
