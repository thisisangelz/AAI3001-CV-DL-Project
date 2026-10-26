# ChimpACT annotation-adjudication guide

Version: native-policy-review-v1. Prepared 2026-10-24. This is a review aid, not a revised ethogram, automatic relabelling policy or model-derived ground truth.

## How to use this guide

Judge the highlighted chimp at the centre frame, using chronological context and the longer excerpt. Use the stable sample ID, chimp UUID, video, centre frame and recorded timestamp in the existing review interface. Frame 0 is valid. Do not apply a universal 25-FPS timestamp conversion. All 80 public review items were checked against their existing raw annotation pointers and corrected native labels. No reviewer decision is disclosed or reinterpreted here; no private group, ranking or score is used.

**Keep evidence types separate:** official definitions constrain what an action means; observed co-labels describe how the training set was coded; local review safeguards below prevent unsupported additions/deletions. None of the observed frequencies is a required label-completion rule. A zero is not proof of incompatibility.

## Sources and indexing

- [S1: official paper, Appendix A.1, Table A1](https://arxiv.org/html/2310.16447v1#A1.T1): concise paraphrases and explicit definition conditions in each class entry.
- [S2: official paper, Section 3.3](https://arxiv.org/html/2310.16447v1#S3.SS3): multi-label task; carrying/moving is illustrated.
- [S3: local label co-occurrence report](data_quality/chimpact/LABEL_COOCCURRENCE_REPORT.md), with [all 529 ordered cells](data_quality/chimpact/label_cooccurrence_v1/all_pairs_long.csv) and [parent-session breakdown](data_quality/chimpact/label_cooccurrence_v1/pair_by_parent_session.csv).
- [S4: corrected class order](data_quality/chimpact/full_oof_v1/class_order_v1.json) and [public review metadata](data_quality/chimpact/cleanlab_validation_v1/blinded_review_manifest.csv).

Raw ID r = model class index r, for 0..22. action_list.txt ID = r + 1, for 1..23. Raw 0 is moving, not background. Empty [] means no annotated action; do not silently convert it to resting. POLICY_UNCERTAIN is a guide marker; ANNOTATION_POLICY_UNCERTAIN is a human-review outcome, not a 24th behaviour.

## Review outcomes and escalation

| Outcome | When to use | Corrected labels |
|---|---|---|
| CORRECT | Existing labels supported, with no unresolved material coding issue. | No changed labels. |
| CONFIRMED_ERROR | Clear error in the highlighted chimp's annotation and a defensible replacement. | Explicit native list, including [] if justified. |
| MODEL_ERROR | Labels supported; model-error hypothesis only, since predictions remain hidden. | No changed labels. |
| AMBIGUOUS | Visible evidence supports competing interpretations of the behaviour. | Do not force a correction. |
| INSUFFICIENT_CONTEXT | View, identity, anatomy or time context is inadequate. | Inspect longer context; otherwise defer. |
| ANNOTATION_POLICY_UNCERTAIN | The action evidence can be clear but whether/how to co-code it is not resolved by the documented policy. | Leave corrected-label entry off; record alternatives in notes. |

For the new outcome, notes are required: identify the disputed pair, visible evidence, target/partner, centre frame, relevant definition and the policy question. Suggested notes format: `native-policy-review-v1; pair=...; evidence=...; same/separate act or partner=...; unresolved rule=...`. Do not supply an automatic corrected set. A coordinator/domain expert must resolve the policy separately. This new category counts as reviewed but unresolved, not as correct or confirmed error in later analysis. It is reported separately and included in unresolved identification bounds. No real review analysis is run now.

Existing decisions remain byte-for-byte unchanged. The guide is prospective: it does not invalidate or recategorise earlier judgments automatically. If a reviewer explicitly revisits an item, use the normal revision-checked save and note the policy version; the prior record remains in the app's backup/history. Do not selectively rewrite past judgments based on scores. Log any policy change before assessing its effect across review groups.

## Reading the per-class evidence

Each entry states the official definition and its explicit conditions together; no additional pairwise prohibition should be inferred when one is not stated. Typical characteristics and examples are not extra mandatory tests. The cautions are local conservative review safeguards, not claimed additional author instructions. Observed examples list the two most frequent non-self partners, plus any requested partner for that class. They are existing raw annotations, not examples adjudicated correct by this guide. Frequency = joint samples / all samples of the entry's class; sessions = distinct joint parent recordings. The 44,668 samples span 127 videos and 19 parent sessions. Adjacent rows are correlated, and parent recordings are not proof of independent behavioural episodes.

### 0. moving

Raw/model ID **0**; action_list.txt ID **1**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Horizontal travel, e.g. walking/running.

**Local safeguard / overlaps not to add automatically:** Do not add climbing, playing or touching merely because the chimp changes position. Check self-movement versus being transported or camera motion. Mixed horizontal/vertical segments and temporal alignment are POLICY_UNCERTAIN when the centre cannot separate them.

**Observed annotations, not rules — S3:** 2,640 positive samples across 17 parent sessions.
- With **solitary object playing**: 152/2,640 (5.7576%), 7 joint parent session(s).
- With **touching**: 120/2,640 (4.5455%), 10 joint parent session(s).
- With **playing**: 11/2,640 (0.4167%), 3 joint parent session(s).
- With **carrying**: 112/2,640 (4.2424%), 5 joint parent session(s).
- With **climbing**: 0/2,640 (0.0000%), 0 joint parent session(s).

### 1. climbing

Raw/model ID **1**; action_list.txt ID **2**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Vertical travel, e.g. ascending/descending structures.

**Local safeguard / overlaps not to add automatically:** Do not inherit moving merely from the everyday meaning of movement. Diagonal routes and transitions are POLICY_UNCERTAIN unless the relevant centre-frame actions can be established independently.

**Observed annotations, not rules — S3:** 771 positive samples across 10 parent sessions.
- With **solitary object playing**: 144/771 (18.6770%), 5 joint parent session(s).
- With **touching**: 76/771 (9.8573%), 8 joint parent session(s).
- With **moving**: 0/771 (0.0000%), 0 joint parent session(s).

### 2. resting

Raw/model ID **2**; action_list.txt ID **3**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Stationary, e.g. standing/sitting/lying.

**Local safeguard / overlaps not to add automatically:** Do not add sleeping from inactivity, or attach resting to every stationary social action by default. Sleeping/resting double-coding is POLICY_UNCERTAIN, not an automatic omission error.

**Observed annotations, not rules — S3:** 15,438 positive samples across 17 parent sessions.
- With **touching**: 577/15,438 (3.7375%), 10 joint parent session(s).
- With **embracing**: 126/15,438 (0.8162%), 2 joint parent session(s).
- With **sleeping**: 1/15,438 (0.0065%), 1 joint parent session(s).

### 3. sleeping

Raw/model ID **3**; action_list.txt ID **4**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Resting with eyes closed.

**Local safeguard / overlaps not to add automatically:** Do not add resting as a parent label by default. Closed/occluded eyes in one still are not enough to settle a sleep episode. Use context; unresolved double-coding is POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 4,616 positive samples across 8 parent sessions.
- With **touching**: 349/4,616 (7.5607%), 2 joint parent session(s).
- With **being groomed**: 314/4,616 (6.8024%), 2 joint parent session(s).
- With **resting**: 1/4,616 (0.0217%), 1 joint parent session(s).

### 4. solitary object playing

Raw/model ID **4**; action_list.txt ID **5**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Non-social, non-goal-directed object exploration/play.

**Local safeguard / overlaps not to add automatically:** Do not add social playing merely because the class name contains playing, or manipulating object for every object encounter. Purpose and concurrent goal-directed interaction can be unclear: POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 7,135 positive samples across 17 parent sessions.
- With **touching**: 552/7,135 (7.7365%), 9 joint parent session(s).
- With **eating**: 302/7,135 (4.2327%), 3 joint parent session(s).

### 5. eating

Raw/model ID **5**; action_list.txt ID **6**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Food consumption/processing.

**Local safeguard / overlaps not to add automatically:** Do not add manipulating object for the same food-processing act, nor infer taking object just because food is held. Separate simultaneous object handling is POLICY_UNCERTAIN when the coded-act boundary is unclear.

**Observed annotations, not rules — S3:** 2,515 positive samples across 10 parent sessions.
- With **solitary object playing**: 302/2,515 (12.0080%), 3 joint parent session(s).
- With **embracing**: 125/2,515 (4.9702%), 1 joint parent session(s).
- With **manipulating object**: 0/2,515 (0.0000%), 0 joint parent session(s).

### 6. manipulating object

Raw/model ID **6**; action_list.txt ID **7**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Inanimate-object handling; eating excluded.

**Local safeguard / overlaps not to add automatically:** Do not add eating without food evidence or solitary object playing from generic handling. Food versus non-food handling and overlapping separate acts are POLICY_UNCERTAIN if unresolved.

**Observed annotations, not rules — S3:** 385 positive samples across 10 parent sessions.
- With **solitary object playing**: 269/385 (69.8701%), 6 joint parent session(s).
- With **moving**: 86/385 (22.3377%), 8 joint parent session(s).
- With **eating**: 0/385 (0.0000%), 0 joint parent session(s).

### 7. grooming

Raw/model ID **7**; action_list.txt ID **8**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Cleaning another chimp's fur/body parts.

**Local safeguard / overlaps not to add automatically:** Do not add touching for the same grooming contact automatically. Do not copy being groomed from the partner to the highlighted chimp. Reciprocal grooming or an additional partner/contact may be POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 2,549 positive samples across 8 parent sessions.
- With **nursing**: 351/2,549 (13.7701%), 2 joint parent session(s).
- With **touching**: 300/2,549 (11.7693%), 1 joint parent session(s).

### 8. being groomed

Raw/model ID **8**; action_list.txt ID **9**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Receiving skin/fur cleaning from another chimp.

**Local safeguard / overlaps not to add automatically:** Do not add touching automatically or give the receiver the groomer's label without separate evidence. Reciprocal-role and multi-partner coding can be POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 2,240 positive samples across 8 parent sessions.
- With **sleeping**: 314/2,240 (14.0179%), 2 joint parent session(s).
- With **grooming**: 200/2,240 (8.9286%), 1 joint parent session(s).
- With **touching**: 17/2,240 (0.7589%), 1 joint parent session(s).

### 9. aggressing

Raw/model ID **9**; action_list.txt ID **10**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Agonistic charging/chasing/hitting/biting directed at another chimp.

**Local safeguard / overlaps not to add automatically:** Do not add touching from aggressive contact or playing from movement resembling mock fighting. If social intent cannot be judged, use AMBIGUOUS; if coding of concurrent clear acts is the issue, POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 3 positive samples across 1 parent sessions.
- With **moving**: 3/3 (100.0000%), 1 joint parent session(s).

### 10. embracing

Raw/model ID **10**; action_list.txt ID **11**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Arm-based embrace of another chimp; distinguish carrying.

**Local safeguard / overlaps not to add automatically:** Do not add touching from the hug alone or carrying from being held. Distinguishing a stationary embrace from a transport episode, including temporal persistence, may be POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 4,022 positive samples across 12 parent sessions.
- With **grooming**: 188/4,022 (4.6743%), 2 joint parent session(s).
- With **resting**: 126/4,022 (3.1328%), 2 joint parent session(s).
- With **touching**: 100/4,022 (2.4863%), 1 joint parent session(s).

### 11. begging

Raw/model ID **11**; action_list.txt ID **12**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Requesting another chimp's food/object.

**Local safeguard / overlaps not to add automatically:** Do not add taking object or eating because a request could lead to a transfer. Establish who requests and who is addressed. Unresolved simultaneous request/transfer coding is POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 0 positive samples across 0 parent sessions.
- No official-training positives. Conditional co-occurrence is undefined, not 0%; retain the native class.

### 12. being begged from

Raw/model ID **12**; action_list.txt ID **13**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Receiving another chimp's food/object request.

**Local safeguard / overlaps not to add automatically:** Do not add begging to this chimp simply because its partner begs. Separate simultaneous roles or unclear partner allocation are POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 1 positive samples across 1 parent sessions.
- No non-self co-labels observed for this class in this population. This is not an exclusion rule.

### 13. taking object

Raw/model ID **13**; action_list.txt ID **14**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Acquiring another chimp's object, resisted or not.

**Local safeguard / overlaps not to add automatically:** Do not add manipulating object, touching, begging or eating automatically. A pre-existing object in the hand does not establish a transfer. Unclear temporal limits of taking are POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 7 positive samples across 1 parent sessions.
- With **touching**: 3/7 (42.8571%), 1 joint parent session(s).

### 14. losing object

Raw/model ID **14**; action_list.txt ID **15**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Having one's possession taken by another chimp.

**Local safeguard / overlaps not to add automatically:** Do not add taking object to the chimp losing possession, or infer aggression from a transfer alone. Unclear transfer timing or reciprocal roles are POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 7 positive samples across 1 parent sessions.
- With **touching**: 6/7 (85.7143%), 1 joint parent session(s).

### 15. carrying

Raw/model ID **15**; action_list.txt ID **16**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Body-transporting another chimp for >2 steps.

**Local safeguard / overlaps not to add automatically:** Do not add moving at every frame of a carrying episode or infer embracing/touching from support contact. Count steps in context, not a still; no additional fixed seconds threshold is introduced. Pauses and episode boundaries are POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 270 positive samples across 5 parent sessions.
- With **moving**: 112/270 (41.4815%), 5 joint parent session(s).
- With **resting**: 65/270 (24.0741%), 2 joint parent session(s).

### 16. being carried

Raw/model ID **16**; action_list.txt ID **17**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Body-transported by another chimp for >2 steps.

**Local safeguard / overlaps not to add automatically:** Do not copy carrying from the transporter or add moving solely because the passenger translates. Self-locomotion versus passive transport, and pause boundaries, may be POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 148 positive samples across 5 parent sessions.
- With **moving**: 24/148 (16.2162%), 1 joint parent session(s).

### 17. nursing

Raw/model ID **17**; action_list.txt ID **18**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Female breastfeeding infant/juvenile, with nipple contact.

**Local safeguard / overlaps not to add automatically:** Do not add touching from breastfeeding contact, embracing from proximity, or being nursed to the provider. Obscured contact is INSUFFICIENT_CONTEXT; uncertain concurrent-contact coding is POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 696 positive samples across 5 parent sessions.
- With **grooming**: 351/696 (50.4310%), 2 joint parent session(s).
- With **touching**: 200/696 (28.7356%), 1 joint parent session(s).

### 18. being nursed

Raw/model ID **18**; action_list.txt ID **19**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Infant/juvenile receiving breastfeeding from female, with nipple contact.

**Local safeguard / overlaps not to add automatically:** Do not copy nursing from the provider or add touching/embracing from proximity. Check the highlighted recipient. Uncertain simultaneous recipient-role coding is POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 609 positive samples across 4 parent sessions.
- With **being groomed**: 151/609 (24.7947%), 1 joint parent session(s).
- With **sleeping**: 99/609 (16.2562%), 1 joint parent session(s).

### 19. playing

Raw/model ID **19**; action_list.txt ID **20**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Friendly/teasing/mock-fighting physical interaction with another individual.

**Local safeguard / overlaps not to add automatically:** Do not add touching for every playful contact or moving for every animated limb. Do not substitute solitary object playing for social play. Concurrent locomotion/contact label policy may be POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 3,036 positive samples across 9 parent sessions.
- With **touching**: 54/3,036 (1.7787%), 3 joint parent session(s).
- With **climbing**: 45/3,036 (1.4822%), 3 joint parent session(s).
- With **moving**: 11/3,036 (0.3623%), 3 joint parent session(s).

### 20. touching

Raw/model ID **20**; action_list.txt ID **21**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Social bodily contact not fitting preceding social categories.

**Local safeguard / overlaps not to add automatically:** Do not add this as a generic parent label for all physical social interaction. Nor automatically delete an existing co-label without checking a separate contact/partner. Unresolved residual-category versus multi-act scope is POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 2,804 positive samples across 17 parent sessions.
- With **resting**: 577/2,804 (20.5777%), 10 joint parent session(s).
- With **solitary object playing**: 552/2,804 (19.6862%), 9 joint parent session(s).
- With **embracing**: 100/2,804 (3.5663%), 1 joint parent session(s).
- With **playing**: 54/2,804 (1.9258%), 3 joint parent session(s).
- With **grooming**: 300/2,804 (10.6990%), 1 joint parent session(s).
- With **being groomed**: 17/2,804 (0.6063%), 1 joint parent session(s).
- With **nursing**: 200/2,804 (7.1327%), 1 joint parent session(s).

### 21. erection

Raw/model ID **21**; action_list.txt ID **22**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Male with erect penis.

**Local safeguard / overlaps not to add automatically:** Do not add displaying, aggressing or moving from this state alone. No training positives does not remove the class or establish absence. Obscured anatomy is INSUFFICIENT_CONTEXT; unresolved display co-coding is POLICY_UNCERTAIN.

**Observed annotations, not rules — S3:** 0 positive samples across 0 parent sessions.
- No official-training positives. Conditional co-occurrence is undefined, not 0%; retain the native class.

### 22. displaying

Raw/model ID **22**; action_list.txt ID **23**.

**Official definition and explicit conditions — [S1](https://arxiv.org/html/2310.16447v1#A1.T1):** Male dominance display: swagger/arm swings/escalating calls; often piloerection/erection/object strikes; directed/undirected.

**Local safeguard / overlaps not to add automatically:** Do not add erection, moving or aggressing automatically from a display label or a single posture. Inspect the actual sequence. Which concurrent components need separate labels is POLICY_UNCERTAIN without a documented policy.

**Observed annotations, not rules — S3:** 4 positive samples across 1 parent sessions.
- With **moving**: 4/4 (100.0000%), 1 joint parent session(s).

## Decision guide for requested combinations

Use these as evidence questions, not automatic corrected-label recipes. When a semantic condition is unclear, first distinguish AMBIGUOUS/INSUFFICIENT_CONTEXT from a genuine POLICY_UNCERTAIN coding question.

| Combination | Conservative adjudication path | Unresolved question / guide marker |
|---|---|---|
| playing / touching / moving | Examine social play, target locomotion and whether contact is a separate act; animated limbs alone do not settle locomotion. Do not add a contact parent label. | POLICY_UNCERTAIN for overlapping contact or movement when label scope is undocumented; no all-three completion rule. |
| embracing / touching | Check the arm embrace and whether any additional contact has a distinct partner/act. | POLICY_UNCERTAIN for whether a separate touching label is justified; do not blanket-add or blanket-delete it. |
| grooming / touching | Identify groomer/recipient and the highlighted chimp's role; check additional contacts. | POLICY_UNCERTAIN when residual touching versus concurrent-act scope remains unresolved. |
| nursing / touching | Identify provider/recipient and inspect breastfeeding evidence; contact alone does not establish the specific action. | POLICY_UNCERTAIN for separate touching co-coding; obscured necessary evidence instead calls for more context. |
| sleeping / resting | Inspect temporal eye/posture evidence, then distinguish recognition of the state from parent-label inheritance. | POLICY_UNCERTAIN for double-coding; sleeping without resting is not automatically an omission. |
| eating / manipulating object | Do not count the same food-processing act again as manipulating object. Check whether another object/act is independently present. | POLICY_UNCERTAIN for simultaneous separate-act coding, not a universal ban on both labels. |
| climbing / moving | Examine the route and centre alignment, not merely body displacement. | POLICY_UNCERTAIN for mixed trajectories/transitions; zero observed joint coding does not prove incompatibility. |
| carrying / moving | Check target versus passenger and transport sequence; assess visible self-locomotion independently. | POLICY_UNCERTAIN for paused episodes or coding boundaries; observed compatibility does not require moving throughout. |

### Observed frequencies for the decision guide (not policy)

| First | Second | Both / first total | Conditional | Joint parent sessions |
|---|---|---:|---:|---:|
| embracing | touching | 100 / 4,022 | 2.4863% | 1 |
| playing | touching | 54 / 3,036 | 1.7787% | 3 |
| grooming | touching | 300 / 2,549 | 11.7693% | 1 |
| being groomed | touching | 17 / 2,240 | 0.7589% | 1 |
| nursing | touching | 200 / 696 | 28.7356% | 1 |
| eating | manipulating object | 0 / 2,515 | 0.0000% | 0 |
| sleeping | resting | 1 / 4,616 | 0.0217% | 1 |
| playing | moving | 11 / 3,036 | 0.3623% | 3 |
| carrying | moving | 112 / 270 | 41.4815% | 5 |
| climbing | moving | 0 / 771 | 0.0000% | 0 |

The playing+touching+moving triple has **0** annotated training samples; this is not evidence that all three can never coexist. Several social/touching overlaps come from just one parent session. The published residual touching definition and the observed co-labels should be brought to a domain-policy discussion, not resolved by frequencies alone. Raw labels do not identify which partner or sub-act explains a co-label, so this guide cannot infer that explanation.

## Using the updated interface safely

Save any current in-browser edits first. Restart the foreground review server and refresh to load the new outcome; do not reset the decision CSV or regenerate the review pack.

```powershell
.\.venv\Scripts\python.exe -B -u data_quality/chimpact/cleanlab_validation_v1/review_server.py --port 8765
```

The interface remains at http://127.0.0.1:8765/. The new option requires explanatory notes and no corrected-label selection. No existing decision was rewritten, and no annotation, split, target, prediction or ranking was altered.
