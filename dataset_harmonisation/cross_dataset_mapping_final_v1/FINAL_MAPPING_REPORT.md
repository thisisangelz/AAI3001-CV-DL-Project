# Final cross-dataset mapping reconciliation

Status: **FROZEN — FINAL_MAPPING_V1**. The mapping review is now closed. No further manual review is requested, and no label generation or conditional mapping is applied in this task.

## Final decisions

**16 relationships: 12 MAP, 2 UNMAPPED, 1 CONDITIONAL_INSTANCE_MAPPING, 1 EXCLUDE_SOURCE_LABEL.** Only the existing 23 native ChimpACT classes are eligible targets. No new mapping or action class was introduced.

| Dataset | Source label | ChimpACT target | Final status | Scope | Training use | Reviewers |
|---|---|---|---|---|---|---:|
| PanAf500 | walking | moving | MAP | CLASS_WIDE | INCLUDE | 1 |
| PanAf500 | running | moving | MAP | CLASS_WIDE | INCLUDE | 1 |
| PanAf500 | standing | resting | MAP | CLASS_WIDE | INCLUDE | 1 |
| PanAf500 | sitting | resting | MAP | CLASS_WIDE | INCLUDE | 1 |
| PanAf500 | climbing_up | climbing | MAP | CLASS_WIDE | INCLUDE | 1 |
| PanAf500 | climbing_down | climbing | MAP | CLASS_WIDE | INCLUDE | 1 |
| PanAf500 | hanging | — | UNMAPPED | NONE | NO_SUPERVISION | 1 |
| PanAf500 | sitting_on_back | being carried | CONDITIONAL_INSTANCE_MAPPING | INSTANCE_LEVEL | CONDITIONAL | 2 |
| PanAf500 | camera_interaction | — | EXCLUDE_SOURCE_LABEL | NONE | EXCLUDE | 2 |
| ChimpBehave | walking | moving | MAP | CLASS_WIDE | INCLUDE | 1 |
| ChimpBehave | running | moving | MAP | CLASS_WIDE | INCLUDE | 1 |
| ChimpBehave | standing | resting | MAP | CLASS_WIDE | INCLUDE | 1 |
| ChimpBehave | sitting | resting | MAP | CLASS_WIDE | INCLUDE | 1 |
| ChimpBehave | climbing_up | climbing | MAP | CLASS_WIDE | INCLUDE | 1 |
| ChimpBehave | climbing_down | climbing | MAP | CLASS_WIDE | INCLUDE | 1 |
| ChimpBehave | hanging | — | UNMAPPED | NONE | NO_SUPERVISION | 1 |

All MAP relations use SOURCE_NARROWER_THAN_TARGET, not EXACT_EQUIVALENT. The condition uses CONDITIONAL; hanging uses NO_DIRECT_MATCH; camera interaction uses EXCLUDED_BY_PROJECT_POLICY. ChimpBehave's unverified release equivalence is retained separately in version_caveat rather than treating project approval as exact ontology equivalence or reopening review.

## Authoritative evidence and counts

Authoritative archive: `C:\Users\user\Downloads\manual_mapping_review_v2\manual_mapping_review_v2.zip`; SHA-256 `b44ebb66bb3bfe20eab7cf56f71a4fea377d2db948d1d42c8e86176287cd9700`. The archive contains no videos; no media was recovered, created or requested. The archive's guide/README text is contextual documentation, not an instruction to reopen review.

- **14 spreadsheet files parsed**, consisting of **12 review tables** (nine updated CSVs, two XLSX workbooks and the blank master) plus two technical verification CSVs. Technical verification rows are inventoried but are not human decisions.
- The ZIP provides **33 unique reviewer records** across 27 reviewed mapping/example IDs: 27 by Wei Yang and six by Damien. The 27 blank master rows are not new reviewers, disagreements, implicit acceptances or UNSURE votes.
- **7 non-overlapping legacy records** are carried forward from the existing reconciliation's original workbook evidence. Thus REVIEWER_DECISIONS_LONG.csv contains **40 active evidence records** in total. They represent **two people**, not 40 independent reviewers. The final response's unique-reviewer-record count includes this explicitly identified carry-forward evidence; the parsed-review-file count refers to the authoritative ZIP's review tables.
- Seven overlapping foreign legacy rows are superseded by final ZIP evidence. Three legacy ChimpACT rows remain canonical anchor context only, not additional foreign mappings. All 17 original legacy rows, their literal cells, merged-reason contexts and disposition are preserved in review_evidence.json.
- Hash duplicate groups: 0. Identical repeated submission locations deduplicated: 0. Deduplication uses reviewer identity plus review/example, source/target and the literal decision/reason/notes. Differing opinions or revised wording are not discarded. Same person's repeated examples/submissions never increase reviewer_count. The two authoritative XLSX workbooks are Damien's evidence, NOT duplicates of Wei Yang's updated CSVs; both are retained.

## Literal values and normalization

Original decision, name, reason, notes, IDs, sheet and row remain unchanged. Full source rows/cells, CSV physical-line spans, sheet names, spreadsheet SHA-256 and byte-identical extracted copies are preserved. UTF-8 CSV text is decoded strictly, including smart apostrophes and original spelling errors. No vague note is converted into a vote. The spreadsheet skill's table round-trip checks verify the delivered CSV values without rewriting source workbooks.

Clear MAP/ACCEPT wording normalizes to MAP; `map to being carried` normalizes to MAP for that proposed target. DO_NOT_MAP, CONDITIONAL_INSTANCE_MAPPING and UNSURE retain their respective meanings. Whitespace/case normalization is for classification/identity only, not literal reviewer fields. Two legacy hanging ACCEPT rows leave normalized_decision **blank**: they accepted the old hanging common category but did not propose a native ChimpACT target. Blank here means no interpretable native-mapping decision, not a new decision vocabulary value and not an invented UNSURE vote. Their literal ACCEPT remains preserved. No reviewer wording declares a new explicit project-wide final policy that contradicts the requested final table.

Merged legacy reason cells are not filled down into literal row reasons: each blank merged child stays blank. The merged-range/anchor/group context is separately preserved in review_evidence.json. Native targets for the five carried-forward positive legacy rows come from the earlier reconciliation of horizontal_locomotion, vertical_locomotion and stationary_posture, not a claim that those native names were literally typed by the original reviewer. All originals remain inspectable.

## Disagreement resolution — no majority vote

**One mapping relationship has substantive disagreement: PanAf500 sitting_on_back. One shared example, MCC-02-1, has opposing MAP/DO_NOT_MAP decisions.** Damien marks all three examples `map to being carried`, reason `exactly the same behaviour, just different label`. Wei Yang marks MCC-02-1 DO_NOT_MAP because the adult does not transport the passenger for more than two steps, and MCC-02-2/3 MAP because the adult moves with the passenger. Both reviewers' full reasons/notes are preserved, not averaged or replaced.

The final decision is **CONDITIONAL_INSTANCE_MAPPING, INSTANCE_LEVEL, CONDITIONAL**, not class-wide MAP. ChimpACT being carried requires actual transport on another chimp's body for **more than 2 steps**, with the passenger as the target. A stationary passenger does not establish that criterion. Selected MAP examples do not establish that every source instance qualifies; the source back-sitting definition does not require movement. No source instance was approved/relabelled automatically here. No majority tally determines the ontology.

Camera interaction has six UNSURE records from two reviewers, not opposing positive/negative votes and not six independent people. The explicit project decision settles it as exclusion, not more review. Other finalized ZIP mappings are consistent MAP examples from one reviewer; single-reviewer consistency is not multi-reviewer consensus. Older overlapping ACCEPT rows are not reintroduced to manufacture agreement.

## Camera interaction — exclusion is distinct from unknown supervision

Final status **EXCLUDE_SOURCE_LABEL**, mapping scope **NONE**, training use **EXCLUDE**, native target **empty**. Reason:

> Group decision to remove camera_interaction from the harmonized task. The source label also includes non-contact camera approach/staring, so no reliable class-wide ChimpACT mapping is used.

This policy drops camera_interaction samples from future harmonized training, even though their original source annotation is retained for provenance/exclusion logs. They must NOT map globally or conditionally to manipulating object, touching or any other native class. Do NOT retain camera-interaction-only examples as all-UNKNOWN training rows. The positive historical proposed-target string remains only in reviewer evidence, never as the final target. This table records the future exclusion rule; no source sample is deleted or harmonized label generated now.

Hanging is different: UNMAPPED / NO_SUPERVISION retains a valid source behaviour and provenance but supplies no native target. It is not an implicit resting/climbing/background mapping and is not the camera-interaction exclusion policy.

## Definitions, version limits and indexing

Native definitions are the recorded official ChimpACT Appendix A.1 ethogram, already preserved in the previous reconciliation: [Table A1](https://arxiv.org/html/2310.16447v1#A1.T1). Moving is horizontal travel, climbing vertical travel, resting stationary posture including sitting/standing, and being carried is >2-step body transport. Source definitions and their references remain in SOURCE_LABEL_DEFINITIONS.csv of the prior package; final CSV rows retain those definitions. No new mapping research was performed.

The local seven-class release's exact operational definitions were not fully proven identical to the later eight-class ethogram. This is a documentation/version caveat, not a reason to reopen the frozen mapping review. The later eight-class author ethogram is explicitly labelled a comparator, not silently substituted as the local seven-class release's proven definition. Six ChimpBehave MAPs are frozen project-approved coarsenings despite that recorded uncertainty. No swinging class is introduced. For PanAf sitting, the old source contact/stationarity concern is retained as provenance; the group's current explicit class-wide MAP and three stationary reviewed examples settle this project's policy without claiming that three clips prove a source-wide logical identity.

Index contract checked against all 23 entries in action_list.txt: raw ChimpACT ID r = model class index r, 0..22; action_list ID = r+1, 1..23. Raw/model **0 is moving**. No +1/-1 conversion is applied to model indices. Historical common labels remain provenance, not new native classes.

## Label availability policy for the NEXT stage

**A positive source mapping only establishes the mapped ChimpACT class as POSITIVE. It does NOT make all other ChimpACT classes NEGATIVE.** Example: approved PanAf walking -> moving means moving = POSITIVE. All unavailable ChimpACT classes remain **UNKNOWN**, unless the source explicitly annotates them under a trusted policy. Source single-label exclusivity is not evidence that all 22 other native classes are absent.

UNMAPPED hanging supplies no fabricated positive; unavailable targets remain UNKNOWN. CONDITIONAL_INSTANCE_MAPPING supplies no positive until the exact instance/time/individual satisfies the condition. EXCLUDE_SOURCE_LABEL camera_interaction produces no harmonized training row at all. A later implementation must respect these differences and retain source/individual/time provenance. No targets, label-availability masks or training files are created here.

## Preservation, reproducibility and frozen status

Only this new final-mapping directory is writable by the reconciliation code. Original ZIP, source spreadsheets, source annotation/canonical tables and all previous reconciliation outputs are preserved. Original dataset files are inventoried before/after by size/mtime; annotations/canonical/reviewer/reconciliation files additionally have SHA-256 checks. Large media/archive files are not rehashed merely for reconciliation and are never opened for writing. The exact coverage and final check results are recorded in MAPPING_PROVENANCE_FINAL.json.

No Cleanlab artifact, score or flag is used as mapping evidence. No models, feature extraction, retraining, Cleanlab run, new review media, conditional labels, harmonized targets or masks are generated. No original split or dataset file is changed. Prior reconciliation suggestions are not overwritten; the new final table explicitly supersedes their decisions for downstream target generation. File hashes freeze these outputs logically without changing filesystem permissions or preventing the user's future versioning.

**Mapping review is frozen at FINAL_MAPPING_V1.** The next authorized stage may consume this table, but is not begun here. MAPPING_PROVENANCE_FINAL.json records archive/member fingerprints, all reviewer provenance, duplicate handling, supersession, normalization, exact project policy, validation and output hashes (the JSON itself is excluded from its own hash to avoid circularity).
