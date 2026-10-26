"""Build a reviewer-facing guide from native annotation counts, not outcomes."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
PROJECT = BASE.parents[1]
REVIEW = BASE / "cleanlab_validation_v1"
COUNTS = BASE / "label_cooccurrence_v1"
OOF = BASE / "full_oof_v1"
GUIDE = PROJECT / "CHIMPACT_ANNOTATION_REVIEW_GUIDE.md"
SOURCE = "https://arxiv.org/html/2310.16447v1#A1.T1"

# Compact paraphrases of Table A1. Review cautions below are local safeguards,
# deliberately not described as additional rules supplied by the authors.
DEFINITIONS = [
    "Horizontal travel, e.g. walking/running.",
    "Vertical travel, e.g. ascending/descending structures.",
    "Stationary, e.g. standing/sitting/lying.",
    "Resting with eyes closed.",
    "Non-social, non-goal-directed object exploration/play.",
    "Food consumption/processing.",
    "Inanimate-object handling; eating excluded.",
    "Cleaning another chimp's fur/body parts.",
    "Receiving skin/fur cleaning from another chimp.",
    "Agonistic charging/chasing/hitting/biting directed at another chimp.",
    "Arm-based embrace of another chimp; distinguish carrying.",
    "Requesting another chimp's food/object.",
    "Receiving another chimp's food/object request.",
    "Acquiring another chimp's object, resisted or not.",
    "Having one's possession taken by another chimp.",
    "Body-transporting another chimp for >2 steps.",
    "Body-transported by another chimp for >2 steps.",
    "Female breastfeeding infant/juvenile, with nipple contact.",
    "Infant/juvenile receiving breastfeeding from female, with nipple contact.",
    "Friendly/teasing/mock-fighting physical interaction with another individual.",
    "Social bodily contact not fitting preceding social categories.",
    "Male with erect penis.",
    "Male dominance display: swagger/arm swings/escalating calls; often piloerection/erection/object strikes; directed/undirected.",
]
CAUTIONS = [
    "Do not add climbing, playing or touching merely because the chimp changes position. Check self-movement versus being transported or camera motion. Mixed horizontal/vertical segments and temporal alignment are POLICY_UNCERTAIN when the centre cannot separate them.",
    "Do not inherit moving merely from the everyday meaning of movement. Diagonal routes and transitions are POLICY_UNCERTAIN unless the relevant centre-frame actions can be established independently.",
    "Do not add sleeping from inactivity, or attach resting to every stationary social action by default. Sleeping/resting double-coding is POLICY_UNCERTAIN, not an automatic omission error.",
    "Do not add resting as a parent label by default. Closed/occluded eyes in one still are not enough to settle a sleep episode. Use context; unresolved double-coding is POLICY_UNCERTAIN.",
    "Do not add social playing merely because the class name contains playing, or manipulating object for every object encounter. Purpose and concurrent goal-directed interaction can be unclear: POLICY_UNCERTAIN.",
    "Do not add manipulating object for the same food-processing act, nor infer taking object just because food is held. Separate simultaneous object handling is POLICY_UNCERTAIN when the coded-act boundary is unclear.",
    "Do not add eating without food evidence or solitary object playing from generic handling. Food versus non-food handling and overlapping separate acts are POLICY_UNCERTAIN if unresolved.",
    "Do not add touching for the same grooming contact automatically. Do not copy being groomed from the partner to the highlighted chimp. Reciprocal grooming or an additional partner/contact may be POLICY_UNCERTAIN.",
    "Do not add touching automatically or give the receiver the groomer's label without separate evidence. Reciprocal-role and multi-partner coding can be POLICY_UNCERTAIN.",
    "Do not add touching from aggressive contact or playing from movement resembling mock fighting. If social intent cannot be judged, use AMBIGUOUS; if coding of concurrent clear acts is the issue, POLICY_UNCERTAIN.",
    "Do not add touching from the hug alone or carrying from being held. Distinguishing a stationary embrace from a transport episode, including temporal persistence, may be POLICY_UNCERTAIN.",
    "Do not add taking object or eating because a request could lead to a transfer. Establish who requests and who is addressed. Unresolved simultaneous request/transfer coding is POLICY_UNCERTAIN.",
    "Do not add begging to this chimp simply because its partner begs. Separate simultaneous roles or unclear partner allocation are POLICY_UNCERTAIN.",
    "Do not add manipulating object, touching, begging or eating automatically. A pre-existing object in the hand does not establish a transfer. Unclear temporal limits of taking are POLICY_UNCERTAIN.",
    "Do not add taking object to the chimp losing possession, or infer aggression from a transfer alone. Unclear transfer timing or reciprocal roles are POLICY_UNCERTAIN.",
    "Do not add moving at every frame of a carrying episode or infer embracing/touching from support contact. Count steps in context, not a still; no additional fixed seconds threshold is introduced. Pauses and episode boundaries are POLICY_UNCERTAIN.",
    "Do not copy carrying from the transporter or add moving solely because the passenger translates. Self-locomotion versus passive transport, and pause boundaries, may be POLICY_UNCERTAIN.",
    "Do not add touching from breastfeeding contact, embracing from proximity, or being nursed to the provider. Obscured contact is INSUFFICIENT_CONTEXT; uncertain concurrent-contact coding is POLICY_UNCERTAIN.",
    "Do not copy nursing from the provider or add touching/embracing from proximity. Check the highlighted recipient. Uncertain simultaneous recipient-role coding is POLICY_UNCERTAIN.",
    "Do not add touching for every playful contact or moving for every animated limb. Do not substitute solitary object playing for social play. Concurrent locomotion/contact label policy may be POLICY_UNCERTAIN.",
    "Do not add this as a generic parent label for all physical social interaction. Nor automatically delete an existing co-label without checking a separate contact/partner. Unresolved residual-category versus multi-act scope is POLICY_UNCERTAIN.",
    "Do not add displaying, aggressing or moving from this state alone. No training positives does not remove the class or establish absence. Obscured anatomy is INSUFFICIENT_CONTEXT; unresolved display co-coding is POLICY_UNCERTAIN.",
    "Do not add erection, moving or aggressing automatically from a display label or a single posture. Inspect the actual sequence. Which concurrent components need separate labels is POLICY_UNCERTAIN without a documented policy.",
]


def require(value, message):
    if not value:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def protected():
    files = set((PROJECT / "data/ChimpACT_release_v1/labels").glob("*.json"))
    files.add(PROJECT / "data/ChimpACT_release_v1/action_list.txt")
    files.add(BASE / "LABEL_COOCCURRENCE_REPORT.md")
    files.update(p for p in COUNTS.rglob("*") if p.is_file())
    files.update(p for p in (BASE / "cleanlab_v1").rglob("*") if p.is_file())
    for name in ("official_training_population.csv", "corrected_targets_full_v1.csv", "class_order_v1.json",
                 "oof_pred_probs_full_v1.npy", "oof_predictions_full_v1.csv", "oof_fold_assignment.csv"):
        files.add(OOF / name)
    for name in ("review_decisions.csv", "blinded_review_manifest.csv", "public_classes.json", "review_group_mapping.csv",
                 "decision_history.jsonl"):
        if (REVIEW / name).is_file():
            files.add(REVIEW / name)
    for name in ("decision_backups", "post_review_analysis_v1"):
        files.update(p for p in (REVIEW / name).rglob("*") if p.is_file())
    return {str(p.relative_to(PROJECT)): digest(p) for p in sorted(files)}


def build():
    require(not GUIDE.exists(), "Guide exists; refusing overwrite")
    classes = json.loads((OOF / "class_order_v1.json").read_text())["class_names"]
    require(len(classes) == len(DEFINITIONS) == len(CAUTIONS) == 23, "Incomplete class coverage")
    require(json.loads((REVIEW / "public_classes.json").read_text()) == classes, "Review taxonomy drift")
    rows = read_csv(OOF / "corrected_targets_full_v1.csv")
    require(len(rows) == 44668, "Unexpected population")
    lookup = {r["sample_id"]: r for r in rows}
    manifest = read_csv(REVIEW / "blinded_review_manifest.csv")
    raw = {}
    for r in manifest:
        target = lookup[r["sample_id"]]
        file = Path(target["source_annotation"])
        if file not in raw:
            raw[file] = json.loads(file.read_text(encoding="utf-8"))
        annotation = raw[file]["annotations"][int(target["raw_annotation_position"])]
        ids = set(annotation["behaviors"])
        require(ids == set(json.loads(r["original_native_indices"])) == set(json.loads(target["corrected_model_indices"])), "Raw/selected index mismatch")
        require({classes[i] for i in ids} == set(json.loads(r["original_labels"])), "Review class name mismatch")
        require(r["video"] == target["video"] and r["chimp_id"] == target["chimp_id"] and
                int(r["frame"]) == int(target["frame_index"]), "Review target identity mismatch")
    print(f"[2/5] PASS: {len(manifest)} public review samples aligned to raw native labels/IDs; decisions untouched.", flush=True)
    prevalence = read_csv(COUNTS / "class_prevalence.csv")
    pairs = read_csv(COUNTS / "all_pairs_long.csv")
    requested = read_csv(COUNTS / "pair_summary.csv")
    require(len(pairs) == 529 and len(prevalence) == 23, "Incomplete co-occurrence evidence")
    triples = sum({0,19,20} <= set(json.loads(r["raw_behavior_ids"])) for r in rows)
    text = ["# ChimpACT annotation-adjudication guide", "", "Version: native-policy-review-v1. Prepared 2026-10-24. "
        "This is a review aid, not a revised ethogram, automatic relabelling policy or model-derived ground truth.", "",
        "## How to use this guide", "",
        "Judge the highlighted chimp at the centre frame, using chronological context and the longer excerpt. "
        "Use the stable sample ID, chimp UUID, video, centre frame and recorded timestamp in the existing review interface. "
        "Frame 0 is valid. Do not apply a universal 25-FPS timestamp conversion. "
        "All 80 public review items were checked against their existing raw annotation pointers and corrected native labels. "
        "No reviewer decision is disclosed or reinterpreted here; no private group, ranking or score is used.", "",
        "**Keep evidence types separate:** official definitions constrain what an action means; observed co-labels describe how "
        "the training set was coded; local review safeguards below prevent unsupported additions/deletions. "
        "None of the observed frequencies is a required label-completion rule. A zero is not proof of incompatibility.", "",
        "## Sources and indexing", "",
        f"- [S1: official paper, Appendix A.1, Table A1]({SOURCE}): concise paraphrases and explicit definition conditions in each class entry.",
        "- [S2: official paper, Section 3.3](https://arxiv.org/html/2310.16447v1#S3.SS3): multi-label task; carrying/moving is illustrated.",
        "- [S3: local label co-occurrence report](data_quality/chimpact/LABEL_COOCCURRENCE_REPORT.md), with "
        "[all 529 ordered cells](data_quality/chimpact/label_cooccurrence_v1/all_pairs_long.csv) and "
        "[parent-session breakdown](data_quality/chimpact/label_cooccurrence_v1/pair_by_parent_session.csv).",
        "- [S4: corrected class order](data_quality/chimpact/full_oof_v1/class_order_v1.json) and "
        "[public review metadata](data_quality/chimpact/cleanlab_validation_v1/blinded_review_manifest.csv).", "",
        "Raw ID r = model class index r, for 0..22. action_list.txt ID = r + 1, for 1..23. "
        "Raw 0 is moving, not background. Empty [] means no annotated action; do not silently convert it to resting. "
        "POLICY_UNCERTAIN is a guide marker; ANNOTATION_POLICY_UNCERTAIN is a human-review outcome, not a 24th behaviour.", "",
        "## Review outcomes and escalation", "",
        "| Outcome | When to use | Corrected labels |", "|---|---|---|",
        "| CORRECT | Existing labels supported, with no unresolved material coding issue. | No changed labels. |",
        "| CONFIRMED_ERROR | Clear error in the highlighted chimp's annotation and a defensible replacement. | Explicit native list, including [] if justified. |",
        "| MODEL_ERROR | Labels supported; model-error hypothesis only, since predictions remain hidden. | No changed labels. |",
        "| AMBIGUOUS | Visible evidence supports competing interpretations of the behaviour. | Do not force a correction. |",
        "| INSUFFICIENT_CONTEXT | View, identity, anatomy or time context is inadequate. | Inspect longer context; otherwise defer. |",
        "| ANNOTATION_POLICY_UNCERTAIN | The action evidence can be clear but whether/how to co-code it is not resolved by the documented policy. | Leave corrected-label entry off; record alternatives in notes. |", "",
        "For the new outcome, notes are required: identify the disputed pair, visible evidence, target/partner, "
        "centre frame, relevant definition and the policy question. Suggested notes format: "
        "`native-policy-review-v1; pair=...; evidence=...; same/separate act or partner=...; unresolved rule=...`. "
        "Do not supply an automatic corrected set. A coordinator/domain expert must resolve the policy separately. "
        "This new category counts as reviewed but unresolved, not as correct or confirmed error in later analysis. "
        "It is reported separately and included in unresolved identification bounds. No real review analysis is run now.", "",
        "Existing decisions remain byte-for-byte unchanged. The guide is prospective: it does not invalidate or recategorise "
        "earlier judgments automatically. If a reviewer explicitly revisits an item, use the normal revision-checked save "
        "and note the policy version; the prior record remains in the app's backup/history. Do not selectively rewrite "
        "past judgments based on scores. Log any policy change before assessing its effect across review groups.", "",
        "## Reading the per-class evidence", "",
        "Each entry states the official definition and its explicit conditions together; no additional pairwise prohibition "
        "should be inferred when one is not stated. Typical characteristics and examples are not extra mandatory tests. "
        "The cautions are local conservative review safeguards, not claimed additional author instructions. "
        "Observed examples list the two most frequent non-self partners, plus any requested partner for that class. "
        "They are existing raw annotations, not examples adjudicated correct by this guide. "
        "Frequency = joint samples / all samples of the entry's class; sessions = distinct joint parent recordings. "
        "The 44,668 samples span 127 videos and 19 parent sessions. Adjacent rows are correlated, "
        "and parent recordings are not proof of independent behavioural episodes.", ""]
    for i, name in enumerate(classes):
        info = prevalence[i]
        require(info["action"] == name and int(info["raw_id"]) == i, "Prevalence mapping mismatch")
        text += [f"### {i}. {name}", "", f"Raw/model ID **{i}**; action_list.txt ID **{i+1}**.", "",
            f"**Official definition and explicit conditions — [S1]({SOURCE}):** {DEFINITIONS[i]}", "",
            f"**Local safeguard / overlaps not to add automatically:** {CAUTIONS[i]}", "",
            f"**Observed annotations, not rules — S3:** {int(info['sample_count']):,} positive samples across "
            f"{info['parent_sessions']} parent recording(s).", ""]
        candidates = sorted([r for r in pairs if int(r["first_raw_id"]) == i and int(r["second_raw_id"]) != i and int(r["both_count"]) > 0],
                            key=lambda r: (-int(r["both_count"]), int(r["second_raw_id"])))[:2]
        for r in requested:
            if int(r["first_raw_id"]) == i:
                add = r
            elif int(r["second_raw_id"]) == i:
                add = next(p for p in pairs if int(p["first_raw_id"]) == i and int(p["second_raw_id"]) == int(r["first_raw_id"]))
            else:
                continue
            if all(p["second_raw_id"] != add["second_raw_id"] for p in candidates):
                candidates.append(add)
        if candidates:
            for r in candidates:
                numerator, denominator = int(r["both_count"]), int(r["first_total"])
                rate = f"{100*numerator/denominator:.4f}%" if denominator else "undefined (no positives)"
                text.append(f"- With **{r['second_action']}**: {numerator:,}/{denominator:,} ({rate}), "
                            f"{r['parent_sessions_both']} joint parent session(s).")
        elif int(info["sample_count"]):
            text.append("- No non-self co-labels observed for this class in this population. This is not an exclusion rule.")
        else:
            text.append("- No official-training positives. Conditional co-occurrence is undefined, not 0%; retain the native class.")
        text.append("")
    text += ["## Decision guide for requested combinations", "",
        "Use these as evidence questions, not automatic corrected-label recipes. When a semantic condition is unclear, "
        "first distinguish AMBIGUOUS/INSUFFICIENT_CONTEXT from a genuine POLICY_UNCERTAIN coding question.", "",
        "| Combination | Conservative adjudication path | Unresolved question / guide marker |",
        "|---|---|---|",
        "| playing / touching / moving | Examine social play, target locomotion and whether contact is a separate act; animated limbs alone do not settle locomotion. Do not add a contact parent label. | POLICY_UNCERTAIN for overlapping contact or movement when label scope is undocumented; no all-three completion rule. |",
        "| embracing / touching | Check the arm embrace and whether any additional contact has a distinct partner/act. | POLICY_UNCERTAIN for whether a separate touching label is justified; do not blanket-add or blanket-delete it. |",
        "| grooming / touching | Identify groomer/recipient and the highlighted chimp's role; check additional contacts. | POLICY_UNCERTAIN when residual touching versus concurrent-act scope remains unresolved. |",
        "| nursing / touching | Identify provider/recipient and inspect breastfeeding evidence; contact alone does not establish the specific action. | POLICY_UNCERTAIN for separate touching co-coding; obscured necessary evidence instead calls for more context. |",
        "| sleeping / resting | Inspect temporal eye/posture evidence, then distinguish recognition of the state from parent-label inheritance. | POLICY_UNCERTAIN for double-coding; sleeping without resting is not automatically an omission. |",
        "| eating / manipulating object | Do not count the same food-processing act again as manipulating object. Check whether another object/act is independently present. | POLICY_UNCERTAIN for simultaneous separate-act coding, not a universal ban on both labels. |",
        "| climbing / moving | Examine the route and centre alignment, not merely body displacement. | POLICY_UNCERTAIN for mixed trajectories/transitions; zero observed joint coding does not prove incompatibility. |",
        "| carrying / moving | Check target versus passenger and transport sequence; assess visible self-locomotion independently. | POLICY_UNCERTAIN for paused episodes or coding boundaries; observed compatibility does not require moving throughout. |", "",
        "### Observed frequencies for the decision guide (not policy)", "",
        "| First | Second | Both / first total | Conditional | Joint parent sessions |",
        "|---|---|---:|---:|---:|"]
    for r in requested:
        text.append(f"| {r['first_action']} | {r['second_action']} | {int(r['both_count']):,} / {int(r['first_total']):,} | "
                    f"{float(r['conditional_second_given_first_percent']):.4f}% | {r['parent_sessions_both']} |")
    text += ["", f"The playing+touching+moving triple has **{triples}** annotated training samples; "
        "this is not evidence that all three can never coexist. Several social/touching overlaps come from just one "
        "parent session. The published residual touching definition and the observed co-labels should be brought to "
        "a domain-policy discussion, not resolved by frequencies alone. Raw labels do not identify which partner or "
        "sub-act explains a co-label, so this guide cannot infer that explanation.", "",
        "## Using the updated interface safely", "",
        "Save any current in-browser edits first. Restart the foreground review server and refresh to load the new "
        "outcome; do not reset the decision CSV or regenerate the review pack.", "", "```powershell",
        ".\\.venv\\Scripts\\python.exe -B -u data_quality/chimpact/cleanlab_validation_v1/review_server.py --port 8765", "```", "",
        "The interface remains at http://127.0.0.1:8765/. The new option requires explanatory notes and no corrected-label "
        "selection. No existing decision was rewritten, and no annotation, split, target, prediction or ranking was altered.", ""]
    before = json.loads((OUT / "protected_before.json").read_text())
    after = protected()
    require(after == before, "Protected inputs changed during preparation (possibly concurrent reviewing); investigate, do not overwrite")
    with GUIDE.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(text))
    write_json(OUT / "guide_verification.json", dict(status="PASS",created_utc=datetime.now(timezone.utc).isoformat(),
        native_classes=23,raw_model_identity_mapping=True,public_review_samples_verified=len(manifest),
        original_training_samples=44668,cooccurrence_source_cells=529,protected_files_unchanged=len(before),
        protected_sha256=after,guide_sha256=digest(GUIDE),reviewer_decisions_modified=False,
        annotations_modified=False,rankings_modified=False,real_review_outcomes_calculated=False,
        runtime_server_restarted=False,official_definition_source=SOURCE))
    print(f"[3/5] PASS: guide built with 23 definitions, safeguards and observed co-label frequencies. {len(before)} protected hashes unchanged.", flush=True)
    print(f"Guide: {GUIDE}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        write_json(OUT / "protected_before.json", protected())
        print("[1/5] Protected source/review/ranking hash snapshot recorded; no decisions changed.", flush=True)
    else:
        build()
