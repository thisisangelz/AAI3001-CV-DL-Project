"""Read-only native-label census. Outputs are exclusive-create, never repairs."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
BASE = OUT.parent
PROJECT = BASE.parents[1]
OOF = BASE / "full_oof_v1"
RAW = PROJECT / "data/ChimpACT_release_v1/labels"
ACTION = RAW.parent / "action_list.txt"
SPLITS = PROJECT / "data/old_stuff/ChimpACT_processed/annotations/action"
REPORT = BASE / "LABEL_COOCCURRENCE_REPORT.md"
ETHOGRAM = "https://arxiv.org/html/2310.16447v1#A1.T1"
PAIRS = [("embracing", "touching"), ("playing", "touching"),
         ("grooming", "touching"), ("being groomed", "touching"),
         ("nursing", "touching"), ("eating", "manipulating object"),
         ("sleeping", "resting"), ("playing", "moving"),
         ("carrying", "moving"), ("climbing", "moving")]


def require(value, message):
    if not value:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(name, rows, fields=None):
    path = OUT / name
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else ""


def main():
    print("[1/6] Checking native indexing and official-training membership.", flush=True)
    require(not REPORT.exists(), "Report exists; refusing overwrite")
    require(not (OUT / "pair_summary.csv").exists(), "Results already exist; refusing overwrite")
    classes = json.loads((OOF / "class_order_v1.json").read_text())["class_names"]
    entries = {}
    for block in re.findall(r"item\s*\{(.*?)\}", ACTION.read_text(), re.S):
        index = int(re.search(r"\bid\s*:\s*(\d+)", block)[1])
        require(index not in entries, "Duplicate action_list ID")
        entries[index] = re.search(r'\bname\s*:\s*"([^"]+)"', block)[1]
    require(set(entries) == set(range(1, 24)), "Expected action_list IDs 1..23")
    require(classes == [entries[i + 1] for i in range(23)], "Class-order shift")
    split_videos = {}
    for split in ("train", "val", "test"):
        with (SPLITS / f"{split}_action.ava.csv").open(newline="", encoding="utf-8-sig") as stream:
            split_videos[split] = {Path(row[0]).stem for row in csv.reader(stream) if row}
    require(not split_videos["train"] & (split_videos["val"] | split_videos["test"]), "Split overlap")
    population = read_csv(OOF / "official_training_population.csv")
    corrected = read_csv(OOF / "corrected_targets_full_v1.csv")
    require(len(population) == len(corrected) == 44668, "Population size changed")
    require([r["sample_id"] for r in population] == [r["sample_id"] for r in corrected], "Population alignment failed")
    require(len({r["sample_id"] for r in population}) == 44668, "Duplicate sample IDs")

    # Hash only for integrity, not label evidence. Do not parse predictions/flags/reviews.
    protected = set(RAW.glob("*.json")) | {ACTION, OOF / "official_training_population.csv",
        OOF / "corrected_targets_full_v1.csv", OOF / "class_order_v1.json"}
    protected.update(SPLITS.glob("*_action.ava.csv"))
    for dirname in ("cleanlab_v1", "cleanlab_threshold_diagnostic_v1", "cleanlab_validation_v1"):
        protected.update(p for p in (BASE / dirname).rglob("*") if p.is_file())
    before = {str(p.relative_to(PROJECT)): sha(p) for p in sorted(protected)}
    by_sample = {}
    by_video = {}
    raw_ordered_ids = []
    for number, video in enumerate(sorted(split_videos["train"]), 1):
        path = RAW / f"{video}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        images = {image["id"]: image for image in payload["images"]}
        require(len(images) == len(payload["images"]), "Duplicate image IDs")
        session_match = re.fullmatch(r"(.+)_clip_\d+_\d+", video)
        require(session_match is not None, "Unexpected video name")
        session = session_match[1]
        by_video[video] = session
        for position, annotation in enumerate(payload["annotations"]):
            image = images[annotation["image_id"]]
            frame_id = int(Path(image["file_name"].replace("\\", "/")).stem)
            frame = frame_id * 10
            chimp = str(annotation.get("bbox_id_ori", "")).strip() or str(annotation["bbox_id"])
            sample = f"{video}__f{frame:06d}__chimp{chimp}"
            require(sample not in by_sample, f"Ambiguous raw instance: {sample}")
            ids = annotation["behaviors"]
            require(isinstance(ids, list) and all(type(i) is int and 0 <= i < 23 for i in ids), "Invalid raw IDs")
            require(len(ids) == len(set(ids)), "Duplicate IDs inside raw annotation")
            by_sample[sample] = dict(sample_id=sample, video=video, session_id=session,
                frame_index=frame, frame_id=frame_id, chimp_id=chimp, ids=frozenset(ids),
                source_annotation=str(path), raw_annotation_position=position,
                raw_annotation_id=annotation["id"])
            raw_ordered_ids.append(sample)
        if number % 25 == 0:
            print(f"  Raw JSON verified: {number}/{len(split_videos['train'])} videos", flush=True)
    require(set(by_sample) == {r["sample_id"] for r in population}, "Raw/population mismatch")
    rows = [by_sample[r["sample_id"]] for r in population]
    for row, pop, target in zip(rows, population, corrected):
        for key in ("video", "session_id", "chimp_id"):
            require(row[key] == pop[key] == target[key], f"Metadata mismatch: {key}")
        for key in ("frame_index", "frame_id", "raw_annotation_position", "raw_annotation_id"):
            require(row[key] == int(target[key]), f"Raw target pointer mismatch: {key}")
        require(Path(row["source_annotation"]).resolve() == Path(target["source_annotation"]).resolve(), "Source path mismatch")
        require(row["ids"] == set(json.loads(target["raw_behavior_ids"])) ==
                set(json.loads(target["corrected_model_indices"])), "Corrected labels differ from raw")
        require(set(json.loads(target["corrected_action_names"])) == {classes[i] for i in row["ids"]}, "Name mapping mismatch")
    sessions = sorted({r["session_id"] for r in rows})
    require(len(sessions) == 19 and len(by_video) == 127, "Unexpected video/session coverage")
    print("[2/6] PASS: all 44,668 raw instances match corrected targets; 127 videos / 19 sessions.", flush=True)
    positives = [{r["sample_id"] for r in rows if i in r["ids"]} for i in range(23)]
    session_of = {r["sample_id"]: r["session_id"] for r in rows}
    n = len(rows)
    def session_count(samples):
        return len({session_of[sample] for sample in samples})
    def stats(a, b):
        first, second = positives[a], positives[b]
        both, only_a, only_b = first & second, first - second, second - first
        return dict(first_raw_id=a, first_model_index=a, first_action=classes[a],
            second_raw_id=b, second_model_index=b, second_action=classes[b],
            both_count=len(both), first_without_second_count=len(only_a),
            second_without_first_count=len(only_b), neither_count=n-len(first | second),
            first_total=len(first), second_total=len(second),
            conditional_second_given_first_percent=pct(len(both), len(first)),
            conditional_first_given_second_percent=pct(len(both), len(second)),
            parent_sessions_both=session_count(both), parent_sessions_first_without_second=session_count(only_a),
            parent_sessions_first=session_count(first), parent_sessions_either=session_count(first | second))
    all_pairs = [stats(a, b) for a in range(23) for b in range(23)]
    selected = [stats(classes.index(a), classes.index(b)) for a, b in PAIRS]
    matrix = [[len(positives[a] & positives[b]) for b in range(23)] for a in range(23)]
    # Independent implementation from raw row membership, not saved target matrices.
    check = [[0]*23 for _ in range(23)]
    for row in rows:
        for a in row["ids"]:
            for b in row["ids"]:
                check[a][b] += 1
    require(check == matrix, "Independent matrix reconstruction failed")
    require(all(matrix[a][b] == matrix[b][a] for a in range(23) for b in range(23)), "Non-symmetric count matrix")
    require(all(matrix[a][a] == len(positives[a]) for a in range(23)), "Diagonal prevalence mismatch")
    require(sum(map(sum, matrix)) == sum(len(r["ids"])**2 for r in rows), "Matrix mass mismatch")
    require(len(positives[0]) == 2640, "Raw ID 0 regression")
    require(sum(not r["ids"] for r in rows) == 2, "Empty-label population mismatch")
    print("[3/6] PASS: complete 23x23 matrix reconciled by independent raw-row counting.", flush=True)
    for result in selected:
        print(f"  {result['first_action']} + {result['second_action']}: both={result['both_count']}; "
              f"first without second={result['first_without_second_count']}; "
              f"P(second|first)={result['conditional_second_given_first_percent']:.4f}%; "
              f"sessions both/first={result['parent_sessions_both']}/{result['parent_sessions_first']}", flush=True)
    per_session = []
    for result in selected:
        a, b = result["first_raw_id"], result["second_raw_id"]
        for session in sessions:
            first = {s for s in positives[a] if session_of[s] == session}
            second = {s for s in positives[b] if session_of[s] == session}
            per_session.append(dict(first_action=classes[a], second_action=classes[b], session_id=session,
                first_total=len(first), second_total=len(second), both_count=len(first & second),
                first_without_second_count=len(first-second),
                conditional_second_given_first_percent=pct(len(first & second), len(first))))
    print("[4/6] Verifying protected raw files, Cleanlab artifacts and human review files remain unchanged.", flush=True)
    changes = [p for p, digest in before.items() if sha(PROJECT / p) != digest]
    require(not changes, f"Protected files changed during analysis (possibly concurrent review): {changes}")
    write_csv("pair_summary.csv", selected)
    write_csv("all_pairs_long.csv", all_pairs)
    write_csv("pair_by_parent_session.csv", per_session)
    write_csv("cooccurrence_counts_23x23.csv", [dict(action=classes[a], **dict(zip(classes,matrix[a]))) for a in range(23)])
    write_csv("conditional_percent_23x23.csv", [dict(action=classes[a], **{classes[b]: pct(matrix[a][b],len(positives[a])) for b in range(23)}) for a in range(23)])
    write_csv("cooccurrence_sessions_23x23.csv", [dict(action=classes[a], **{classes[b]: session_count(positives[a]&positives[b]) for b in range(23)}) for a in range(23)])
    write_csv("class_prevalence.csv", [dict(raw_id=a,model_class_index=a,action_list_id=a+1,action=classes[a],
        sample_count=len(positives[a]),sample_prevalence_percent=pct(len(positives[a]),n),parent_sessions=session_count(positives[a])) for a in range(23)])
    cardinality = Counter(len(r["ids"]) for r in rows)
    write_csv("label_cardinality.csv", [dict(number_of_labels=k,sample_count=v) for k,v in sorted(cardinality.items())])
    provenance = dict(created_utc=datetime.now(timezone.utc).isoformat(), samples=n,videos=len(by_video),
        parent_sessions=len(sessions),source="raw JSON behaviors, matched to existing corrected official-training population",
        mapping="raw ID r = model index r; action_list ID r+1",ethogram=ETHOGRAM,
        protected_file_count=len(before),protected_sha256=before,protected_unchanged=True,
        model_predictions_read=False,cleanlab_flags_read=False,human_decisions_used=False,
        analysis_script_sha256=sha(Path(__file__)))
    with (OUT / "provenance.json").open("x",encoding="utf-8") as stream:
        json.dump(provenance,stream,indent=2,ensure_ascii=False)
    print("[5/6] Writing report and source-linked definitions (paraphrased).", flush=True)
    report = ["# ChimpACT label co-occurrence report", "", "## Scope and verification", "",
        f"PASS: {n:,} existing official-training samples, 127 videos, 19 parent recording sessions. "
        "One sample is one annotated chimp at one annotated centre frame, not an entire clip or every decoded video frame. "
        "All labels were independently reconstructed from raw JSON and exactly matched to the existing corrected population/targets. "
        "Official train membership was checked against train_action.ava.csv; validation/test videos were excluded.", "",
        "Raw ID = model class index (0..22). action_list.txt ID = raw ID + 1 (1..23). "
        "Moving (raw 0) survives in 2,640 samples; only 2 raw samples are empty. "
        "No model probabilities, Cleanlab flags, ranking or human decisions were used as label evidence. "
        f"SHA-256 checks confirmed {len(before):,} protected files unchanged during this run. "
        "Protected Cleanlab/review artifacts were hashed only, not interpreted. Source videos were never opened or written.", "",
        "## Counting conventions", "",
        "For ordered pair (A, B): both = number containing A and B on the same chimp/centre frame. "
        "Only first = A without B; other labels may still be present. Conditional percentage = 100 × both / all A. "
        "Session counts strip the anchored _clip_<start>_<end> suffix and deduplicate parent recordings, not video clips. "
        "Both/first session counts below give co-occurrence support and denominator support separately. "
        "Parent recordings are the grouping units requested; they are not proof of independent animals or behavioural episodes. "
        "Repeated adjacent annotations are correlated, and sample-weighted percentages are not population probabilities. "
        "No confidence intervals assuming independent frames are reported.", "",
        "## Requested pairs", "",
        "| First action | Second action | Both | First without second | Second given first | Sessions: both / first |",
        "|---|---|---:|---:|---:|---:|"]
    for r in selected:
        report.append(f"| {r['first_action']} | {r['second_action']} | {r['both_count']:,} | "
            f"{r['first_without_second_count']:,} | {r['conditional_second_given_first_percent']:.4f}% | "
            f"{r['parent_sessions_both']} / {r['parent_sessions_first']} |")
    report += ["", "CSV tables also include the reverse conditional percentage, second-only/neither counts, "
        "first/second totals, first-only session counts and either-action session counts. "
        "pair_by_parent_session.csv retains all 19 sessions for every requested pair, including zero-support cells.", "",
        "## Official ethogram: relevant definitions", "",
        f"Source: [ChimpACT, Appendix A.1, Table A1]({ETHOGRAM}); concise paraphrases below, not new label rules.", "",
        "| Action | Definition summary |", "|---|---|",
        "| moving | Horizontal travel. |", "| climbing | Vertical travel. |",
        "| resting | Staying stationary. |", "| sleeping | Resting with closed eyes. |",
        "| embracing | Arm-based hugging, distinct from carrying. |",
        "| playing | Friendly physical social play. |",
        "| grooming | Cleaning another chimp's body surface. |",
        "| being groomed | Receiving that cleaning. |",
        "| nursing | Female breastfeeding an infant or juvenile. |",
        "| touching | Residual social body contact outside the other listed social categories. |",
        "| eating | Consuming or processing food. |",
        "| manipulating object | Handling inanimate objects, excluding eating. |",
        "| carrying | Transporting another chimp for over two steps. |", "",
        "### Explicit definitions versus statistical associations", "",
        "The ethogram explicitly excludes eating from manipulating object and makes touching a residual social category. "
        "Embracing is distinguished from carrying. These are definitions of a coded interaction, not proof that separate concurrent "
        "interactions/partners are impossible. It specifies neither automatic sleeping→resting label inheritance nor climbing→moving inheritance. "
        "Section 3.3 explicitly supports multi-label annotation and illustrates carrying with moving. "
        "([Official paper](https://arxiv.org/html/2310.16447v1#S3.SS3))", "",
        "## Observed conventions and limits", "",
        "Touching occurs with all five requested social labels, but embracing/touching, grooming/touching, "
        "being-groomed/touching and nursing/touching are each confined to one parent session. "
        "Their sample totals can therefore be dominated by correlated runs, not repeated evidence across sessions. "
        "The observed co-labels do not justify either globally forbidding these pairs or routinely adding touching. "
        "Sleeping/resting is almost never jointly coded (1 of 4,616 sleeping samples), despite conceptual overlap. "
        "Carrying/moving has broader joint support (112 samples across all five carrying-positive sessions).", ""]
    for r in selected:
        p = r["conditional_second_given_first_percent"]
        if r["both_count"] == 0:
            report.append(f"- {r['first_action']} + {r['second_action']}: no co-annotation observed across "
                f"{r['first_total']:,} first-action samples from {r['parent_sessions_first']} sessions. "
                "This does not establish biological impossibility, universal exclusion, or a missing annotation.")
        else:
            report.append(f"- {r['first_action']} + {r['second_action']}: {p:.4f}% of first-action samples "
                f"also contain the second label, supported by {r['parent_sessions_both']} parent recording(s). "
                "This establishes observed joint coding, not a mandatory annotation rule.")
    report += ["", "Conceptual overlap or physical contact alone does not require an additional label. "
        "In particular, a residual touching definition should not be replaced by a generic contact detector, and social playing "
        "must not be conflated with solitary object playing. Non-co-annotation can reflect coding granularity, source coverage, "
        "visibility, ambiguity or actual behaviour. This analysis cannot distinguish these causes by counts alone. "
        "Even a definition-level tension is a review question, not an automatic correction. "
        "Do not infer absent labels, train constraints or revise Cleanlab/human-review outcomes from these associations.", "",
        "## Complete matrices and reproducibility", "",
        "Supporting files are in label_cooccurrence_v1/:", "",
        "- cooccurrence_counts_23x23.csv: complete symmetric count matrix, diagonal = class prevalence.",
        "- conditional_percent_23x23.csv: row A, column B = P(B annotated | A annotated) × 100. "
        "Zero-denominator rows are blank, never fabricated zero percentages.",
        "- cooccurrence_sessions_23x23.csv: distinct parent recordings supporting each matrix cell.",
        "- all_pairs_long.csv: all 529 ordered cells with counts, conditionals and session support.",
        "- pair_summary.csv and pair_by_parent_session.csv: the 10 requested ordered pairs and session breakdowns.",
        "- class_prevalence.csv and label_cardinality.csv: denominators and empty/multi-label counts.",
        "- provenance.json: source hashes, mapping contract, source URL and analysis script hash.", "",
        "Classes with no training positives have zero count rows/columns and undefined conditional rows. "
        "These zeros do not demonstrate exclusion with any other behaviour. "
        "The script uses only Python's standard library, exclusive-create outputs and a no-overwrite guard. "
        "For an independent re-analysis, direct copies of this script to a separate output location must preserve its project path assumptions; "
        "do not overwrite these results or original artifacts.", ""]
    with REPORT.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report))
    print(f"[6/6] PASS. Report: {REPORT}", flush=True)
    print(f"CSV outputs: {OUT}; matrix 23x23 / long rows 529 / pair rows 10 / session rows 190", flush=True)


if __name__ == "__main__":
    main()
