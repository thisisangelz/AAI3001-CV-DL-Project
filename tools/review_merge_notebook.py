"""Check merger notebook logic without running its input/build/export cells.

Only the split cell is executed, against an in-memory copy of the exported DB.
No video decoding, source archive access, or dataset writes are performed.
"""

import ast
import collections
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3


def main():
    notebook_path = Path("merged_chimpwatch_seed42_v1/merge_three_chimp_datasets.ipynb")
    dataset = Path("merged_chimpwatch_seed42_v1/merged_chimpwatch_seed42_v1")
    output = Path("docs/merged_chimpwatch_audit")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    for i, cell in enumerate(cells, 1):
        compile(cell, f"notebook cell {i}", "exec")
    build = json.loads((dataset / "build_record.json").read_text())
    mapping = json.loads((dataset / "label_mapping.json").read_text())
    source_db = sqlite3.connect((dataset / "dataset.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db = sqlite3.connect(":memory:")
    source_db.backup(db)
    source_db.close()
    db.row_factory = sqlite3.Row
    video_records = {r["video_key"]: dict(r) for r in db.execute("SELECT * FROM videos")}
    expected = {k: (v["split"], v["split_unit"]) for k, v in video_records.items()}
    initial = {}
    for node in ast.parse(cells[0]).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("SEED", "SPLIT_RATIOS", "CHIMPACT_UNLISTED_IS_NEGATIVE"):
                initial[name] = ast.literal_eval(node.value)
    canonical_json = lambda v: json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    namespace = {
        **initial, "db": db, "video_records": video_records,
        "defaultdict": collections.defaultdict, "Counter": collections.Counter,
        "sha256_text": lambda v: hashlib.sha256(v.encode("utf-8")).hexdigest(),
        "canonical_json": canonical_json, "json": json,
        "LABEL_NAMES": mapping["target_labels"],
        "LABEL_TO_ID": {name: i for i, name in enumerate(mapping["target_labels"])},
    }
    selected = [node for node in ast.parse(cells[2]).body if
                (isinstance(node, ast.FunctionDef) and node.name == "make_targets") or
                (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FINE_TO_SHARED"
                                                     for t in node.targets))]
    exec(compile(ast.Module(body=selected, type_ignores=[]), "target definitions", "exec"), namespace)
    target_examples = []
    for source, label in (("chimpact", "moving"), ("chimpbehave", "walking"),
                          ("panaf500_chimp", "sitting"), ("chimpbehave", "hanging")):
        targets, positives, status = namespace["make_targets"](source, [label])
        target_examples.append({"source": source, "native_label": label, "targets": targets,
                                "positive": positives, "status": status,
                                "known": sum(t >= 0 for t in targets), "negative": targets.count(0)})
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cells[4], "split cell on in-memory database", "exec"), namespace)
    mismatch = [k for k, v in video_records.items() if (v["split"], v["split_unit"]) != expected[k]]

    known_counts = collections.Counter()
    eligible_counts = collections.Counter()
    for r in db.execute("""
        SELECT v.dataset, s.targets_json, COUNT(*) AS n
        FROM samples s JOIN videos v USING(video_key)
        WHERE v.split='train' AND s.eligible_for_shared_training=1
        GROUP BY v.dataset, s.targets_json
    """):
        eligible_counts[r["dataset"]] += r["n"]
        known_counts[r["dataset"]] += r["n"] * sum(t >= 0 for t in json.loads(r["targets_json"]))

    # Compare the reader's fixed center crop with actual endpoint track boxes.
    # These are annotation-geometry checks, not pixel/visibility measurements.
    motion_counts = collections.defaultdict(collections.Counter)
    motion_examples = []
    rows = db.execute("""
        SELECT s.* FROM samples s JOIN videos v USING(video_key)
        WHERE v.dataset IN ('chimpbehave','panaf500_chimp') ORDER BY s.video_key,s.frame_index
    """)
    import itertools
    for video_key, grouped in itertools.groupby(rows, key=lambda r: r["video_key"]):
        video = video_records[video_key]
        samples = list(grouped)
        boxes = {(r["frame_index"], r["native_track_id"]): json.loads(r["bbox_json"]) for r in samples}
        width, height = video["width"], video["height"]
        for r in samples:
            if not r["eligible_for_shared_training"]:
                continue
            start = max(0, min(r["frame_index"] - 8, video["frame_count"] - 16))
            end = min(video["frame_count"] - 1, start + 15)
            x1, y1, x2, y2 = boxes[r["frame_index"], r["native_track_id"]]
            crop = [max(0, math.floor(x1)), max(0, math.floor(y1)),
                    min(width, math.ceil(x2)), min(height, math.ceil(y2))]
            fractions = []
            for frame in {start, end} - {r["frame_index"]}:
                target = boxes.get((frame, r["native_track_id"]))
                if target is None:
                    continue
                a, b, c, d = target
                a, b, c, d = max(0, a), max(0, b), min(width, c), min(height, d)
                area = max(0, c-a) * max(0, d-b)
                overlap = max(0, min(crop[2], c)-max(crop[0], a)) * max(0, min(crop[3], d)-max(crop[1], b))
                if area:
                    fractions.append((overlap/area, frame, target))
            if not fractions:
                continue
            fraction, frame, target = min(fractions, key=lambda x: x[0])
            count = motion_counts[video["dataset"]]
            count["eligible_centers_with_endpoint_annotation"] += 1
            count["endpoint_under_half_box_inside_crop"] += fraction < 0.5
            count["endpoint_zero_box_overlap"] += fraction == 0
            if fraction == 0 and len(motion_examples) < 8:
                motion_examples.append({"sample_id": r["sample_id"], "center_frame": r["frame_index"],
                                        "endpoint_frame": frame, "fixed_crop": crop,
                                        "endpoint_target_bbox": target, "retained_box_fraction": fraction})
    result = {
        "notebook_code_sha256": hashlib.sha256("\n\n".join(cells).encode("utf-8")).hexdigest(),
        "build_record_code_sha256": build["notebook_code_sha256"],
        "all_code_cells_compile": True,
        "hardcoded_notebook_path_exists": Path("notebooks/merge_three_chimp_datasets.ipynb").exists(),
        "split_replay_video_mismatches": mismatch,
        "target_examples": target_examples,
        "eligible_train_rows": dict(eligible_counts),
        "known_train_label_entries": dict(known_counts),
        "chimpact_train_row_fraction": eligible_counts["chimpact"] / sum(eligible_counts.values()),
        "chimpact_known_label_fraction": known_counts["chimpact"] / sum(known_counts.values()),
        "fixed_crop_endpoint_geometry": {k: dict(v) for k, v in motion_counts.items()},
        "fixed_crop_examples": motion_examples,
        "split_checks_from_replay": namespace["checks"],
    }
    assert result["notebook_code_sha256"] == result["build_record_code_sha256"]
    assert not mismatch
    db.close()
    output.mkdir(exist_ok=True, parents=True)
    (output / "notebook_review_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("target_examples", "fixed_crop_examples")}, indent=2))
    print("First crop example:", json.dumps(motion_examples[:1]))


if __name__ == "__main__":
    main()
