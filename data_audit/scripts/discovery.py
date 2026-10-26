"""Discover inputs and compare split candidates before processing the dataset."""

from __future__ import annotations

import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import AUDIT, ROOT, SPLITS, relative, write_csv, write_json


def _sets_from_csv(paths: dict[str, Path]) -> dict[str, set[str]]:
    result = defaultdict(set)
    for split, path in paths.items():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if row:
                    result[Path(row[0].replace("\\", "/")).stem].add(split)
    return result


def discover(dataset: Path) -> dict:
    """Stop on inventory ambiguity or conflicting split assignments."""
    videos = sorted(p for p in (dataset / "videos_full").rglob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm"})
    labels = sorted((dataset / "labels").rglob("*.json"))
    duplicate_names = []
    for kind, paths in (("video", videos), ("annotation", labels)):
        groups = defaultdict(list)
        for path in paths:
            groups[path.stem.casefold()].append(relative(path))
        duplicate_names.extend({"kind": kind, "stem": stem, "files": paths} for stem, paths in groups.items() if len(paths) > 1)
    vm = {p.stem: p for p in videos}
    lm = {p.stem: p for p in labels}
    unmatched = [{"kind": "annotation_without_video", "video_id": stem} for stem in sorted(lm.keys() - vm.keys())]
    unmatched += [{"kind": "video_without_annotation", "video_id": stem} for stem in sorted(vm.keys() - lm.keys())]
    write_csv(AUDIT / "manifests/missing_or_unmatched_files.csv", unmatched, ["kind", "video_id"])
    inventory = {"dataset": relative(dataset), "videos": len(videos), "annotations": len(labels), "duplicates": duplicate_names, "unmatched": unmatched}
    write_json(AUDIT / "manifests/input_inventory.json", inventory)
    if len(videos) != 163 or len(labels) != 163 or duplicate_names or unmatched:
        raise ValueError("Inventory mismatch; see input_inventory.json. No further audit was run.")

    # Discover candidates; do not silently privilege an arbitrary directory.
    csv_dirs = sorted({p.parent for p in (ROOT / "data").rglob("train_action.ava.csv") if all((p.parent / f"{split}_action.ava.csv").is_file() for split in SPLITS)})
    if len(csv_dirs) != 1:
        write_json(AUDIT / "split_reports/ambiguous_processed_paths.json", [relative(p) for p in csv_dirs])
        raise ValueError(f"Expected one processed annotation directory, found {len(csv_dirs)}.")
    csv_paths = {split: csv_dirs[0] / f"{split}_action.ava.csv" for split in SPLITS}
    sources = {"processed_csvs": _sets_from_csv(csv_paths)}
    fusion = ROOT / "notebooks/exploration/fusion_baseline.py"
    constants = {}
    # Read split literals with AST rather than importing training or third-party code.
    for node in ast.parse(fusion.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"VAL_VIDEOS", "TEST_VIDEOS"}:
                    constants[target.id] = set(ast.literal_eval(node.value))
    if set(constants) != {"VAL_VIDEOS", "TEST_VIDEOS"}:
        raise ValueError("Cannot read the project's split constants.")
    sources["fusion_definitions"] = {
        stem: {"val" if stem in constants["VAL_VIDEOS"] else "test" if stem in constants["TEST_VIDEOS"] else "train"} for stem in lm
    }
    manifests = sorted((ROOT / "notebooks/work/privi_per_chimp_classifier_artifacts").glob("*manifest.csv"))
    for path in manifests:
        mapping = defaultdict(set)
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                mapping[row["video_id"]].add(row["split"])
        sources[path.stem] = mapping
    rows = []
    conflicts = []
    splits = {}
    for stem in sorted(lm):
        values = {name: sorted(mapping.get(stem, set())) for name, mapping in sources.items()}
        flattened = {v for group in values.values() for v in group}
        agree = len(flattened) == 1 and all(len(v) == 1 for v in values.values())
        primary = values["processed_csvs"]
        if not agree or len(primary) != 1 or primary[0] not in SPLITS:
            conflicts.append(stem)
        else:
            splits[stem] = primary[0]
        rows.append({"video_id": stem, **{name: "|".join(v) for name, v in values.items()}, "sources_agree": agree, "downstream_split": primary[0] if len(primary) == 1 else "unresolved", "downstream_source": "processed_csvs_verified_against_other_candidates"})
    extra = [{"source": name, "video_id": stem} for name, mapping in sources.items() for stem in sorted(mapping.keys() - lm.keys())]
    write_csv(AUDIT / "split_reports/split_source_comparison.csv", rows)
    write_csv(AUDIT / "split_reports/extra_split_entries.csv", extra, ["source", "video_id"])
    if conflicts or extra:
        raise ValueError(f"Split-source mismatch in {len(conflicts)} videos / {len(extra)} extra entries. Stopping.")
    inventory.update({"split_counts": dict(Counter(splits.values())), "processed_dir": relative(csv_dirs[0]), "split_source": "processed_csvs_verified_against_other_candidates"})
    write_json(AUDIT / "manifests/input_inventory.json", inventory)
    return {"videos": vm, "labels": lm, "splits": splits, "csv_paths": csv_paths, "action_path": dataset / "action_list.txt", "inventory": inventory, "manifest_paths": manifests, "fusion_path": fusion}
