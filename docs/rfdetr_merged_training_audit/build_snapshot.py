"""Build static navigation for the detector decision audit; never execute notebook cells."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb"
NATIVE = Path("C:/Users/tzhik/.conda/envs/cvdl/Lib/site-packages/rfdetr")
BASELINE = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/merged512_v3_draw75_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    lines = ["# Static notebook source for the decision audit", "",
             "This is a navigation snapshot, not an executable notebook. Outputs are omitted.",
             "Cell numbers are one-based; cell IDs are the notebook's stable identifiers.",
             "Source notebook: `notebooks/chimp_rfdetr_merged_training.ipynb`.", ""]
    cells = []
    for number, cell in enumerate(notebook["cells"], 1):
        source = "".join(cell.get("source", []))
        cell_id = cell.get("id", "")
        lines += [f"## Cell {number:02d} — {cell['cell_type']} — `{cell_id}`", "",
                  "````" + ("python" if cell["cell_type"] == "code" else "markdown")]
        source_line = len(lines) + 1
        lines += source.splitlines()
        lines += ["````", ""]
        info = {"number": number, "id": cell_id, "type": cell["cell_type"],
                "snapshot_source_line": source_line, "source_lines": len(source.splitlines()),
                "imports": [], "calls": []}
        if cell["cell_type"] == "code" and source.strip():
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    info["imports"].append({"line": node.lineno, "text": ast.unparse(node)})
                elif isinstance(node, ast.Call):
                    info["calls"].append({"line": node.lineno, "function": ast.unparse(node.func)})
        cells.append(info)
    (DEST / "notebook_source.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    modules = []
    for path in sorted((ROOT / "notebooks/video_pipeline").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        modules.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path),
                        "lines": len(source.splitlines()),
                        "imports": [{"line": n.lineno, "text": ast.unparse(n)} for n in tree.body
                                    if isinstance(n, (ast.Import, ast.ImportFrom))],
                        "symbols": [{"name": n.name, "kind": type(n).__name__, "line": n.lineno,
                                     "end_line": n.end_lineno} for n in tree.body
                                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]})
    native_paths = ["config.py", "_namespace.py", "detr.py", "models/_defaults.py", "models/lwdetr.py", "models/weights.py",
                    "models/criterion.py", "models/matcher.py", "models/transformer.py",
                    "models/backbone/backbone.py", "models/backbone/projector.py", "models/backbone/dinov2.py",
                    "models/backbone/dinov2_with_windowed_attn.py", "models/backbone/dinov2_configs/dinov2_small.json",
                    "datasets/coco.py", "datasets/_torchvision.py", "datasets/transforms.py",
                    "training/param_groups.py", "training/module_model.py", "training/trainer.py"]
    metadata_paths = [BASELINE / name for name in ["run_config.json", "data_counts.csv",
                      "models/rfdetr_small/training_config.json", "models/rfdetr_small/optimizer_groups.json",
                      "models/rfdetr_small/pilot_status.json"]]
    metadata_paths += [ROOT / "tools/local_batch_probe.py"]
    data = {"audit_date": "2026-11-11", "timezone": "Asia/Singapore",
            "notebook": NOTEBOOK.relative_to(ROOT).as_posix(), "sha256": sha256(NOTEBOOK),
            "cell_count": len(cells), "code_cell_count": sum(c["type"] == "code" for c in cells),
            "cells": cells, "modules": modules,
            "installed_rfdetr": {"version": "1.11.2", "root": NATIVE.as_posix(),
                                 "files": [{"path": name, "sha256": sha256(NATIVE / name)} for name in native_paths]},
            "saved_evidence": [{"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
                               for path in metadata_paths]}
    (DEST / "source_index.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    def link(match: re.Match[str]) -> str:
        token = match.group(1)
        if token.startswith("cell:"):
            cell = cells[int(token.split(":")[1]) - 1]
            path, line = DEST / "notebook_source.md", cell["snapshot_source_line"]
            label = f"cell {cell['number']:02d} ({cell['id']})"
        else:
            filename, marker = token.split("::", 1)
            if filename.startswith("native/"):
                path = NATIVE / filename[7:]
            elif filename == "baseline_config":
                path = BASELINE / "models/rfdetr_small/training_config.json"
            elif filename == "baseline_run":
                path = BASELINE / "run_config.json"
            elif filename == "optimizer_groups":
                path = BASELINE / "models/rfdetr_small/optimizer_groups.json"
            elif filename.startswith("project/"):
                path = ROOT / filename[8:]
            else:
                path = ROOT / "notebooks/video_pipeline" / filename
            found = [i for i, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if marker in text]
            if not found:
                raise ValueError(f"Missing source marker: {token}")
            line = found[0]
            label = f"{path.name}:{line}"
        return f"[{label}](<{path.as_posix()}:{line}>)"
    for report in (DEST / "decision_audit.md", DEST / "decision_register.md"):
        if report.exists():
            source = report.read_text(encoding="utf-8")
            report.write_text(re.sub(r"\[\[(.+?)\]\]", link, source), encoding="utf-8")
    print(json.dumps({"cells": len(cells), "code_cells": data["code_cell_count"],
                      "module_inventory": len(modules), "snapshot_lines": len(lines)}))


if __name__ == "__main__":
    build()
