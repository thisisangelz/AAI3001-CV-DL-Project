"""Index saved notebook evidence without executing or modifying notebooks."""
from __future__ import annotations

import json
import argparse
import sys
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "detector_journey_audit"


def joined(value):
    return "".join(value) if isinstance(value, list) else str(value or "")


def main():
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    paths += sorted((ROOT / "notebooks" / "exploration").rglob("*.ipynb"))
    paths += sorted((ROOT / "data").glob("chimp_merge*/build_merged_dataset.ipynb"))
    evidence = []
    for path in paths:
        if ".ipynb_checkpoints" in path.parts:
            continue
        try:
            nb = json.loads(path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeError) as exc:
            evidence.append({"notebook": path.relative_to(ROOT).as_posix(), "cells": [], "read_error": str(exc)})
            continue
        cells = []
        for index, cell in enumerate(nb.get("cells", []), 1):
            source = joined(cell.get("source", ""))
            outputs = []
            images = 0
            for output in cell.get("outputs", []):
                data = output.get("data", {})
                images += int("image/png" in data or "image/jpeg" in data)
                if "text/markdown" in data:
                    outputs.append(joined(data["text/markdown"]))
                elif "text/plain" in data:
                    outputs.append(joined(data["text/plain"]))
                elif "text" in output:
                    outputs.append(joined(output["text"]))
                if output.get("output_type") == "error":
                    outputs.append(f"ERROR {output.get('ename')}: {output.get('evalue')}")
            cells.append({
                "cell": index,
                "type": cell.get("cell_type"),
                "execution_count": cell.get("execution_count"),
                "markdown": source if cell.get("cell_type") == "markdown" else None,
                "code_first_line": source.splitlines()[0] if source.splitlines() and cell.get("cell_type") == "code" else None,
                "outputs": outputs,
                "image_outputs": images,
            })
        evidence.append({"notebook": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "cells": cells})
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "notebook_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Indexed {len(evidence)} notebooks into {DEST.relative_to(ROOT)}")
    for nb in evidence:
        if " copy" in nb["notebook"]:
            continue
        headings = [f"{c['cell']}: {line}" for c in nb["cells"] for line in (c["markdown"] or "").splitlines() if line.startswith("#")]
        print(nb["notebook"])
        print("\n".join(headings))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--read", help="Substring of notebook name to inspect")
    parser.add_argument("--cells", help="Inclusive first:last cell range")
    parser.add_argument("--mode", choices=["all", "markdown", "outputs"], default="all")
    parser.add_argument("--limit", type=int, default=5000, help="Maximum characters per saved text output")
    args = parser.parse_args()
    if not args.read:
        main()
    else:
        evidence = json.loads((DEST / "notebook_evidence.json").read_text(encoding="utf-8"))
        for nb in evidence:
            if args.read not in nb["notebook"] or " copy" in nb["notebook"]:
                continue
            print(nb["notebook"], nb.get("read_error", ""))
            lo, hi = map(int, args.cells.split(":")) if args.cells else (1, 10000)
            for c in nb["cells"]:
                if not lo <= c["cell"] <= hi:
                    continue
                if args.mode != "outputs" and c["markdown"]:
                    print(f"CELL {c['cell']} MARKDOWN\n{c['markdown']}")
                if args.mode != "markdown" and c["outputs"]:
                    print(f"CELL {c['cell']} EXEC {c['execution_count']}")
                    for output in c["outputs"]:
                        if len(output) > args.limit:
                            half = args.limit // 2
                            print(output[:half] + "\n[...middle omitted...]\n" + output[-half:])
                        else:
                            print(output)
