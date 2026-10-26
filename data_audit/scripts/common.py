"""Small, dependency-light helpers shared by the read-only ChimpACT audit."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "data_audit"
CLIP_RE = re.compile(r"^(?P<session>.+)_clip_(?P<start>\d+)_(?P<end>\d+)$")
SPLITS = ("train", "val", "test")


def relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """Write only inside the audit tree, including headers for empty reports."""
    path.resolve().relative_to(AUDIT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or ["status"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def write_json(path: Path, value: Any) -> None:
    path.resolve().relative_to(AUDIT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clip_info(stem: str) -> tuple[str, int | None, int | None]:
    match = CLIP_RE.fullmatch(stem)
    return (match["session"], int(match["start"]), int(match["end"])) if match else (stem, None, None)


def finite_numbers(value: Any, length: int | None = None) -> bool:
    return isinstance(value, list) and (length is None or len(value) == length) and all(
        isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in value
    )


def parse_actions(path: Path) -> dict[int, str]:
    """Read action_list's declared IDs; never shift or discard ID zero here."""
    result = {}
    for block in re.findall(r"item\s*\{(.*?)\}", path.read_text(encoding="utf-8"), re.S):
        identifier = re.search(r"\bid\s*:\s*(\d+)", block)
        name = re.search(r'\bname\s*:\s*"([^"]+)"', block)
        if not identifier or not name or int(identifier[1]) in result:
            raise ValueError("Malformed or duplicated action-list ID")
        result[int(identifier[1])] = name[1]
    if not result:
        raise ValueError("Empty action list")
    return result
