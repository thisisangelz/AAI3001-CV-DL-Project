"""Inventory cached presentation evidence without inference or training."""
import csv
import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/detector_presentation"
roots = [ROOT / "notebooks/work", ROOT / "notebooks/work2"]
images, metrics = [], []
for folder in roots:
    for path in folder.rglob("*"):
        rel = path.relative_to(ROOT).as_posix()
        if any(x in rel for x in ["_verification", "/smoke", "/_authoring", "context_crop_verify", "prototype_", "library_cache"]):
            continue
        if not any(x in rel for x in ["rfdetr", "detector_tracker", "detector_model_comparison", "mobilenet", "aug_compare", "aug_test", "chimp_aug_analysis"]):
            continue
        if path.suffix.lower() == ".png":
            try:
                with Image.open(path) as im:
                    images.append({"path": rel, "width": im.width, "height": im.height})
            except OSError:
                pass
        elif path.suffix.lower() == ".csv" and any(x in path.name for x in ["comparison", "detector", "full_validation", "full_metrics", "summary", "metrics", "operating"]):
            try:
                with path.open(encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    fields = reader.fieldnames or []
                    if not any(x.lower() in ["ap50_95", "ar100", "recall50", "source_macro_map", "recall_iou_0.5"] for x in fields):
                        continue
                    rows = list(reader)
                metrics.append({"path": rel, "fields": fields, "rows": rows})
            except (OSError, UnicodeError, csv.Error):
                pass
(DEST / "evidence_inventory.json").write_text(json.dumps({"images": images, "metrics": metrics}, indent=2), encoding="utf-8")
print(json.dumps({"image_count": len(images), "metric_files": len(metrics)}))
