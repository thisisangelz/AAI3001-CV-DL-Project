"""Check the README's local references and retain compact source evidence.

No training/inference. Secret matches are recorded by location/type only.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/readme_support"
OUT.mkdir(parents=True, exist_ok=True)
DOCS = ["README.md", "docs/EXPLORATION_INDEX.md", "docs/PROJECT_EVIDENCE.md",
        "docs/REPRODUCIBILITY.md", "docs/SUBMISSION_CHECKLIST.md",
        "deployment/space/README.md", "UI/README.md"]
PATTERNS = {
    "github_token": r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "huggingface_token": r"\bhf_[A-Za-z0-9]{25,}\b",
    "aws_access_key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "private_key_header": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
}


def headings(text):
    ids, seen = [], {}
    for line in text.splitlines():
        if not re.match(r"^#{1,6} ", line):
            continue
        slug = re.sub(r"[^\w\- ]", "", re.sub(r"^#+ ", "", line).lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        ids.append(slug if not count else f"{slug}-{count}")
    ids.extend(re.findall(r'id="([^"]+)"', text))
    return ids


broken = []
for name in DOCS:
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for url in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        if re.match(r"(?:https?://|mailto:)", url):
            continue
        target, _, fragment = unquote(url).partition("#")
        target_path = (path.parent / target).resolve() if target else path
        if not target_path.exists():
            broken.append(dict(document=name, target=url, reason="missing target"))
        elif fragment and target_path.suffix == ".md" and fragment not in headings(target_path.read_text(encoding="utf-8")):
            broken.append(dict(document=name, target=url, reason="missing heading"))

tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
paths = set(tracked) | set(DOCS) | {"UI/README.md", "docs/CLASSIFIER_V3.md", "tools/audit_project_readme.py"}
findings, scanned = [], 0
for name in sorted(paths):
    path = ROOT / name
    if not path.is_file() or path.suffix.lower() not in {".md", ".py", ".ipynb", ".json", ".yml", ".yaml", ".sh", ".txt", ".js", ".html", ".csv"}:
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        continue
    scanned += 1
    for kind, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            findings.append(dict(path=name, line=text.count("\n", 0, match.start())+1, kind=kind))

source_paths = ["UI/models.json", "UI/model_adapter.py", "UI/v3_classifier.py", "UI/detector_runtime.py",
                "deployment/space/models.json", "deployment/space/stage.sh", "docs/v3_single_label_rule.md",
                "data/chimp_merge_v3/PROTOCOL.md"]
source_paths += [str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "docs/detector_metrics_review/evidence").glob("*.csv")]
notebook_names = ["classifier_v3_phase_a_cv_recordings", "classifier_v3_phase_a2_finetune_test",
                  "classifier_v3_final_test", "classifier_v3_temporal_smoothing",
                  "classifier_v3_final_test_smoothed", "privi_baseline_attentive_head_v2",
                  "privi_per_chimp_classifer", "privi_local_global_context",
                  "classifier_v3_temporal_heads", "classifier_v3_final_models"]
excerpts = []
for name in notebook_names:
    rel = "notebooks/" + name + ".ipynb"
    source_paths.append(rel)
    doc = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    cells = []
    for index, cell in enumerate(doc["cells"], 1):
        outputs = []
        for output in cell.get("outputs", []):
            plain = "".join(output.get("data", {}).get("text/plain", []))
            if plain and not plain.startswith(("<Figure", "<IPython")):
                for pattern in PATTERNS.values():
                    plain = re.sub(pattern, "[REDACTED]", plain)
                outputs.append(plain)
        if outputs:
            cells.append(dict(cell_one_based=index, execution_count=cell.get("execution_count"), outputs=outputs))
    excerpts.append(dict(notebook=rel,
                         executed_code_cells=sum(c.get("execution_count") is not None for c in doc["cells"]),
                         code_cells=sum(c["cell_type"] == "code" for c in doc["cells"]), cells=cells))

(OUT / "classifier_saved_output_excerpts.json").write_text(json.dumps(excerpts, ensure_ascii=False, indent=2), encoding="utf-8")
source_hashes = {s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sorted(set(source_paths))}
(OUT / "source_hashes.json").write_text(json.dumps(source_hashes, indent=2), encoding="utf-8")

result_path = OUT / "verification.json"
result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
result.update({
    "date": "2026-11-29", "source_commit_at_start": "6ea582e",
    "checked_documents": DOCS, "broken_local_links": broken,
    "source_hashes": "source_hashes.json", "model_training_or_inference_run": False,
    "credential_scan": {"scope": "tracked text and new documentation; known token/key patterns only; no history or unhydrated LFS object scan",
                        "files_scanned": scanned, "locations_no_secret_values": findings},
    "full_local_inference": {"verified": False, "missing_helper": "notebooks/predict_privi_raw_video.py", "missing_detector_and_final_heads": True},
    "fresh_install": {"verified": False}, "live_cloud": {"access_verified": True, "inference_verified": False, "url": "https://yanggss-cvdl.hf.space/", "record": "cloud_status.json"},
    "readme_words": len((ROOT/"README.md").read_text(encoding="utf-8").split()),
    "illustration": {"unchanged_copy": hashlib.sha256((ROOT/"docs/readme_assets/augmentation_real_cases.png").read_bytes()).hexdigest() == hashlib.sha256((ROOT/"docs/detector_metrics_review/evidence/e25_visual_examples.png").read_bytes()).hexdigest()},
})
result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"broken_local_links": broken, "credential_locations_no_values": findings,
                  "sources_hashed": len(source_hashes), "readme_words": result["readme_words"]}))
if broken or findings:
    raise SystemExit(1)

# Local reading preview; all assets/links retain repository-relative paths.
from markdown_it import MarkdownIt
markdown = (ROOT/"README.md").read_text(encoding="utf-8")
md = MarkdownIt("commonmark", {"html": True}).enable("table")
tokens, seen = md.parse(markdown), {}
for index, token in enumerate(tokens):
    if token.type == "heading_open":
        slug = re.sub(r"[^\w\- ]", "", tokens[index+1].content.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count+1
        token.attrSet("id", slug if count == 0 else f"{slug}-{count}")
body = md.renderer.render(tokens, md.options, {})
body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
css = '''body{margin:0;background:#f1f4f5;color:#223742;font:16px/1.55 "Segoe UI",Arial,sans-serif}main{max-width:1120px;margin:0 auto;padding:32px 44px 80px;background:white}h1{font-size:30px;line-height:1.25}h2{font-size:24px;margin-top:45px;padding-top:12px;border-top:2px solid #dce5e8}h3{font-size:20px;margin-top:30px}a{color:#15627a;overflow-wrap:anywhere}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45}td,th{padding:10px;border:1px solid #dce5e8;text-align:left;vertical-align:top}th{background:#e9f1f4}tr:nth-child(even){background:#f7f9fa}.scroll{overflow-x:auto;margin:20px 0}code{background:#eef3f5;font-size:.88em;overflow-wrap:anywhere}pre{padding:14px;background:#eef3f5;overflow:auto}pre code{overflow-wrap:normal}blockquote{margin:18px 0;padding:4px 18px;border-left:4px solid #91afbc;background:#f5f8f9}li{margin:6px 0}@media(max-width:700px){main{padding:20px 16px}h1{font-size:26px}}'''
preview = ROOT/"artifacts_build/readme_qa"
preview.mkdir(parents=True, exist_ok=True)
(preview/"readme_preview.html").write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><base href="../../"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Canopy README preview</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>', encoding="utf-8")
