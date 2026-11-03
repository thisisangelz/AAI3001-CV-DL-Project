"""Execute this notebook in a fresh namespace using only the standard library.

Useful for headless structural verification when Jupyter is unavailable. For
interactive rich tables and image review, open the notebook in Jupyter instead.
Code outputs/errors are saved back to this notebook; optional QA flags stay as
configured in its cells. No automatic package installation is performed.
"""
from __future__ import annotations

import contextlib
import hashlib
import html
import io
import json
import os
from pathlib import Path
import sys
import traceback


class Tee(io.StringIO):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, text):
        self.stream.write(text)
        self.stream.flush()
        return super().write(text)

    def flush(self):
        self.stream.flush()


def format_saved_tables(document):
    """Present captured list-of-dict values as HTML, without recomputing data."""
    decoder = json.JSONDecoder()
    for cell in document["cells"]:
        outputs = []
        for output in cell.get("outputs", []):
            if output.get("output_type") != "stream":
                outputs.append(output)
                continue
            text = "".join(output["text"])
            remaining = text
            while remaining:
                start = remaining.find("[\n")
                if start < 0:
                    outputs.append({**output, "text": remaining.splitlines(keepends=True)})
                    break
                try:
                    rows, end = decoder.raw_decode(remaining[start:])
                except ValueError:
                    outputs.append({**output, "text": remaining.splitlines(keepends=True)})
                    break
                if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
                    outputs.append({**output, "text": remaining.splitlines(keepends=True)})
                    break
                if start:
                    outputs.append({**output, "text": remaining[:start].splitlines(keepends=True)})
                fields = list(rows[0])
                render = ['<div style="overflow-x:auto"><table style="border-collapse:collapse;font-size:12px">', '<thead><tr>']
                render += ['<th style="padding:6px;border-bottom:2px solid #aaa">' + html.escape(k) + '</th>' for k in fields]
                render.append('</tr></thead><tbody>')
                for row in rows:
                    render.append('<tr>')
                    for field in fields:
                        value = row.get(field, "")
                        content = json.dumps(value, ensure_ascii=True, indent=2) if isinstance(value, (dict, list)) else str(value)
                        content = html.escape(content)
                        if isinstance(value, (dict, list)) or len(content) > 160:
                            content = '<details><summary>Inspect value</summary><pre>' + content + '</pre></details>'
                        render.append('<td style="padding:6px;max-width:320px;overflow-wrap:anywhere;border-bottom:1px solid #ddd">' + content + '</td>')
                    render.append('</tr>')
                render.append('</tbody></table></div>')
                outputs.append({"output_type": "display_data", "metadata": {},
                                "data": {"text/html": [''.join(render)],
                                         "text/plain": [json.dumps(rows, ensure_ascii=True, indent=2)]}})
                remaining = remaining[start + end:].lstrip("\r\n")
        if "outputs" in cell:
            cell["outputs"] = outputs
    document["metadata"]["saved_table_presentation"] = "HTML rendering of captured JSON values; no recomputation"
    return document


def run():
    notebook = Path(__file__).with_name("build_merged_dataset.ipynb")
    original = notebook.read_bytes()
    expected_hash = hashlib.sha256(original).hexdigest()
    document = json.loads(original)
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    namespace = {"__name__": "__main__"}
    count = 0
    previous_cwd = Path.cwd()
    os.chdir(notebook.parent)
    try:
        for cell in document["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            print(f"\nExecuting code cell {count}", flush=True)
            output = Tee(sys.stdout)
            error = None
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                try:
                    exec(compile("".join(cell["source"]), f"notebook-cell-{count}", "exec"), namespace)
                except Exception as exc:
                    error = exc
                    traceback.print_exc()
            cell["execution_count"] = count
            if output.getvalue():
                cell["outputs"].append({"output_type": "stream", "name": "stdout", "text": output.getvalue().splitlines(keepends=True)})
            if error:
                cell["outputs"].append({"output_type": "error", "ename": type(error).__name__,
                                        "evalue": str(error), "traceback": [str(error)]})
            if hashlib.sha256(notebook.read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError("Notebook changed during execution; user edits preserved")
            document["metadata"]["verification_execution"] = "standard_library_fresh_namespace"
            payload = (json.dumps(document, indent=2, ensure_ascii=True) + "\n").encode()
            temporary = notebook.with_suffix(".ipynb.tmp")
            temporary.write_bytes(payload)
            temporary.replace(notebook)
            expected_hash = hashlib.sha256(payload).hexdigest()
            if error:
                raise error
    finally:
        os.chdir(previous_cwd)
    document = format_saved_tables(document)
    if hashlib.sha256(notebook.read_bytes()).hexdigest() != expected_hash:
        raise RuntimeError("Notebook changed before final formatting; user edits preserved")
    notebook.write_text(json.dumps(document, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"\nCompleted all {count} code cells; executed outputs saved.", flush=True)


if __name__ == "__main__":
    run()
