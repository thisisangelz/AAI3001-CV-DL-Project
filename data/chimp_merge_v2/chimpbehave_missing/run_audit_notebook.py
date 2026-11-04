"""Headless authoring check for the adjacent audit notebook, using its switches.

Normal use is the cvdl Jupyter kernel. This runner executes a fresh namespace,
saves stdout/errors, and leaves the notebook's explicit full-scan switch alone.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import traceback
import time


def replace_with_retry(source, target):
    """OneDrive/Windows readers can briefly deny replacement of an open file."""
    for attempt in range(20):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


class Tee(io.StringIO):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def write(self, value):
        self.original.write(value)
        self.original.flush()
        return super().write(value)

    def flush(self):
        self.original.flush()


def main():
    folder = Path(__file__).resolve().parent
    target = folder.parent / "chimpbehave_missing_detections.ipynb"
    document = json.loads(target.read_text(encoding="utf-8"))
    previous_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    for i, cell in enumerate(document["cells"]):
        cell["id"] = hashlib.sha256((str(i) + "".join(cell["source"])).encode()).hexdigest()[:12]
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    namespace = {"__name__": "__main__", "_HEADLESS_EXECUTION": True}
    previous_cwd = Path.cwd()
    os.chdir(folder.parent)
    count = 0
    try:
        for cell in document["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            print(f"\nExecuting audit code cell {count}", flush=True)
            captured = Tee(sys.stdout)
            error = None
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                try:
                    exec(compile("".join(cell["source"]), f"audit-cell-{count}", "exec"), namespace)
                except Exception as exc:
                    error = exc
                    traceback.print_exc()
            cell["execution_count"] = count
            if captured.getvalue():
                cell["outputs"].append({"output_type": "stream", "name": "stdout",
                                        "text": captured.getvalue().splitlines(keepends=True)})
            if error:
                cell["outputs"].append({"output_type": "error", "ename": type(error).__name__,
                                        "evalue": str(error), "traceback": [str(error)]})
            if hashlib.sha256(target.read_bytes()).hexdigest() != previous_hash:
                raise RuntimeError("Notebook edited during execution; user edits preserved")
            document["metadata"]["verification_execution"] = "fresh_namespace_real_cvdl_detector_pilot"
            payload = (json.dumps(document, indent=2, ensure_ascii=True) + "\n").encode()
            temporary = folder / "_work" / "executed_notebook.ipynb.tmp"
            temporary.parent.mkdir(exist_ok=True)
            temporary.write_bytes(payload)
            replace_with_retry(temporary, target)
            previous_hash = hashlib.sha256(payload).hexdigest()
            if error:
                raise error
    finally:
        os.chdir(previous_cwd)
    # Reuse a presentation-only formatter; no merger build/inference is invoked.
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("_merge_table_presentation", folder.parent / "run_notebook.py")
    presentation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(presentation)
    document = presentation.format_saved_tables(document)
    target.write_text(json.dumps(document, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Completed all {count} audit code cells.", flush=True)


if __name__ == "__main__":
    main()
