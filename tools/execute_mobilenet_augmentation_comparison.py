"""Execute the analysis-only notebook with the existing cvdl IPython install.

Save each completed cell atomically, preserve user edits, and reuse helper caches
after interruption. Run only the dedicated comparison notebook.
"""
import json
from pathlib import Path
import time
import uuid
import argparse

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/mobilenet_augmentation_comparison.ipynb"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-marker", default=None)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support
    from traitlets.config import Config
    configuration = Config(); configuration.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=configuration)
    configure_inline_support(shell, "inline")
    expected = NOTEBOOK.read_bytes(); notebook = json.loads(expected)
    start = (next(i for i,c in enumerate(notebook["cells"]) if args.from_marker in "".join(c["source"]))
             if args.from_marker else 0)
    images = 0
    for i, cell in enumerate(notebook["cells"]):
        if i < start: continue
        if cell["cell_type"] != "code": continue
        print(f"Executing comparison cell {i+1}/{len(notebook['cells'])}", flush=True)
        count = shell.execution_count
        with capture_output() as captured:
            result = shell.run_cell("".join(cell["source"]), store_history=True)
        outputs = []
        for name, text in (("stdout", captured.stdout), ("stderr", captured.stderr)):
            if text: outputs.append(dict(output_type="stream", name=name, text=text))
        for item in captured.outputs:
            # IPython JSON bundles occasionally contain non-JSON scalars.
            outputs.append(dict(output_type="display_data", data=item.data, metadata=item.metadata))
            images += int("image/png" in item.data)
        error = result.error_before_exec or result.error_in_exec
        if error:
            import traceback
            outputs.append(dict(output_type="error", ename=type(error).__name__, evalue=str(error),
                                traceback=traceback.format_exception(type(error), error, error.__traceback__)))
        cell["execution_count"] = count; cell["outputs"] = outputs
        if NOTEBOOK.read_bytes() != expected:
            raise RuntimeError("Notebook edited during execution; leaving user edits intact")
        temporary = NOTEBOOK.with_name(NOTEBOOK.name + "." + uuid.uuid4().hex[:8] + ".tmp")
        temporary.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        for attempt in range(10):
            if NOTEBOOK.read_bytes() != expected:
                raise RuntimeError("Notebook edited during save retry; leaving user edits intact")
            try:
                temporary.replace(NOTEBOOK)
                break
            except PermissionError:
                if attempt == 9: raise
                time.sleep(min(.25 * (attempt+1), 2.))
        expected = NOTEBOOK.read_bytes()
        if error:
            print(captured.stdout, captured.stderr, flush=True)
            raise RuntimeError(f"Comparison cell {i+1} failed") from error
        print(f"Completed cell {i+1}; {len(outputs)} outputs", flush=True)
    print(f"Saved completed comparison notebook with {images} image outputs", flush=True)


if __name__ == "__main__": main()
