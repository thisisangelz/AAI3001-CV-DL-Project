"""Execute ONLY appended condition-audit cells in a fresh cvdl IPython session.

Uses the installed IPython; training cells and their saved outputs remain
untouched. Refuses to overwrite a notebook edited while execution was running.
"""
from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/"notebooks/mobilenet_experiment_rankingloss.ipynb"
MARKER = "## 13. ChimpACT versus PanAf: matched-condition audit"


def main():
    original = NOTEBOOK.read_bytes()
    notebook = json.loads(original)
    start = next(i for i, c in enumerate(notebook["cells"]) if MARKER in "".join(c["source"]))
    preserved = deepcopy(notebook["cells"][:start])
    print("Starting fresh IPython session for appended cells only", flush=True)
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support
    from traitlets.config import Config
    configuration = Config(); configuration.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=configuration)
    configure_inline_support(shell, "inline")
    image_count = 0
    for i, cell in enumerate(notebook["cells"][start:], start):
        if cell["cell_type"] != "code": continue
        print(f"Executing appended cell {i}", flush=True)
        count = shell.execution_count
        with capture_output() as captured:
            result = shell.run_cell("".join(cell["source"]), store_history=True)
        error = result.error_before_exec or result.error_in_exec
        if error:
            print(captured.stdout, captured.stderr, flush=True)
            raise RuntimeError(f"Appended cell {i} failed") from error
        outputs = []
        for name, text in [("stdout", captured.stdout), ("stderr", captured.stderr)]:
            if text: outputs.append(dict(output_type="stream", name=name, text=text))
        for item in captured.outputs:
            outputs.append(dict(output_type="display_data", data=item.data, metadata=item.metadata))
            image_count += int("image/png" in item.data)
        cell["execution_count"] = count; cell["outputs"] = outputs
        print(f"Cell {i} completed; {len(outputs)} outputs", flush=True)
    assert notebook["cells"][:start] == preserved
    if image_count < 5:
        raise RuntimeError(f"Expected summary figure and four annotated cases; got {image_count} images")
    if NOTEBOOK.read_bytes() != original:
        raise RuntimeError("Notebook was edited during execution; saved outputs were not overwritten")
    temporary = NOTEBOOK.with_suffix(".ipynb.tmp")
    temporary.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    temporary.replace(NOTEBOOK)
    print(f"Saved {image_count} image outputs; preserved {start} earlier cells", flush=True)


if __name__ == "__main__":
    main()
