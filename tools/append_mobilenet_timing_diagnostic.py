"""Append a read-only timing report and an opt-in disposable probe."""
import ast
from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/"notebooks/mobilenet_experiment_budget.ipynb"
MARKER = "## 11. Diagnose the timing slowdown"

TEXT = '''## 11. Diagnose the timing slowdown

The 75% runs used **715 updates per epoch**, versus 954 for the full budget.
Validation remained the full 22,044 frames every epoch. Therefore a 25% cut in
training updates does not imply a 25% cut in total time.

Saved-file timestamps show that informed epochs 7–16 mostly ran about five times
slower per unit of work, including CPU post-inference work. Epochs 19–25 returned
to normal speed. A controlled disposable probe found all three samplers cost
approximately .372–.373 seconds per update under identical conditions. Exact
cached-detection CPU re-scoring took 9.9 seconds now, versus roughly 54 seconds
for that checkpoint's original post-inference phase.

This confirms lower update count but unstable execution speed, not extra training
inside informed selection. The precise historical trigger was not logged. The
approved Windows-event queries show AC power remained connected and no matching
power, driver-error or resource-exhaustion events during training. The user reports
the screen remained on. These do not establish or exclude every kind of throttling,
background load, memory pressure or notebook debugger state.

Defaults **read cached diagnostic results only**. To repeat the short test, enable
`RUN_TIMING_DIAGNOSTIC`. It uses a separate process and disposable clones of the
same trained reference model for timing only; it performs 48 tiny timing updates,
not either experiment's training. It preserves all experiment models, histories,
settings and pinned helpers. The standalone timing process does not inherit a
debugger attached to this notebook; the live trace/profile values are printed
separately below.

The common-runtime projection is an estimate from a short probe plus the same
observed fast validation cost, not a replacement for measured historical times.
It suggests roughly 16% less total work time at stable throughput. About 3.3 hours
for a continuously fast informed run is likewise a counterfactual estimate, not
the actual 8.48 hours recorded. Future trials need timestamped CPU/GPU telemetry
to identify any recurrence; the exact old cause cannot be reconstructed from
unrecorded clocks or process state.
'''

CODE = '''from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
from IPython.display import display, Image as TimingImage

RUN_TIMING_DIAGNOSTIC = False
_timing_here = Path.cwd().resolve()
_timing_project = next(p for p in (_timing_here, *_timing_here.parents)
    if (p / "tools/probe_mobilenet_budget_timing.py").exists())
_timing_pointer = _timing_project / "notebooks/work/mobilenet_experiment_budget_artifacts/budget75_seed42_v1/LATEST.json"
_timing_run = Path(json.loads(_timing_pointer.read_text(encoding="utf-8"))["directory"])
print("Live notebook tracer:", repr(sys.gettrace()))
print("Live notebook profiler:", repr(sys.getprofile()))

if RUN_TIMING_DIAGNOSTIC:
    _timing_child = subprocess.Popen([sys.executable,
        str(_timing_project / "tools/probe_mobilenet_budget_timing.py"), "--benchmark"],
        cwd=str(_timing_project), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for _timing_line in _timing_child.stdout:
            print(_timing_line, end="", flush=True)
        if _timing_child.wait() != 0:
            raise RuntimeError("Timing probe failed; experiment checkpoints were not modified.")
    except KeyboardInterrupt:
        _timing_child.terminate()
        _timing_child.wait()
        raise

_timing_reports = sorted((_timing_run / "reports/timing_diagnosis").glob("*/summary.json"),
    key=lambda p: p.stat().st_mtime_ns)
if not _timing_reports:
    raise FileNotFoundError("No saved timing probe. Enable RUN_TIMING_DIAGNOSTIC for a short test.")
_timing_dir = _timing_reports[-1].parent
print("Timing report:", _timing_dir)
display(pd.read_csv(_timing_dir / "matched_training_probe.csv").groupby("arm").agg(
    seconds_per_update=("seconds_per_update", "mean"), repeats=("repeat", "size"),
    mean_data_wait_seconds=("data_wait_seconds", "mean")).round(4))
print("Exact same cached predictions, CPU-only re-scoring:")
display(json.loads((_timing_dir / "CPU_scoring_probe.json").read_text(encoding="utf-8")))
if (_timing_dir / "slowdown_ratios.csv").exists():
    display(pd.read_csv(_timing_dir / "slowdown_ratios.csv").round(3))
if (_timing_dir / "common_runtime_projection.csv").exists():
    display(pd.read_csv(_timing_dir / "common_runtime_projection.csv").round(3))
if (_timing_dir / "timing_diagnosis.png").exists():
    display(TimingImage(filename=str(_timing_dir / "timing_diagnosis.png")))
'''


if __name__ == "__main__":
    original = NOTEBOOK.read_bytes(); notebook = json.loads(original)
    if any(MARKER in "".join(c.get("source", [])) for c in notebook["cells"]):
        raise SystemExit("Timing section already exists; existing work was not overwritten")
    ast.parse(CODE)
    preserved = deepcopy(notebook["cells"])
    notebook["cells"].extend([
        dict(cell_type="markdown", id="budget-timing-diagnostic-text-v1", metadata={}, source=TEXT.splitlines(keepends=True)),
        dict(cell_type="code", id="budget-timing-diagnostic-code-v1", metadata={}, source=CODE.splitlines(keepends=True),
             execution_count=None, outputs=[]),
    ])
    assert notebook["cells"][:-2] == preserved
    if NOTEBOOK.read_bytes() != original: raise RuntimeError("Notebook edited concurrently; nothing was written")
    temporary = NOTEBOOK.with_suffix(".ipynb.tmp")
    temporary.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
    temporary.replace(NOTEBOOK)
    print("Appended optional timing section; preserved", len(preserved), "existing cells and outputs")
