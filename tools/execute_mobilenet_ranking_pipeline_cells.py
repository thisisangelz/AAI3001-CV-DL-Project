"""Reuse the isolated IPython executor, starting at section 18 only."""
from pathlib import Path
import runpy


if __name__ == "__main__":
    module = runpy.run_path(str(Path(__file__).with_name("execute_mobilenet_condition_cells.py")))
    execute = module["main"]
    execute.__globals__["MARKER"] = "## 18. Paired pipeline audit: what did the ranking loss change?"
    execute()
