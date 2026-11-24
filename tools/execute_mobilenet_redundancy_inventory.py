"""Execute the standalone inventory notebook in a fresh, CPU-only IPython session."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    namespace = runpy.run_path(str(ROOT/"tools/execute_mobilenet_condition_cells.py"))
    execute = namespace["main"]
    execute.__globals__["NOTEBOOK"] = ROOT/"notebooks/mobilenet_training_redundancy_inventory.ipynb"
    execute.__globals__["MARKER"] = "# Training-frame redundancy inventory"
    execute()
