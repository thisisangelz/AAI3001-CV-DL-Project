"""Bounded, isolated validation of the newly appended crop experiment."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "tools"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--notebook", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--history-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        import ast
        import hashlib
        import re
        from append_context_crop_cells import CELLS, NOTEBOOK, AUDIT
        raw = NOTEBOOK.read_bytes(); text = raw.decode("utf-8"); new = json.loads(text)
        original = (AUDIT / "notebook_before_append.ipynb").read_bytes()
        old_text = original.decode("utf-8"); old = json.loads(old_text); n = len(old["cells"])
        assert new["cells"][:n] == old["cells"]
        assert new["cells"][n:] == CELLS
        assert {k: v for k, v in new.items() if k != "cells"} == {k: v for k, v in old.items() if k != "cells"}
        start = re.search(r'"cells"\s*:\s*\[', old_text).end() - 1
        _, end = json.JSONDecoder().raw_decode(old_text, start)
        assert text.startswith(old_text[:end-1].rstrip())
        for c in CELLS:
            if c["cell_type"] == "code": ast.parse("".join(c["source"]))
        audit_path = AUDIT / "append_audit.json"
        audit = json.loads(audit_path.read_text())
        audit["updated_sha256"] = hashlib.sha256(raw).hexdigest()
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("PASS: all old cells/outputs/metadata and original byte prefix preserved; new cells match the authoring source.")
        return
    from video_pipeline import rfdetr_context_crop as crop, rfdetr_baseline as rf
    from video_pipeline import rfdetr_merged as merged
    base = merged.artifact_dir(ROOT, "merged512_v3_draw75_v1")
    if args.history_only:
        import matplotlib
        matplotlib.use("Agg")
        import pandas as pd
        from IPython.display import display
        from video_pipeline.pilot import plot_pilot
        directory = merged.artifact_dir(ROOT, "context_crop_verify_" + rf.file_hash(crop.__file__)[:10])
        smoke_dir = directory.with_name(directory.name + "_smoke")
        cfg = json.loads((smoke_dir / "run_config.json").read_text())
        run = merged.make_run(smoke_dir / "models/rfdetr_small", cfg); run.inspect()
        target = directory / "notebook_plot_check"; (target / "figures").mkdir(parents=True, exist_ok=True)
        ns = dict(Path=Path, pd=pd, display=display, plot_pilot=plot_pilot, context_crop=crop,
                  CROP_DIR=target, CROP_CONFIG=cfg, CROP_BASELINE_DIR=base)
        nb = json.loads((ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb").read_text(encoding="utf-8"))
        source = "".join(next(c for c in nb["cells"] if c.get("id") == "context-crop-progress")["source"])
        with patch.object(crop, "status", return_value=run): exec(compile(source, "history_check", "exec"), ns)
        print("PASS: populated plots execute with actual resumed training history.")
        return
    protected = [base / p for p in ["run_config.json", "frame_manifest.csv", "models/rfdetr_small/last.ckpt",
                                    "models/rfdetr_small/checkpoint_best_total.pth", "models/rfdetr_small/pilot_history.csv"]]
    protected += [ROOT / "notebooks/video_pipeline" / n for n in
                  ["rfdetr_merged.py", "rfdetr_merged_data.py", "rfdetr_baseline.py", "pilot.py"]]
    before = {str(p): rf.file_hash(p) for p in protected}
    name = "context_crop_verify_" + rf.file_hash(crop.__file__)[:10]
    directory, config, rows, pretrained = crop.configure(ROOT, name=name)
    rates, preview = crop.policy_preview(rows, config["crop_policy"], 42, directory / "figures")
    print("Geometry preview:", preview, flush=True)
    print(rates.to_string(index=False), flush=True)
    if args.notebook:
        import ast
        import matplotlib
        matplotlib.use("Agg")
        notebook = ROOT / "notebooks/chimp_rfdetr_merged_training.ipynb"
        backup = ROOT / "notebooks/work/chimp_rfdetr_merged_training_artifacts/context_crop_authoring/notebook_before_append.ipynb"
        old = json.loads(backup.read_text(encoding="utf-8"))
        new = json.loads(notebook.read_text(encoding="utf-8"))
        assert new["nbformat"] == 4
        assert new["cells"][:len(old["cells"])] == old["cells"]
        assert {k: v for k, v in new.items() if k != "cells"} == {k: v for k, v in old.items() if k != "cells"}
        assert len({c["id"] for c in new["cells"]}) == len(new["cells"])
        namespace = {"__name__": "__main__"}
        for index, cell in enumerate(new["cells"][len(old["cells"]):], len(old["cells"])):
            if cell["cell_type"] != "code": continue
            code = "".join(cell["source"]); ast.parse(code)
            print("Checking appended code cell", index + 1, flush=True)
            exec(compile(code, f"notebook_cell_{index+1}", "exec"), namespace)
        smoke_dir = merged.artifact_dir(ROOT, name + "_smoke")
        if (smoke_dir / "smoke_result.json").exists():
            smoke_config = json.loads((smoke_dir / "run_config.json").read_text())
            smoke_run = merged.make_run(smoke_dir / "models/rfdetr_small", smoke_config)
            smoke_run.inspect()
            plot_namespace = {**namespace, "CROP_DIR": directory / "notebook_plot_check"}
            (plot_namespace["CROP_DIR"] / "figures").mkdir(parents=True, exist_ok=True)
            progress = next(c for c in new["cells"] if c.get("id") == "context-crop-progress")
            with patch.object(crop, "status", return_value=smoke_run):
                exec(compile("".join(progress["source"]), "progress_plot_check", "exec"), plot_namespace)
            print("PASS: populated history/plot branch checked with real smoke history.", flush=True)
        print("PASS: new notebook cells execute with all expensive actions disabled; old cells/outputs identical.", flush=True)
    if args.smoke:
        import rfdetr.training as native
        from pytorch_lightning import Callback
        from local_batch_probe import Monitor
        monitor = Monitor(); monitor.check(); monitor.start()
        started = time.monotonic()

        class Guard(Callback):
            def on_train_batch_start(self, *args): self.check()
            def on_validation_batch_start(self, *args): self.check()
            def check(self):
                monitor.check()
                if time.monotonic() - started > 600: raise RuntimeError("Verification time limit exceeded")

        original = native.build_trainer
        def guarded(*args, **kwargs):
            trainer = original(*args, **kwargs)
            trainer.callbacks.insert(0, Guard())
            return trainer
        log = directory / "native_smoke.log"
        print("Running isolated two-epoch stop/resume check; log:", log, flush=True)
        try:
            with log.open("w", encoding="utf-8") as stream, redirect_stdout(stream), redirect_stderr(stream), patch.object(native, "build_trainer", guarded):
                smoke = crop.smoke_check(ROOT, config, rows, pretrained)
        finally:
            monitor.close()
            rf.atomic_json(monitor.rows, directory / "gpu_telemetry.json")
        print("Native recovery check:", smoke, flush=True)
        if monitor.rows:
            print("Peak temperature:", max(r["temperature_c"] for r in monitor.rows), "C", flush=True)
    if not all(rf.file_hash(p) == h for p, h in before.items()): raise RuntimeError("Protected baseline changed")
    rf.atomic_json({"protected_files": before, "unchanged": True}, directory / "protected_baseline_verification.json")
    print("PASS: original helpers, baseline checkpoints, history and manifest unchanged.", flush=True)


if __name__ == "__main__": main()
