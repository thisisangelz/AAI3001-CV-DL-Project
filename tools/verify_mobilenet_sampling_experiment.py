"""Verify notebook defaults and a tiny isolated GPU recovery run, not convergence."""
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))


def main():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import pandas as pd
    import torch
    from video_pipeline import mobilenet_sampling_experiment as sampling

    notebook = json.loads((ROOT / "notebooks/mobilenet_experiment_sampling.ipynb").read_text(encoding="utf-8"))
    shell = InteractiveShell.instance(); shell.colors = "NoColor"
    passed = []
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code": continue
        with capture_output() as captured:
            result = shell.run_cell("".join(cell["source"]), store_history=False)
        if result.error_before_exec or result.error_in_exec:
            print(captured.stdout[-5000:]); print(captured.stderr[-1200:])
            raise RuntimeError("Notebook cell failed: " + str(i))
        passed.append(i); print("PASS default cell", i, flush=True)
    context = shell.user_ns["CONTEXT"]
    before = sampling.bench.rf.file_hash(context["control"] / "best.pt")
    smoke = sampling.smoke_test(context)
    print("GPU SMOKE", smoke, flush=True)
    # Exercise the actual worker-import/data path on Windows without extra training.
    sampler = sampling.DrawSampler(); sampler.set(list(range(4)))
    dataset = sampling.VerifiedFrames(context["train"].iloc[:4].reset_index(drop=True), 512, context["ledger"])
    loader = sampling._loader(dataset, sampler, 2, {**context["runtime"], "workers": 2}, 123)
    try:
        worker_ids = [r["sample_id"] for _, _, rows in loader for r in rows]
        assert worker_ids == context["train"].iloc[:4].sample_id.tolist()
    finally:
        sampling._close_loader(loader)
    print("PASS Windows workers=2 ordered data loading", flush=True)

    # A separate, explicitly marked tiny task tests the real trainer/recovery path.
    train = pd.concat([g.iloc[:2] for _, g in context["train"].groupby("source_id")])
    empty = context["train"].loc[context["train"].num_chimps.eq(0)].iloc[:1]
    train = pd.concat([train, empty]).drop_duplicates("sample_id").reset_index(drop=True)
    val = pd.concat([g.iloc[:2] for _, g in context["val"].groupby("source_id")]).reset_index(drop=True)
    tiny = {**context, "config": {**context["config"], "draws_per_epoch": 32, "max_epochs": 1},
            "runtime": {**context["runtime"], "checkpoint_updates": 1}}
    tiny.update(train=train, val=val, monitor=val, rows=pd.concat([train, val], ignore_index=True),
                gap_rows=pd.concat([train, val], ignore_index=True))
    identity = deepcopy(context["identity"])
    identity.update(verification_only=True, phase="confirmation", early_stopping=True, full_validation_every=1,
        config=tiny["config"], runtime=tiny["runtime"], pool_sha256=sampling.compat.pool_fingerprint(tiny["rows"]),
        monitor_sha256=sampling.compat.pool_fingerprint(val), gap_rows_sha256=sampling.compat.pool_fingerprint(tiny["gap_rows"]))
    tiny["identity"] = identity
    tiny["run_dir"] = context["run_dir"] / "_verification" / sampling.bench.rf.digest(identity)[:12]
    sampling.bench.rf.guard_config(tiny["run_dir"] / "identity.json", identity)
    initial = torch.load(context["run_dir"] / "initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)
    initial["identity"] = sampling.bench.rf.digest(identity)
    sampling.atomic_save(initial, tiny["run_dir"] / "initialisation/epoch_0000.pt")
    one = sampling.train(tiny, "source_component", to_epoch=1, stop_after_updates=1)
    if not one["finished"]:
        assert one["next_draw"] == 16
        pending = sampling.train(tiny, "source_component", to_epoch=1, max_new_validation_shards=0)
        assert pending["pending_epoch"] == 1 and pending["next_draw"] == 32
    complete = sampling.train(tiny, "source_component", to_epoch=1)
    assert complete["finished"] and complete["completed_epochs"] == 1
    comparison = sampling.report(tiny, arms=["source_component"], through=1, run=True)
    print("PASS real GPU mid-epoch and pending-validation resume", complete, flush=True)
    assert len(comparison) == 3
    sampling.generalisation_check(tiny, arms=["source_component"], through=1, run=True)
    view = sampling.viewer(tiny, arms=["source_component"], through=1)
    view.close()
    assert sampling.bench.rf.file_hash(context["control"] / "best.pt") == before
    sampling.atomic_json(dict(default_code_cells=passed, gpu_smoke=smoke, workers2_pass=True,
        tiny_recovery_run=complete, tiny_task_directory=str(tiny["run_dir"]), historical_control_unchanged=True,
        production_training_started=False, note="Tiny verification task is not an experiment result"),
        context["run_dir"] / "notebook_verification.json")
    print("VERIFIED", context["run_dir"], flush=True)


if __name__ == "__main__": main()
