"""Safe notebook defaults plus disposable real-GPU budget recovery/report checks."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"notebooks"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import pandas as pd
    import torch
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from matplotlib_inline.backend_inline import configure_inline_support
    from traitlets.config import Config
    from video_pipeline import mobilenet_budget_experiment as budget

    configuration = Config(); configuration.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=configuration); shell.colors = "NoColor"
    configure_inline_support(shell, "inline")
    notebook = json.loads((ROOT/"notebooks/mobilenet_experiment_budget.ipynb").read_text(encoding="utf-8"))
    passed = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code": continue
        print("Checking safe default cell", index, flush=True)
        with capture_output() as output:
            result = shell.run_cell("".join(cell["source"]), store_history=False)
        error = result.error_before_exec or result.error_in_exec
        if error:
            print(output.stdout[-6000:], output.stderr[-2000:], flush=True)
            raise RuntimeError("Default cell failed: "+str(index)) from error
        passed.append(index)
    context = shell.user_ns["CONTEXT"]
    assert not any((budget.model_dir(context, arm)/"last.pt").exists() for arm in budget.ARMS), "Do not verify during real experiment training"
    original_sha = budget.bench.rf.file_hash(context["control"]/"best.pt")
    before = budget.preflight(context)
    assert before["passed"] and before["optimizer_steps"] == 0
    print("PASS real native preflight with configured workers", context["runtime"], flush=True)

    train = pd.concat([group.head(32) for _, group in context["train"].groupby("source_id")]).reset_index(drop=True)
    val_parts = []
    for _, group in context["val"].groupby("source_id"):
        positive = group.loc[group.num_chimps.gt(0)].head(2)
        other = group.loc[~group.sample_id.isin(positive.sample_id)].head(2)
        val_parts.extend([positive, other])
    val = pd.concat(val_parts).reset_index(drop=True)
    clusters = context["clusters"].loc[context["clusters"].sample_id.isin(train.sample_id)].copy()
    plan, quotas, table = budget.make_plan(train, clusters, 32)
    tiny = {**context, "train":train, "val":val, "rows":pd.concat([train, val], ignore_index=True),
        "plan":plan, "quotas":quotas, "clusters":table,
        "config":{**context["config"], "draws_per_epoch":32, "max_epochs":1},
        "budget":{**context["budget"], "epochs":1},
        "runtime":{**context["runtime"], "workers":0, "checkpoint_updates":1, "prediction_shard_frames":4}}
    identity = deepcopy(context["identity"])
    identity.update(verification_only=True, config=tiny["config"], budget=tiny["budget"], runtime=tiny["runtime"],
        plan_sha256=budget.plan_hash(plan), pool_sha256=budget.compat.pool_fingerprint(tiny["rows"]),
        train_sha256=budget.compat.pool_fingerprint(train), val_sha256=budget.compat.pool_fingerprint(val))
    tiny["identity"] = identity
    tiny["run_dir"] = context["run_dir"]/"_verification"/budget.bench.rf.digest(identity)[:12]
    budget.bench.rf.guard_config(tiny["run_dir"]/"identity.json", identity)
    initial = torch.load(context["run_dir"]/"initialisation/epoch_0000.pt", map_location="cpu", weights_only=True)
    budget.atomic_save({**initial, "run":budget._signature(tiny)}, tiny["run_dir"]/"initialisation/epoch_0000.pt")
    for arm in budget.ARMS:
        first = budget.train(tiny, arm, stop_after_updates=1)
        if not first["finished"]:
            assert first["next_draw"] == 16 and first["completed_epochs"] == 0
            pending = budget.train(tiny, arm, max_new_validation_shards=1)
            assert pending["pending_epoch"] == 1 and pending["next_draw"] == 32
            shard = tiny["run_dir"]/"predictions"/arm/"epoch_0001/val/shards/00000000.json"
            stamp = shard.stat().st_mtime_ns
            model_before = budget._recovery(tiny, arm)["weights_sha256"]
            final = budget.train(tiny, arm)
            assert final["finished"] and final["completed_epochs"] == 1
            assert budget._recovery(tiny, arm)["weights_sha256"] == model_before
            assert shard.stat().st_mtime_ns == stamp
        print("PASS real GPU update-boundary/pending-validation recovery", arm, flush=True)

    historical = budget.historical_predictions(context)
    subset = [record for record in historical if record["sample_id"] in set(val.sample_id)]
    assert len(subset) == len(val)
    with patch.object(budget, "historical_predictions", return_value=subset):
        comparison = budget.comparison(tiny, run=True)
    assert len(comparison) == 9 and set(comparison.arm) == {*budget.ARMS, "historical_control"}
    guardrails = pd.read_csv(tiny["run_dir"]/"reports/final/guardrails.csv")
    assert len(guardrails) == 6
    exported = budget.export(tiny, "budget_random", run=True)
    bundle = torch.load(exported, map_location="cpu", weights_only=False)
    adapter = budget.build_adapter(tiny, bundle["model"])
    assert not isinstance(adapter.model.roi_heads, budget.ranking.RankingRoIHeads)
    del adapter
    assert budget.bench.rf.file_hash(context["control"]/"best.pt") == original_sha
    assert not any((budget.model_dir(context, arm)/"last.pt").exists() for arm in budget.ARMS)
    report = dict(default_code_cells_passed=passed, preflight=before, tiny_directory=str(tiny["run_dir"]),
        real_GPU_recovery_both_arms=True, completed_validation_shards_reused=True,
        final_comparison_and_guardrail_exports=True, native_model_export=True,
        historical_control_unchanged=True, production_training_started=False,
        note="Disposable tiny-task scores are NOT experiment results; CPU tests separately inject KeyboardInterrupt")
    budget.atomic_json(report, context["run_dir"]/"notebook_verification.json")
    print("VERIFIED", context["run_dir"], flush=True)


if __name__ == "__main__": main()
