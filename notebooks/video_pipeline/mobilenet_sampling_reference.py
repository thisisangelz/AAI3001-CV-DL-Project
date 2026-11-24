"""Read-only original epoch-12 reference for the existing sampling pilot.

Kept separate from the fingerprinted trainer so completed pilot work still resumes.
Both models are evaluated at the predeclared epoch, without checkpoint selection.
"""
from __future__ import annotations

import gc
from pathlib import Path

import pandas as pd
import torch

from . import mobilenet_sampling_experiment as sampling

EXPECTED_EPOCH12 = "19699015ac84d37ccf57ab61523b44582249b52a3c88633dfd701fa178c72672"
ORIGINAL_ARM = "original_source_frame"
CANDIDATE_ARM = "source_component"


def prepare(context, source, *, epoch=12):
    """Audit the retained original checkpoint without importing it into training."""
    sampling.check_context(context)
    bench, compat = sampling.bench, sampling.compat
    source = Path(source).resolve()
    bench.require(epoch == 12 and context["identity"]["phase"] == "pilot",
                  "This follow-up compares fixed epoch 12 in the existing pilot")
    checkpoint = source / "best.pt"
    bench.require(checkpoint.is_file() and bench.rf.file_hash(checkpoint) == EXPECTED_EPOCH12,
                  "Expected the retained original epoch-12 best.pt; do not use the epoch-20 continuation")
    audit = compat.audit_model(source, "fasterrcnn_mobile", context["rows"], context["pin"], context["config"])
    bench.require(audit["best_epoch"] == epoch, "Original reference is not epoch 12")
    old = pd.read_csv(source / "history.csv")
    continued = pd.read_csv(context["control"] / "history.csv")
    bench.require(old.equals(continued.iloc[:len(old)].reset_index(drop=True)),
                  "Original checkpoint history does not match the completed control's prefix")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    bench.require(saved["epoch"] == epoch and saved["signature"] == audit["signature"]
                  and saved["config"] == context["config"], "Original checkpoint metadata differs")
    state = sampling.state_hash(saved["model"])
    identity = dict(schema=1, base_run=bench.rf.digest(context["identity"]),
        checkpoint_sha256=EXPECTED_EPOCH12, weights_sha256=state, epoch=epoch,
        source_config_sha256=audit["config_sha256"], history_sha256=bench.rf.file_hash(source / "history.csv"),
        reporter_sha256=bench.rf.file_hash(Path(__file__)),
        comparison_role="historical_control_fixed_epoch_same_recipe_not_identical_execution",
        selection="fixed epoch 12 for both models; no best-checkpoint selection")
    directory = context["run_dir"] / "original_epoch12_reference" / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    sampling.atomic_json(audit, directory / "audit.json")
    return dict(source=source, checkpoint=checkpoint, epoch=epoch, state=state,
                identity=identity, run_dir=directory, audit=audit)


def _check(context, reference, through):
    sampling.check_context(context)
    bench = sampling.bench
    identity = reference["identity"]
    bench.require(through == reference["epoch"] == 12, "Use a fixed epoch-12 comparison")
    bench.require(identity["base_run"] == bench.rf.digest(context["identity"])
                  and sampling.read(reference["run_dir"] / "identity.json") == identity,
                  "Reference belongs to another pilot run; rerun section 3")
    bench.require(bench.rf.file_hash(Path(__file__)) == identity["reporter_sha256"],
                  "Reference evaluation code changed; rerun sections 1-3")
    bench.require(bench.rf.file_hash(reference["checkpoint"]) == identity["checkpoint_sha256"],
                  "Original checkpoint changed")


def _reference_predictions(context, reference, scope, rows=None):
    """Use the existing resumable predictor with an inference-only child context."""
    child = {**context, "identity": reference["identity"], "run_dir": reference["run_dir"]}
    if rows is not None:
        child[scope] = rows
    directory = child["run_dir"] / "predictions" / ORIGINAL_ARM / "epoch_0012" / scope
    count, size = len(child[scope]), context["runtime"]["prediction_shard_frames"]
    cached = all((directory / "shards" / f"{start:08d}.json").is_file() for start in range(0, count, size))
    adapter = None
    try:
        if not cached:
            saved = torch.load(reference["checkpoint"], map_location="cpu", weights_only=False)
            sampling.bench.require(sampling.state_hash(saved["model"]) == reference["state"],
                                   "Original model-state checksum differs")
            adapter = sampling.build_adapter(context, saved["model"])
            del saved
        # An adapter is supplied for uncached shards, so no training-model import occurs.
        return sampling.predict(child, ORIGINAL_ARM, 12, scope, adapter=adapter, state=reference["state"])
    finally:
        if adapter is not None:
            del adapter
            gc.collect()
            if context["device"] == "cuda":
                torch.cuda.empty_cache()


def _candidate_predictions(context, epoch, scope="val", rows=None):
    status = sampling.read(context["run_dir"] / "models" / CANDIDATE_ARM / "status.json")
    sampling.bench.require(status["completed_epochs"] >= epoch,
                           "Balanced model has not completed epoch 12. Resume section 6 first.")
    saved = sampling._epoch_payload(context, CANDIDATE_ARM, epoch)
    state = saved["weights_sha256"]
    del saved
    child = context if rows is None else {**context, scope: rows}
    return sampling.predict(child, CANDIDATE_ARM, epoch, scope, state=state)


def report(context, reference, *, through=12, run=False):
    """Full-validation AP for original epoch 12 versus balanced epoch 12."""
    _check(context, reference, through)
    path = reference["run_dir"] / "comparison.csv"
    if not run:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()
    # Check candidate completion before spending inference on the historical model.
    candidate = _candidate_predictions(context, through)
    original = _reference_predictions(context, reference, "val")
    tables = []
    for arm, predictions in [(ORIGINAL_ARM, original), (CANDIDATE_ARM, candidate)]:
        sampling.bench.require(predictions["status"]["complete"], "Finish full validation first")
        tables.append(predictions["metrics"].assign(arm=arm, phase="pilot", through_epoch=through,
            selected_epoch=through, comparison_role=reference["identity"]["comparison_role"],
            checkpoint_policy="fixed_epoch"))
    table = pd.concat(tables, ignore_index=True)
    baseline = table.loc[table.arm.eq(ORIGINAL_ARM)].set_index("source")
    for metric in ("AP50_75", "AP50_95", "AP75"):
        table["delta_vs_original_" + metric] = [r[metric] - baseline.loc[r["source"], metric]
                                                for r in table.to_dict("records")]
    old = pd.read_csv(reference["source"] / "history.csv").set_index("epoch").loc[through]
    reproduction = pd.DataFrame([dict(source=source, original_logged_AP50_95=100*old[column],
        reevaluated_AP50_95=baseline.loc[source, "AP50_95"])
        for source, column in [("chimpact", "chimpact_AP50_95"),
                               ("panaf500_chimp", "panaf500_chimp_AP50_95"),
                               ("source_macro", "source_macro_AP50_95")]])
    reproduction["difference_pp"] = reproduction.reevaluated_AP50_95 - reproduction.original_logged_AP50_95
    reproduction.to_csv(reference["run_dir"] / "original_metric_reproduction.csv", index=False)
    table.to_csv(path, index=False)
    return table


def generalisation_check(context, reference, *, through=12, run=False):
    """Same recording-balanced diagnostic and inference protocol for both models."""
    _check(context, reference, through)
    directory = reference["run_dir"] / "generalisation"
    path = directory / "gaps.csv"
    if not run:
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()
    diagnostic = context["gap_rows"]
    training_rows = diagnostic.loc[diagnostic.split.eq("train")].reset_index(drop=True)
    val_ids = set(diagnostic.loc[diagnostic.split.eq("val"), "sample_id"])
    lookup = diagnostic.set_index("sample_id").to_dict("index")
    gaps, summaries = [], []
    # Candidate first gives a useful early error if training is incomplete.
    for arm in (CANDIDATE_ARM, ORIGINAL_ARM):
        if arm == ORIGINAL_ARM:
            val = _reference_predictions(context, reference, "val")
            train = _reference_predictions(context, reference, "train_gap", training_rows)
        else:
            val = _candidate_predictions(context, through)
            train = _candidate_predictions(context, through, "train_gap", training_rows)
        records = [r.copy() for r in train["records"]] + [r.copy() for r in val["records"] if r["sample_id"] in val_ids]
        sampling.bench.require(len(records) == len(diagnostic), "Incomplete generalisation diagnostic")
        for record in records:
            record.update({k: lookup[record["sample_id"]][k] for k in ("split", "recording_group")})
        result = sampling.gap.summarise(records, threshold=.5, repeats=2000, seed=context["config"]["seed"])
        directory.mkdir(parents=True, exist_ok=True)
        result["per_recording"].to_csv(directory / (arm + "_per_recording.csv"), index=False)
        gaps.append(result["gaps"].assign(arm=arm, selected_epoch=through))
        summaries.append(result["summary"].assign(arm=arm, selected_epoch=through))
    table = pd.concat(gaps, ignore_index=True)
    baseline = table.loc[table.arm.eq(ORIGINAL_ARM)].set_index("source")
    table["delta_gap_vs_original_pp"] = [r["gap_pp"] - baseline.loc[r["source"], "gap_pp"]
                                            for r in table.to_dict("records")]
    pd.concat(summaries, ignore_index=True).to_csv(directory / "summary.csv", index=False)
    table.to_csv(path, index=False)
    return table
