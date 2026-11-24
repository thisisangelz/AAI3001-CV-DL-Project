"""Validation, matched-FP reporting, stage tracing and viewing for the loss ablation.

Metrics and image/model adapters come from video_pipeline's existing benchmark.
Only this notebook's artifacts are written. GT is never an inference input.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import mobilenet_boxquality as experiment
from . import detector_benchmark as bench, detector_compat as compat
from . import detector_pipeline_audit as pipeline, detector_stage_diagnostic as stage
from .comparison import detection_ap
from .detection import box_iou_matrix, greedy_iou_match

METHODS = ("reference", *experiment.ARMS)
THRESHOLDS = (.001, .01, .025, .05, .075, .10, .15, .20, .25, .30, .35, .40, .45,
              .50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .96, .97, .98, .99,
              .995, .999, .9999, 1.000001)


def _methods(context, methods):
    selected = experiment.evaluation_methods(context) if methods is None else tuple(methods)
    bench.require(bool(selected) and len(set(selected)) == len(selected) and set(selected) <= set(METHODS),
                  "Choose unique supported evaluation methods")
    return selected


def ap_table(records, method):
    """Same COCO evaluator as the comparison notebook; all displayed AP is 0–100."""
    result = []
    for source in sorted({r["source_id"] for r in records}):
        group = [r for r in records if r["source_id"] == source]
        ap = detection_ap(group)
        result.append(dict(method=method, source=source, frames=len(group), GT=sum(len(r["gt_boxes"]) for r in group),
            **{k: 100 * ap[k] for k in ("AP50_95", "AP50", "AP75", "AR100")}))
    result.append(dict(method=method, source="source_macro", frames=len(records), GT=sum(len(r["gt_boxes"]) for r in records),
        **{k: float(np.mean([r[k] for r in result])) for k in ("AP50_95", "AP50", "AP75", "AR100")}))
    return pd.DataFrame(result)


def confidence_counts(records, thresholds=THRESHOLDS):
    """Compute the ORIGINAL greedy-IoU counts for many thresholds in one pass.

    Matching order/tie-breaks reproduce detection.greedy_iou_match exactly.
    Other correctly annotated animals remain GT, including in small-object slices.
    This is the project's operating-point metric, distinct from COCO AP matching.
    """
    thresholds = np.asarray(thresholds, dtype=float)
    totals = {source: dict(tp=np.zeros(len(thresholds)), fp=np.zeros(len(thresholds)),
                          fn=np.zeros(len(thresholds)), frames=0) for source in {r["source_id"] for r in records}}
    for record in records:
        boxes, gt = record["pred_boxes"], record["gt_boxes"]
        active = np.asarray(record["scores"])[:, None] >= thresholds[None, :]
        ious = box_iou_matrix(boxes, gt)
        used_p = np.zeros((len(boxes), len(thresholds)), dtype=bool)
        used_g = np.zeros((len(gt), len(thresholds)), dtype=bool)
        matches = np.zeros(len(thresholds))
        edges = [(float(ious[p, g]), p, g) for p, g in zip(*np.where(ious >= .5))]
        for _, p, g in sorted(edges, reverse=True):
            select = active[p] & ~used_p[p] & ~used_g[g]
            used_p[p, select] = True; used_g[g, select] = True
            matches += select
        total = totals[record["source_id"]]
        total["tp"] += matches; total["fp"] += active.sum(0) - matches
        total["fn"] += len(gt) - matches; total["frames"] += 1
    rows = []
    for source in sorted(totals):
        total = totals[source]
        for j, cutoff in enumerate(thresholds):
            tp, fp, fn = (float(total[k][j]) for k in ("tp", "fp", "fn"))
            rows.append(dict(source=source, threshold=float(cutoff), frames=total["frames"], TP=tp, FP=fp, FN=fn,
                recall50_pct=100*tp/max(tp+fn, 1), precision50_pct=100*tp/max(tp+fp, 1),
                FP_per_frame=fp/max(total["frames"], 1)))
    return pd.DataFrame(rows)


def _scope_rows(context, scope):
    bench.require(scope in {"monitor", "audit", "full_validation"}, "Unknown evaluation scope")
    return context[{"monitor": "monitor", "audit": "audit_rows", "full_validation": "val"}[scope]].reset_index(drop=True)


def _prediction_directory(context, scope, method, epoch, weight_id, rows):
    identity = dict(schema=1, run_id=context["run_id"], scope=scope, method=method,
        epoch=0 if method == "reference" else epoch, weights_sha256=weight_id,
        rows_sha256=compat.pool_fingerprint(rows), inference_config=context["config"],
        evaluation_batch=context["settings"]["evaluation_batch"], shard_frames=context["settings"]["evaluation_shard_frames"],
        evaluator_sha256=bench.rf.file_hash(__file__), native_eval_architecture=True)
    directory = context["run_dir"] / "predictions" / scope / method / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    return directory, identity


def _verify_records(records, rows):
    expected = rows.to_dict("records")
    bench.require(len(records) == len(expected), "Prediction shard has incomplete coverage")
    for record, row in zip(records, expected, strict=True):
        for key in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "width", "height", "gt_boxes"):
            bench.require(record[key] == row[key], "Prediction frame/GT mismatch: " + key)
        bench.require(len(record["pred_boxes"]) == len(record["scores"]), "Prediction arrays differ")
        for box, score in zip(record["pred_boxes"], record["scores"], strict=True):
            bench.require(len(box) == 4 and np.isfinite(box).all() and np.isfinite(score) and 0 <= score <= 1,
                          "Invalid prediction")
            bench.require(0 <= box[0] < box[2] <= row["width"] and 0 <= box[1] < box[3] <= row["height"],
                          "Prediction outside original image geometry")


def _import_reference(context, rows):
    # The old benchmark used the common non-TF32/non-deterministic-mode recipe.
    # If those global numerical settings differ now, re-infer instead of importing.
    if any(experiment.runtime_flags().values()):
        return None, None
    candidates = [context["source"] / "validation_predictions.json"]
    candidates += sorted(context["suite"].glob(
        "compatible_analysis_v1/*/models/fasterrcnn_mobile/prediction_cache/" + context["identity"]["parent_checkpoint_sha256"] + ".json"))
    for path in candidates:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text("utf-8"))
        identity = payload.get("identity", {})
        if identity.get("checkpoint") != context["identity"]["parent_checkpoint_sha256"]:
            continue
        if identity.get("config") != context["config"] or identity.get("samples") != compat.pool_fingerprint(rows):
            continue
        if identity.get("code") not in compat.hash_forms(Path(bench.__file__)).values():
            continue
        records = compat.validate_predictions(payload["records"], context["frames"])
        return records, dict(path=str(path), sha256=bench.rf.file_hash(path), native_reference_predictions_reused=True)
    return None, None


def predict(context, scope, method, *, epoch=None, adapter=None, weights_sha256=None, run=False, max_new_shards=None):
    """Resume cached validation at small shard boundaries; never train here."""
    experiment.check_context(context)
    epoch = experiment.resolve_epoch(context, epoch)
    bench.require(method in METHODS, "Unknown method")
    bench.require(max_new_shards is None or (isinstance(max_new_shards, int) and max_new_shards > 0), "Invalid shard budget")
    rows = _scope_rows(context, scope)
    owned = adapter is None
    if weights_sha256 is None:
        if method == "reference":
            weights_sha256 = context["identity"]["parent_checkpoint_sha256"]
        else:
            path = experiment.checkpoint_path(context, method, epoch)
            if not path.is_file():
                raise FileNotFoundError(f"{method}: epoch {epoch} is not committed yet")
            saved = torch.load(path, map_location="cpu", weights_only=False)
            bench.require(saved["run_id"] == context["run_id"] and saved["arm"] == method and saved["completed_epochs"] == epoch,
                          "Foreign checkpoint/epoch")
            bench.require(experiment.state_fingerprint(saved["model"]) == saved["weights_sha256"], "Checkpoint weights checksum differs")
            weights_sha256 = saved["weights_sha256"]
            del saved
    directory, identity = _prediction_directory(context, scope, method, epoch, weights_sha256, rows)
    combined = directory / "predictions.json"
    if combined.is_file():
        payload = json.loads(combined.read_text("utf-8"))
        bench.require(payload["identity"] == identity, "Combined prediction identity differs")
        _verify_records(payload["records"], rows)
        return dict(directory=directory, prediction_file=combined, records=payload["records"],
                    inference_seconds=payload["inference_seconds"], complete=True)
    if not run:
        raise FileNotFoundError(f"No completed {scope}/{method} cache; enable that evaluation phase")
    if method == "reference" and scope == "full_validation":
        records, origin = _import_reference(context, rows)
        if records is not None:
            stage._write_json(dict(identity=identity, records=records, inference_seconds=0., imported=origin), combined)
            stage._write_json(dict(complete=True, frames=len(records), imported=origin), directory / "status.json")
            return dict(directory=directory, prediction_file=combined, records=records, inference_seconds=0., complete=True)
    size = context["settings"]["evaluation_shard_frames"]
    offsets = list(range(0, len(rows), size))
    pending = [start for start in offsets if not (directory / "shards" / f"{start:08d}.json").is_file()]
    chosen = pending if max_new_shards is None else pending[:max_new_shards]
    try:
        if chosen and owned:
            adapter, actual = experiment.load_selected(context, method, epoch)
            bench.require(actual == weights_sha256, "Selected weights changed before inference")
        if chosen:
            adapter.model.eval()
        for start in tqdm(chosen, desc=f"{scope}: {method}", unit="shard"):
            part = rows.iloc[start:start+size].reset_index(drop=True)
            dataset = experiment.VerifiedFrames(part, context["config"]["resolution"], ledger=context["ledger"])
            loader = DataLoader(dataset, batch_size=context["settings"]["evaluation_batch"],
                num_workers=context["settings"]["workers"], collate_fn=bench.collate,
                generator=torch.Generator().manual_seed(context["settings"]["seed"] + 181))
            records = []
            bench.sync(context["device"]); began = time.perf_counter()
            for images, _, batch in loader:
                predictions = adapter.predict(images)
                for row, (boxes, confidence) in zip(batch, predictions, strict=True):
                    scale = np.asarray([row["width"], row["height"]]*2) / context["config"]["resolution"]
                    records.append({k: row[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "width", "height", "gt_boxes")} |
                        dict(pred_boxes=(np.asarray(boxes).reshape(-1, 4)*scale).tolist(), scores=confidence))
            bench.sync(context["device"])
            _verify_records(records, part)
            stage._write_json(dict(identity=bench.rf.digest(identity), records=records, inference_seconds=time.perf_counter()-began),
                              directory / "shards" / f"{start:08d}.json")
    finally:
        if owned:
            del adapter
            gc.collect()
            if str(context["device"]).startswith("cuda"):
                torch.cuda.empty_cache()
    records, seconds, finished = [], 0., 0
    for start in offsets:
        path = directory / "shards" / f"{start:08d}.json"
        if not path.is_file():
            continue
        saved = json.loads(path.read_text("utf-8"))
        bench.require(saved["identity"] == bench.rf.digest(identity), "Foreign validation shard")
        _verify_records(saved["records"], rows.iloc[start:start+size])
        records.extend(saved["records"]); seconds += saved["inference_seconds"]; finished += 1
    complete = finished == len(offsets)
    stage._write_json(dict(complete=complete, completed_shards=finished, selected_shards=len(offsets),
                          completed_frames=len(records), selected_frames=len(rows)), directory / "status.json")
    if complete:
        stage._write_json(dict(identity=identity, records=records, inference_seconds=seconds,
                              metadata=dict(partial_frame_coverage=scope != "full_validation", coordinates="original_pixel_xyxy", split="val")), combined)
    return dict(directory=directory, prediction_file=combined if complete else None, records=records,
                inference_seconds=seconds, complete=complete)


def matched_operating_points(sweep):
    """Freeze budgets from reference@0.90; report per-source and shared thresholds."""
    if sweep.empty or "reference" not in set(sweep.method):
        return pd.DataFrame()
    outputs = []
    for source, group in sweep.groupby("source", sort=True):
        reference = group.loc[group.method.eq("reference") & group.threshold.eq(.9)]
        budget = float(reference.iloc[0].FP_per_frame)
        for method, part in group.groupby("method", sort=False):
            allowed = part.loc[part.FP_per_frame <= budget + 1e-12]
            best = allowed.sort_values(["recall50_pct", "FP_per_frame", "threshold"], ascending=[False, True, False]).iloc[0]
            outputs.append(dict(scope="per_source", source=source, method=method, reference_FP_budget=budget,
                threshold=float(best.threshold), recall50_pct=float(best.recall50_pct), FP_per_frame=float(best.FP_per_frame),
                no_detections=bool(best.threshold > 1), grid_based=True))
    macro = sweep.groupby(["method", "threshold"], sort=False)[["recall50_pct", "FP_per_frame"]].mean().reset_index()
    budget = float(macro.loc[macro.method.eq("reference") & macro.threshold.eq(.9)].iloc[0].FP_per_frame)
    for method, part in macro.groupby("method", sort=False):
        best = part.loc[part.FP_per_frame <= budget + 1e-12].sort_values(
            ["recall50_pct", "FP_per_frame", "threshold"], ascending=[False, True, False]).iloc[0]
        outputs.append(dict(scope="shared_threshold_source_macro", source="source_macro", method=method,
            reference_FP_budget=budget, threshold=float(best.threshold), recall50_pct=float(best.recall50_pct),
            FP_per_frame=float(best.FP_per_frame), no_detections=bool(best.threshold > 1), grid_based=True))
    return pd.DataFrame(outputs)


def evaluate(context, scope="full_validation", *, epoch=None, methods=None, run=False, max_new_shards=None):
    """Evaluate available fixed-epoch checkpoints; missing/partial arms stay explicit."""
    epoch = experiment.resolve_epoch(context, epoch)
    methods = _methods(context, methods)
    metadata = experiment.comparison_metadata(context)
    bench.require(metadata["control_method"] in methods, "Include the pinned control in the evaluation methods")
    reports, metrics, sweeps, missing = {}, [], [], []
    for method in methods:
        try:
            result = predict(context, scope, method, epoch=epoch, run=run, max_new_shards=max_new_shards)
        except FileNotFoundError as error:
            print(error); missing.append(method); continue
        if not result["complete"]:
            print(method, "has a partial prediction cache; resume before comparing metrics.")
            missing.append(method); continue
        reports[method] = result
        metrics.append(ap_table(result["records"], method))
        sweep = confidence_counts(result["records"]).assign(method=method)
        sweeps.append(sweep)
    directory = context["run_dir"] / "reports" / scope / f"epoch_{epoch:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    comparison = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame()
    sweep = pd.concat(sweeps, ignore_index=True) if sweeps else pd.DataFrame()
    if not comparison.empty:
        control = comparison.loc[comparison.method.eq(metadata["control_method"])].set_index("source")
        comparison["control_method"] = metadata["control_method"]
        comparison["epochs_in_this_run"] = [0 if m == "reference" else epoch for m in comparison.method]
        if not experiment.is_epoch0(context):
            comparison["additional_epochs"] = comparison.epochs_in_this_run
        comparison["source_equivalent_epoch"] = [metadata["baseline_epoch"] if m == "reference" else
            metadata["training_start_epoch"] + epoch for m in comparison.method]
        comparison["selected_epoch"] = comparison.source_equivalent_epoch
        comparison["role"] = ["saved_baseline" if m == "reference" else
            "trained_from_original_pretrained_weights" if experiment.is_epoch0(context) else "trained_continuation"
            for m in comparison.method]
        for metric in ("AP50_95", "AP75"):
            comparison["delta_vs_control_" + metric] = [float(row[metric] - control.loc[row["source"], metric])
                if row["source"] in control.index else np.nan for row in comparison.to_dict("records")]
    operating = matched_operating_points(sweep)
    for name, table in (("comparison", comparison), ("confidence_sweep", sweep), ("matched_FP_operating_points", operating)):
        stage._write_csv(table, directory / (name + ".csv"))
    status = dict(complete=not missing, requested_methods=list(methods), available_methods=list(reports), missing_methods=missing,
                  scope=scope, epoch=epoch, same_fixed_epoch=metadata["comparison_design"] == "matched_continuations",
                  trained_methods_same_epoch=True, test_used=False, **metadata)
    if experiment.is_epoch0(context):
        selected = [experiment.selected_epoch(context, m, require_finished=False) for m in methods if m != "reference"]
        status["uses_selected_best_checkpoint"] = bool(selected) and all(e == epoch for e in selected)
    stage._write_json(status, directory / "status.json")
    stage._write_json(dict(run_id=context["run_id"], scope=scope, epoch=epoch,
                          evaluator_sha256=bench.rf.file_hash(__file__)), directory / "identity.json")
    stage._write_json({m: r["prediction_file"].relative_to(context["run_dir"]).as_posix() for m, r in reports.items()},
                      directory / "prediction_files.json")
    return dict(directory=directory, status=status, comparison=comparison, sweep=sweep, operating_points=operating,
                prediction_files={m: r["prediction_file"] for m, r in reports.items()}, reports=reports)


def load_evaluation(context, scope="full_validation", *, epoch=None):
    """Fast table-only reopening; does not load weights, predictions or images."""
    epoch = experiment.resolve_epoch(context, epoch)
    directory = context["run_dir"] / "reports" / scope / f"epoch_{epoch:04d}"
    identity = json.loads((directory / "identity.json").read_text("utf-8"))
    bench.require(identity["run_id"] == context["run_id"] and identity["epoch"] == epoch and identity["scope"] == scope,
                  "Report identity differs")
    bench.require(identity["evaluator_sha256"] == bench.rf.file_hash(__file__), "Report evaluator changed; regenerate explicitly")
    def read(name):
        try:
            return pd.read_csv(directory / (name + ".csv"))
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    return dict(directory=directory, status=json.loads((directory / "status.json").read_text("utf-8")),
        comparison=read("comparison"), sweep=read("confidence_sweep"), operating_points=read("matched_FP_operating_points"),
        prediction_files={m: context["run_dir"] / p for m, p in json.loads((directory / "prediction_files.json").read_text("utf-8")).items()},
        reports=None)


def training_plots(context):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    all_history = []
    for arm in experiment.training_arms(context):
        path = context["run_dir"] / "models" / arm / "history.csv"
        if not path.is_file() or path.stat().st_size < 3:
            continue
        h = pd.read_csv(path); all_history.append(h.assign(arm=arm))
        for ax, column in zip(axes.flat, ("chimpact_AP75", "source_macro_AP50_95", "hard_CE_reference",
                                         "loss_box_reg", "mean_positive_quality", "train_seconds")):
            ax.plot(h.epoch, h[column], "o-", label=arm)
            ax.set_title(column); ax.set_xlabel("Chimp training epoch" if experiment.is_epoch0(context) else "Continuation epoch"); ax.grid(alpha=.25); ax.legend()
    if not all_history:
        plt.close(fig); return None
    fig.suptitle("Training from original pretrained weights: full-validation AP" if experiment.is_epoch0(context) else
                 "Continuation learning curves: monitor AP is provisional; hard CE is diagnostic")
    fig.tight_layout()
    path = context["run_dir"] / "training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    stage._write_csv(pd.concat(all_history, ignore_index=True), context["run_dir"] / "training_history_all_arms.csv")
    return path


def comparison_plots(report):
    import matplotlib.pyplot as plt
    table = report["comparison"]
    if table.empty:
        return None
    sources = ("chimpact", "panaf500_chimp", "source_macro")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric in zip(axes, ("AP50_95", "AP75")):
        table.pivot(index="source", columns="method", values=metric).reindex(sources).plot.bar(ax=ax, rot=0)
        ax.set_title(metric + " (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=.25)
    fig.suptitle(report["status"]["scope"] + " — " + ("complete" if report["status"]["complete"] else "PARTIAL COMPARISON")
                 + " | control: " + report["status"]["control_method"])
    fig.tight_layout(); path = Path(report["directory"]) / "comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def pipeline_audit(context, *, epoch=None, methods=None, run=False, max_new_frames=None):
    """Reuse the exact 12F sample and tracer for each trained native architecture."""
    experiment.check_context(context)
    epoch = experiment.resolve_epoch(context, epoch)
    methods = _methods(context, methods)
    bench.require(max_new_frames is None or (isinstance(max_new_frames, int) and max_new_frames > 0), "Invalid audit frame budget")
    reports, missing = {}, []
    rows = context["audit_rows"]
    columns = ["sample_id", "source_id", "video_id", "centre_frame", "component_uid", "split", "width", "height", "gt_boxes",
               "case_id", "is_focus", "representative", "geometry_stress", "review_stress", "population_weight", *pipeline.CATEGORIES]
    fingerprints = [{k: r[k] for k in columns} | {"image_sha256": context["ledger"][r["sample_id"]]} for r in rows.to_dict("records")]
    for method in methods:
        path = None if method == "reference" else experiment.checkpoint_path(context, method, epoch)
        if path is not None and not path.is_file():
            print(method, "has no checkpoint at this epoch"); missing.append(method); continue
        if method == "reference":
            weight_id = context["identity"]["parent_checkpoint_sha256"]
        else:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            bench.require(saved["run_id"] == context["run_id"] and saved["arm"] == method and saved["completed_epochs"] == epoch,
                          "Foreign audit checkpoint/epoch")
            weight_id = saved["weights_sha256"]
            del saved
        identity = dict(schema=1, protocol="native_hooks_stratified_validation_pipeline_v1", run_id=context["run_id"],
            method=method, epoch=0 if method == "reference" else epoch, checkpoint_sha256=weight_id,
            settings=context["audit_settings"], frames=fingerprints, code=context["identity"]["code"],
            packages=context["identity"]["packages"], device=context["device"], hardware=context["identity"]["hardware"])
        report_id = bench.rf.digest(identity)
        directory = context["run_dir"] / "pipeline_audit" / f"epoch_{epoch:04d}" / method / report_id[:16]
        bench.rf.guard_config(directory / "identity.json", identity)
        pending = [r for r in rows.to_dict("records") if not pipeline._frame_path(directory, r["sample_id"]).is_file()]
        if pending and run and method == "reference" and context["audit_reference"] is not None:
            original = json.loads((context["audit_reference"] / "identity.json").read_text("utf-8"))
            same = (original["helper_sha256"] == bench.rf.file_hash(pipeline.__file__) and
                    original["stage_helper_sha256"] == bench.rf.file_hash(stage.__file__) and
                    original["packages"] == context["identity"]["packages"] and original["device"] == context["device"] and
                    original["hardware"] == context["identity"]["hardware"])
            if same:
                previous_frames = {r["sample_id"]: r for r in original["frames"]}
                for expected in fingerprints:
                    target = pipeline._frame_path(directory, expected["sample_id"])
                    if target.is_file():
                        continue
                    saved = pipeline._read_trace(pipeline._frame_path(context["audit_reference"], expected["sample_id"]), original,
                                                 previous_frames[expected["sample_id"]])
                    for key, value in expected.items():
                        bench.require(saved[key] == value, "Original audit fingerprint differs")
                    saved.update(report_id=report_id, inference_origin=dict(report_id=bench.rf.digest(original),
                                 directory=str(context["audit_reference"])))
                    stage._write_json(saved, target)
                pending = []
        adapter = None
        try:
            if pending and run:
                adapter, actual = experiment.load_selected(context, method, epoch)
                bench.require(actual == weight_id, "Audit weights changed")
                selected = pending if max_new_frames is None else pending[:max_new_frames]
                dataset = experiment.VerifiedFrames(pd.DataFrame(selected), context["config"]["resolution"], ledger=context["ledger"])
                expected_map = {r["sample_id"]: r for r in fingerprints}
                for j, row in enumerate(tqdm(selected, desc="Pipeline audit: " + method, unit="frame")):
                    image, _, _ = dataset[j]
                    trace = pipeline.trace_frame(adapter, image, row, context["audit_settings"])
                    trace.update(expected_map[row["sample_id"]]); trace["report_id"] = report_id
                    metrics, gt, pairs, events = pipeline.analyse_trace(trace, context["audit_settings"])
                    trace.update(measurements=metrics, gt_diagnostics=gt, regression_pairs=pairs, suppression_events=events)
                    stage._write_json(trace, pipeline._frame_path(directory, row["sample_id"]))
        finally:
            del adapter; gc.collect()
            if str(context["device"]).startswith("cuda"):
                torch.cuda.empty_cache()
        try:
            reports[method] = pipeline.load_report(directory)
        except FileNotFoundError:
            missing.append(method)
    output = context["run_dir"] / "pipeline_audit" / f"epoch_{epoch:04d}"
    output.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ("stage_summary", "ranking_summary", "regression_summary", "stage_losses", "category_summary", "review_queue"):
        parts = [r[name].assign(method=m) for m, r in reports.items() if not r[name].empty]
        tables[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        stage._write_csv(tables[name], output / (name + ".csv"))
    files = {}
    for method, report in reports.items():
        files[method] = report["directory"] / "final_native_floor_predictions.json"
        identity = json.loads((report["directory"] / "identity.json").read_text("utf-8"))
        candidates = []
        for expected in identity["frames"]:
            path = pipeline._frame_path(report["directory"], expected["sample_id"])
            if not path.is_file():
                continue
            record = pipeline._read_trace(path, identity, expected)
            candidates.append({k: record[k] for k in ("sample_id", "source_id", "video_id", "centre_frame", "component_uid", "width", "height", "gt_boxes")} |
                dict(pred_boxes=record["stages"]["roi_before_nms"]["boxes"], scores=record["stages"]["roi_before_nms"]["scores"]))
        target = report["directory"] / "roi_before_nms_predictions.json"
        stage._write_json(dict(metadata=dict(partial_frame_coverage=True, split="val", coordinates="original_pixel_xyxy"), records=candidates), target)
        files[method + "_pre_NMS"] = target
    status = dict(complete=not missing and all(r["status"]["complete"] for r in reports.values()), epoch=epoch,
                  available_methods=list(reports), missing_methods=missing,
                  run_id=context["run_id"], **experiment.comparison_metadata(context))
    stage._write_json(status, output / "status.json")
    stage._write_json({m: p.relative_to(context["run_dir"]).as_posix() for m, p in files.items()}, output / "prediction_files.json")
    return dict(directory=output, status=status, reports=reports, prediction_files=files, **tables)


def load_pipeline(context, *, epoch=None):
    epoch = experiment.resolve_epoch(context, epoch)
    directory = context["run_dir"] / "pipeline_audit" / f"epoch_{epoch:04d}"
    status = json.loads((directory / "status.json").read_text("utf-8"))
    result = dict(directory=directory, status=status, reports=None,
        prediction_files={m: context["run_dir"] / p for m, p in json.loads((directory / "prediction_files.json").read_text("utf-8")).items()})
    for name in ("stage_summary", "ranking_summary", "regression_summary", "stage_losses", "category_summary", "review_queue"):
        try:
            result[name] = pd.read_csv(directory / (name + ".csv"))
        except pd.errors.EmptyDataError:
            result[name] = pd.DataFrame()
    return result


def video_report(context, report):
    """Per-video AP retains ALL GT/predictions on that video's exported frames."""
    rows = []
    operating = report["operating_points"]
    for method, path in report["prediction_files"].items():
        records = json.loads(Path(path).read_text("utf-8"))["records"]
        grouped = defaultdict(list)
        for record in records:
            grouped[record["video_id"]].append(record)
        for video, records in grouped.items():
            source = records[0]["source_id"]
            chosen = operating.loc[operating.scope.eq("per_source") & operating.method.eq(method) & operating.source.eq(source)] if not operating.empty else pd.DataFrame()
            cutoff = float(chosen.iloc[0].threshold) if len(chosen) else .5
            counts = bench.detection_counts(records, cutoff)
            ap = detection_ap(records) if any(r["gt_boxes"] for r in records) else {}
            rows.append(dict(method=method, video_id=video, source_id=source, split="val", frames=len(records),
                GT=sum(len(r["gt_boxes"]) for r in records), threshold=cutoff,
                AP50_95=100*ap["AP50_95"] if ap else np.nan, AP75=100*ap["AP75"] if ap else np.nan,
                recall50_pct=100*counts["recall50"] if ap else np.nan,
                FP=counts["FP"], FN=counts["FN"], FP_per_frame=counts["FP_per_frame"]))
    table = pd.DataFrame(rows)
    stage._write_csv(table, Path(report["directory"]) / "per_video.csv")
    return table


def benchmark(context, *, epoch=None, methods=None, frames_per_source=8, repetitions=3, warmup=5):
    """Same images/device; rotate method order. Preprocessed CPU tensor -> CPU boxes."""
    experiment.check_context(context)
    epoch = experiment.resolve_epoch(context, epoch)
    methods = _methods(context, methods)
    bench.require(frames_per_source > 0 and repetitions > 0 and warmup > 0, "Invalid latency budget")
    selected = pd.concat([g.head(frames_per_source) for _, g in context["monitor"].groupby("source_id", sort=True)]).reset_index(drop=True)
    dataset = experiment.VerifiedFrames(selected, context["config"]["resolution"], ledger=context["ledger"])
    images = [dataset[i][0] for i in range(len(dataset))]
    adapters, hashes, measurements = {}, {}, []
    try:
        for method in methods:
            adapters[method], hashes[method] = experiment.load_selected(context, method, epoch)
        for repeat in range(repetitions):
            order = list(methods)[repeat % len(methods):] + list(methods)[:repeat % len(methods)]
            for method in order:
                adapter = adapters[method]
                for j in range(warmup):
                    adapter.predict(images[j % len(images)].unsqueeze(0))
                for row, image in zip(selected.to_dict("records"), images, strict=True):
                    bench.sync(context["device"]); began = time.perf_counter()
                    adapter.predict(image.unsqueeze(0)); bench.sync(context["device"])
                    measurements.append(dict(method=method, repetition=repeat+1, order=order.index(method)+1,
                        sample_id=row["sample_id"], source_id=row["source_id"], ms=1000*(time.perf_counter()-began)))
    finally:
        adapter = None
        adapters.clear(); gc.collect()
        if str(context["device"]).startswith("cuda"):
            torch.cuda.empty_cache()
    frame = pd.DataFrame(measurements)
    summary = frame.groupby("method").ms.agg(mean_ms="mean", p50_ms="median", p95_ms=lambda x: x.quantile(.95)).reset_index()
    per_repeat = frame.groupby(["method", "repetition"]).ms.agg(mean_ms="mean", p50_ms="median").reset_index()
    identity = dict(run_id=context["run_id"], epoch=epoch, weights=hashes, frames=selected.sample_id.tolist(),
        repetitions=repetitions, warmup=warmup, scope="preprocessed_CPU_tensor_H2D_native_forward_NMS_CPU_boxes; excludes_decode_resize_tracking")
    directory = context["run_dir"] / "latency" / bench.rf.digest(identity)[:16]
    bench.rf.guard_config(directory / "identity.json", identity)
    for name, table in (("measurements", frame), ("summary", summary), ("per_repetition", per_repeat)):
        stage._write_csv(table, directory / (name + ".csv"))
    return dict(directory=directory, summary=summary, per_repetition=per_repeat)


def export_weights(context, *, epoch=None, methods=None):
    """Portable native weights: no quality branch or custom inference class needed."""
    epoch = experiment.resolve_epoch(context, epoch)
    methods = experiment.training_arms(context) if methods is None else tuple(methods)
    bench.require(bool(methods) and set(methods) <= set(experiment.training_arms(context)), "Export enabled trained arms only")
    outputs = {}
    for method in methods:
        path = experiment.checkpoint_path(context, method, epoch)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        bench.require(saved["run_id"] == context["run_id"] and saved["arm"] == method, "Foreign export checkpoint")
        target = context["run_dir"] / "exports" / f"{method}_epoch_{epoch:04d}.pt"
        if not target.is_file():
            experiment.atomic_save(dict(schema=1, architecture="torchvision_fasterrcnn_mobilenet_v3_large_fpn",
                model=saved["model"], config=context["config"], method=method, epoch=epoch,
                weights_sha256=saved["weights_sha256"], run_id=context["run_id"],
                foreground_class=1, classes=["background", "chimpanzee"]), target)
        outputs[method] = target
    return outputs


def load_export(path, *, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    bench.require(saved["architecture"] == "torchvision_fasterrcnn_mobilenet_v3_large_fpn", "Unknown export architecture")
    bench.require(experiment.state_fingerprint(saved["model"]) == saved["weights_sha256"], "Export weights checksum differs")
    adapter = bench.Adapter("fasterrcnn_mobile", saved["config"], pretrained=False, device=device)
    adapter.model.load_state_dict(saved["model"], strict=True); adapter.model.eval()
    return adapter


def predict_rgb(adapter, rgb, *, confidence=.5):
    """RGB uint8 HxWx3 -> native-pixel xyxy boxes; no ground truth required."""
    rgb = np.asarray(rgb)
    bench.require(rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8, "Use an RGB uint8 HxWx3 image")
    bench.require(0 <= confidence <= 1, "Confidence must be in [0,1]")
    height, width = rgb.shape[:2]
    size = adapter.config["resolution"]
    pixels = np.array(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR), copy=True)
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().unsqueeze(0) / 255.
    boxes, scores = adapter.predict(tensor)[0]
    scaled = np.asarray(boxes).reshape(-1, 4) * np.asarray([width, height]*2) / size
    keep = [i for i, score in enumerate(scores) if score >= confidence]
    return dict(boxes=scaled[keep].tolist(), scores=[scores[i] for i in keep], labels=[1]*len(keep))


def make_viewer(context, prediction_files, *, video_id=None, frame=None):
    """Reuse the three-panel viewer/navigation, with frozen-export GT and no test UI."""
    from . import merged_video_review as review_api
    pointer = context["run_dir"] / "viewer_release"
    build = context["project"] / context["pin"]["build"]
    bench.rf.guard_config(pointer / "CURRENT.json", dict(relative_build_path=str(build)))
    frozen = context["frames"]
    allowed_videos = set(frozen.video_id)

    class FrozenReview(review_api.MergedVideoReview):
        def _filter(self, change=None):
            self.videos = [v for v in self.videos if v["video_uid"] in allowed_videos and v["split"] in {"train", "val"}]
            super()._filter(change)

        def _frames(self, video):
            selected = frozen.loc[frozen.video_id.eq(video["video_uid"])]
            by_frame = {int(r["centre_frame"]): r for r in selected.to_dict("records")}
            labels = {f: dict(boxes=r["gt_boxes"], scope="frozen_detector_export", empty=not r["gt_boxes"], quarantined=False)
                      for f, r in by_frame.items()}
            rows = [dict(video_id=video["video_uid"], centre_frame=f,
                video_path=str((context["project"] / selected.iloc[0].video_path).resolve()),
                width=video["width"], height=video["height"], split=video["split"],
                gt_boxes=by_frame[f]["gt_boxes"] if f in by_frame else None) for f in range(video["frame_count"])]
            return rows, labels

        def _open(self, change=None):
            super()._open(change)
            for player in self.players:
                player.output_dir = context["run_dir"] / "viewer_exports"
            if self.players:
                self.info.value += "<br><b>GT is from the pinned detector export; unsampled annotation frames stay unavailable.</b>"

    order = ("reference", "quality_ce", "native_ce") if context["identity"]["control_method"] == "reference" else ("native_ce", "quality_ce", "reference")
    ordered = {k: prediction_files[k] for k in order if k in prediction_files}
    ordered.update({k: v for k, v in prediction_files.items() if k not in ordered})
    review = FrozenReview(context["project"], merged_root=str(pointer), prediction_files=ordered, allow_test=False)
    review.test.disabled = True
    review_api.add_navigation(review)
    if video_id is not None:
        review.select.value = video_id
    if frame is not None and review.players:
        review.players[0].seek(frame)
    return review
