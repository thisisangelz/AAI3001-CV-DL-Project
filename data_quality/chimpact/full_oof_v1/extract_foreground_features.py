"""Foreground-only resumable frozen-feature extraction. Never trains any head.

Run from project root: .venv/Scripts/python.exe -u -B <this script>
Benchmarks/resume-gates and the long extraction run in this SAME process.
Re-running validates committed chunks and skips their sample IDs.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
import csv
from datetime import datetime, timedelta, timezone
import gc
import io
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import full_oof as common  # Only pure preprocessing/verification helpers used.
import numpy as np
import torch

PROJECT = common.PROJECT
STORE = "features/fp16_v1"
CONFIG_NAME = STORE + "/extraction_config.json"
SEED = 20261024
CHECKPOINT_SAMPLES = 128
AUTHORIZED_MUTABLE = {"feature_coverage_before_extraction.csv", "features/extraction_progress.json"}
AUTHORIZED_NEW = {"features/full_training_features_v1.pt", "features/feature_index.csv",
                  "features/benchmark_results.json", "FULL_FEATURE_VERIFICATION_REPORT.md"}
SGT = timezone(timedelta(hours=8), "Asia/Singapore")


def require(condition, message):
    common.pilot.require(condition, message)


def target(name):
    rel = Path(name)
    require(not rel.is_absolute() and ".." not in rel.parts, "Unsafe output path")
    result = (ROOT / rel).resolve()
    require(result.is_relative_to(ROOT) and result != ROOT, "Output escapes full_oof_v1")
    normalized = result.relative_to(ROOT).as_posix()
    require(normalized.startswith(STORE + "/") or normalized in AUTHORIZED_MUTABLE | AUTHORIZED_NEW
            or normalized == "features/extraction_log.txt", "Output not in extraction-only whitelist")
    return result


def atomic(name, writer, *, replace=False, expected_bytes=None):
    result = target(name)
    if result.exists() and not replace:
        require(expected_bytes is not None and result.read_bytes() == expected_bytes,
                f"Refusing to replace an existing immutable result: {result}")
        return result
    require(not replace or name in AUTHORIZED_MUTABLE or name.startswith(STORE + "/state/"),
            "Only explicit progress/coverage state may be replaced")
    result.parent.mkdir(parents=True, exist_ok=True)
    temporary = result.with_name(result.name + "." + uuid.uuid4().hex + ".partial")
    with temporary.open("xb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, result)
    else:
        require(not result.exists(), "Concurrent output writer detected")
        temporary.rename(result)
    return result


def json_file(name, value, *, replace=False):
    data = (json.dumps(common.jsonable(value), indent=2, allow_nan=False) + "\n").encode()
    return atomic(name, lambda stream: stream.write(data), replace=replace, expected_bytes=data)


def csv_file(name, rows, *, replace=False):
    require(bool(rows), f"No CSV rows: {name}")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue().encode()
    return atomic(name, lambda output: output.write(data), replace=replace, expected_bytes=data)


def read_json(name):
    return json.loads(target(name).read_text(encoding="utf-8"))


def log(message):
    line = f"[{datetime.now(SGT).isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with target("features/extraction_log.txt").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()


@contextmanager
def foreground_lock():
    """OS advisory lock is released on interruption; no stale-PID lock removal."""
    name = target(STORE + "/state/foreground.lock")
    name.parent.mkdir(parents=True, exist_ok=True)
    with name.open("a+b") as stream:
        if name.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def load_population():
    """Validate existing corrected artifacts; do not reconstruct targets or pilot."""
    rows = common.pilot.read_csv(ROOT / "corrected_targets_full_v1.csv")
    ids = [r["sample_id"] for r in rows]
    common.pilot.verify_alignment(ids, ids)
    population = common.pilot.read_csv(ROOT / "official_training_population.csv")
    common.pilot.verify_alignment(ids, [r["sample_id"] for r in population])
    saved = torch.load(ROOT / "corrected_targets_full_v1.pt", weights_only=True, map_location="cpu")
    common.pilot.verify_alignment(ids, saved["sample_ids"])
    require(saved["class_names"] == list(common.pilot.CLASSES), "Corrected class order differs")
    require(saved["targets"].shape == (len(rows), 23), "Corrected target shape differs")
    official = common.pilot.official_videos()
    full_rows = common.pilot.read_csv(common.pilot.ARTIFACTS / "full_per_chimp_manifest.csv")
    training = {r["sample_id"]: r for r in full_rows if r["split"] == "train"}
    require(set(training) == set(ids), "Current official-training population differs")
    for i, row in enumerate(rows):
        video, frame, chimp = common.pilot.sample_identity(row["sample_id"])
        require(video in official["train"] and video not in official["val"] | official["test"], "Non-training sample")
        require((video, frame, chimp) == (row["video"], int(row["frame_index"]), row["chimp_id"]), "Identity mismatch")
        require(common.pilot.session_id(video) == row["session_id"], "Session mismatch")
        require(Path(row["source_video_path"]).is_file(), "Missing source video")
        require(np.allclose(json.loads(training[row["sample_id"]]["bbox_xyxy"]), json.loads(row["bbox_xyxy"]), atol=1e-6, rtol=0), "Crop geometry mismatch")
        require(np.array_equal(common.pilot.encode_raw(json.loads(row["raw_behavior_ids"])), saved["targets"][i].numpy()),
                "Corrected CSV/PT target alignment changed")
    del saved
    return rows


def verify_semantics(config, baseline):
    for key in ("num_frames", "temporal_window_frames", "image_size", "context_scale", "rgb", "resize",
                "normalization", "feature_layer", "pooling", "embedding_dim", "encoder", "training_mode",
                "wrapper_cfg_frames_per_clip", "checkpoint_sha256", "preprocessing_source_sha256", "vendor_source_hashes"):
        require(config.get(key) == baseline.get(key), f"Incompatible feature semantics: {key}")


def registry(rows, *, own=True):
    allowed = {r["sample_id"] for r in rows}
    mapping = {}

    def add_file(source, precision, kind, signature_key=None, signature=None):
        source = Path(source).resolve()
        value = torch.load(source, weights_only=True, map_location="cpu")
        features, ids = common.pilot.extract_features_and_ids(value)
        if signature_key:
            require(value[signature_key] == signature, f"Shard/config mismatch: {source}")
        for index, sid in enumerate(ids):
            require(sid in allowed, f"Feature outside official training: {sid}")
            require(sid not in mapping, f"INVALID_OR_AMBIGUOUS duplicate feature: {sid}")
            mapping[sid] = dict(source_file=str(source), source_row=index,
                                inference_precision=precision, feature_origin=kind)
        del value, features

    add_file(common.pilot.ARTIFACTS / "train_privi_features_fast.pt", "historical; effective FP32 per inspected code; original fingerprint unrecorded", "original_cached_training")
    baseline = json.loads((ROOT / "features/extraction_config.json").read_text())
    for source in common.shard_paths():
        add_file(source, "FP32", "previous_fp32_smoke", "extraction_config_sha256", common.pilot.sha256(ROOT / "features/extraction_config.json"))
    previous = ROOT / "gpu_benchmark_fp16_v1"
    previous_config = json.loads((previous / "benchmark_config.json").read_text())
    verify_semantics(previous_config, baseline)
    previous_result = json.loads((previous / "BENCHMARK_RESULTS.json").read_text())
    require(previous_result["status"] == "PASS" and previous_result["resume"]["status"] == "PASS", "Previous benchmark not validated")
    for batch in (2, 4):
        for source in sorted((previous / f"batch_{batch}/shards").glob("*.pt")):
            add_file(source, "FP16 autocast; FP32 storage", "previous_fp16_benchmark", "config_sha256", common.pilot.sha256(previous / "benchmark_config.json"))
    if own:
        signature = common.pilot.sha256(target(CONFIG_NAME))
        for source in sorted(target(STORE + "/chunks").glob("feature_chunk_*.pt")):
            add_file(source, "FP16 autocast; FP32 storage", "current_foreground_extraction", "extraction_config_sha256", signature)
    return mapping


def snapshot_sources(rows):
    saved = target(STORE + "/source_integrity_before.json")
    if saved.exists():
        snapshot = read_json(STORE + "/source_integrity_before.json")
        common.pilot.verify_sources(snapshot)
        return snapshot
    paths = []
    for directory in (common.pilot.ARTIFACTS, common.PILOT, PROJECT / "data_audit"):
        paths.extend(p for p in directory.rglob("*") if p.is_file())
    paths.extend(Path(r["source_annotation"]) for r in rows)
    paths.extend(Path(r["source_video_path"]) for r in rows)
    # Read-only checksums protect held-out raw files too; none are model inputs.
    paths.extend(common.pilot.RAW.glob("*.json"))
    paths.extend((PROJECT / "data/ChimpACT_release_v1/videos_full").glob("*.mp4"))
    paths.extend(common.pilot.SPLITS.glob("*_action.ava.csv"))
    paths.extend([common.CHECKPOINT, common.pilot.ACTION_LIST, PROJECT / "PRE_CLEANLAB_FEASIBILITY_REPORT.md"])
    # Existing working artifacts are protected too, except explicitly refreshed state.
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if not rel.startswith(STORE + "/") and rel not in AUTHORIZED_MUTABLE | AUTHORIZED_NEW and rel != "features/extraction_log.txt":
            paths.append(p)
    log(f"Hashing protected sources/videos/pilot/audits ({len(set(paths)):,} files); no audit stages are being rerun.")
    snapshot = common.pilot.snapshot_sources(paths)
    json_file(STORE + "/source_integrity_before.json", snapshot)
    return snapshot


def save_chunk(ids, features, run_id):
    require(ids and len(set(ids)) == len(ids), "Empty/duplicate chunk IDs")
    matrix = torch.cat(features).float().cpu()
    require(matrix.shape == (len(ids), 1024) and torch.isfinite(matrix).all(), "Invalid chunk embeddings")
    name = STORE + "/chunks/feature_chunk_" + uuid.uuid4().hex + ".pt"
    value = dict(sample_ids=list(ids), features=matrix,
                 extraction_config_sha256=common.pilot.sha256(target(CONFIG_NAME)), run_id=run_id)
    source = atomic(name, lambda stream: torch.save(value, stream))
    # Read back a new committed chunk before reporting it as complete.
    check = torch.load(source, weights_only=True, map_location="cpu")
    require(check["sample_ids"] == ids and torch.equal(check["features"], matrix), "Chunk read-back mismatch")
    json_file(name + ".sha256.json", dict(sha256=common.pilot.sha256(source), samples=len(ids)))
    return source


def verify_chunk_hashes():
    for p in target(STORE + "/chunks").glob("feature_chunk_*.pt"):
        checksum = json.loads(Path(str(p)+".sha256.json").read_text()) if Path(str(p)+".sha256.json").exists() else None
        # A crash between atomic PT commit and checksum commit is recoverable:
        # the complete PT must still pass strict config, IDs, dimensions/finite checks.
        if checksum is not None:
            require(common.pilot.sha256(p) == checksum["sha256"], f"Chunk checksum changed: {p}")


def load_model(run_id):
    require(torch.cuda.is_available(), "CUDA unavailable; refusing an implicit environment change")
    sys.path.insert(0, str(PROJECT / "notebooks/privi-main"))
    from privi.backbones.vjepa import VJEPA
    torch.manual_seed(42)
    torch.cuda.synchronize()
    start = time.perf_counter()
    captured = io.StringIO()
    with redirect_stdout(captured):
        model = VJEPA(dict(pretrained_path=str(common.CHECKPOINT), training_mode="frozen", out_layers=[23], dtype="float16"), device="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    require(not model.encoder.training and not any(p.requires_grad for p in model.parameters()), "Backbone not frozen/eval")
    require(model.mixed_precision and model.dtype == torch.float16, "FP16 not actually enabled")
    atomic(STORE + f"/runs/{run_id}/model_initialization.txt", lambda stream: stream.write(captured.getvalue().encode()))
    return model, seconds


class Extraction:
    def __init__(self, rows, existing, run_id):
        self.rows, self.run_id = rows, run_id
        self.mapping = dict(existing)
        self.initial_ids = set(existing)
        self.new_required = len(rows)-len(existing)
        self.started = None
        self.failed = {}
        self.ooms = []
        self.phase_stats = []
        self.observed_dtype = None

    def progress(self, batch, status="EXTRACTING"):
        new = len(self.mapping)-len(self.initial_ids)
        elapsed = time.perf_counter()-self.started if self.started is not None else 0
        rate = new/elapsed if elapsed else 0
        remaining = len(self.rows)-len(self.mapping)
        current_chunks = sorted({v["source_file"] for v in self.mapping.values() if v["feature_origin"] == "current_foreground_extraction"})
        value = dict(status=status, run_id=self.run_id, population=len(self.rows),
                     existing_reused_at_start=len(self.initial_ids), new_required_at_start=self.new_required,
                     committed_this_run=new, total_feature_coverage=len(self.mapping), remaining_samples=remaining,
                     elapsed_seconds=elapsed, observed_samples_per_second=rate,
                     eta_seconds=remaining/rate if rate else None, batch_size=batch,
                     failed_samples=list(self.failed.values()), failed_sample_count=len(self.failed),
                     oom_events=self.ooms, completed_ids_storage="sample_ids in immutable, verified chunks; reload directory on resume",
                     current_feature_chunks=current_chunks, gpu_allocated_bytes=torch.cuda.memory_allocated() if torch.cuda.is_available() else None,
                     gpu_reserved_bytes=torch.cuda.memory_reserved() if torch.cuda.is_available() else None,
                     updated_sgt=datetime.now(SGT).isoformat())
        json_file("features/extraction_progress.json", value, replace=True)
        json_file(STORE + "/state/current_progress.json", value, replace=True)
        log(f"{new:,}/{self.new_required:,} missing ({100*new/max(1,self.new_required):.1f}%) | {rate:.2f} samples/s | "
            f"elapsed {elapsed/60:.1f} min | ETA {remaining/rate/60 if rate else 0:.1f} min | "
            f"GPU {value['gpu_allocated_bytes']/2**30 if value['gpu_allocated_bytes'] else 0:.2f} GiB allocated | failures {len(self.failed)}")

    def flush(self, pending_ids, pending_features, batch):
        if not pending_ids:
            return
        source = save_chunk(pending_ids, pending_features, self.run_id)
        for index, sid in enumerate(pending_ids):
            require(sid not in self.mapping, "Duplicate feature commit")
            self.mapping[sid] = dict(source_file=str(source), source_row=index,
                inference_precision="FP16 autocast; FP32 storage", feature_origin="current_foreground_extraction")
            self.failed.pop(sid, None)
        self.progress(batch)

    def phase(self, model, selected_rows, batch_size, name, *, benchmark=False):
        require(selected_rows, "Empty extraction phase")
        require(not {r["sample_id"] for r in selected_rows} & set(self.mapping), "Attempt to re-execute completed IDs")
        start = time.perf_counter()
        if self.started is None:
            self.started = start
        position = 0
        pending_ids, pending_features, records = [], [], []
        torch.cuda.reset_peak_memory_stats()
        with ThreadPoolExecutor(max_workers=2) as executor:
            while position < len(selected_rows):
                batch_start = time.perf_counter()
                selected = selected_rows[position:position+batch_size]
                prepare_start = time.perf_counter()
                futures = [executor.submit(common.prepare_clip, row) for row in selected]
                good, clips = [], []
                for row, future in zip(selected, futures):
                    sid = row["sample_id"]
                    try:
                        clip = future.result()
                    except Exception as exc:
                        self.failed[sid] = dict(sample_id=sid, error_type=type(exc).__name__, error=str(exc), stage="decode/crop/preprocessing")
                        log(f"SAMPLE FAILURE {sid}: {type(exc).__name__}: {exc}")
                        json_file(STORE + "/state/failed_samples.json", list(self.failed.values()), replace=True)
                        if benchmark:
                            raise ValueError(f"Benchmark preprocessing failure: {sid}") from exc
                        continue
                    good.append(row)
                    clips.append(clip)
                prepare_seconds = time.perf_counter()-prepare_start
                if not clips:
                    position += len(selected)
                    continue
                torch.cuda.synchronize()
                gpu_start = time.perf_counter()
                feature, oom = infer_or_oom(model, clips)
                if oom:
                    self.flush(pending_ids, pending_features, batch_size)
                    pending_ids, pending_features = [], []
                    event = dict(batch_size=batch_size, error=oom, phase=name,
                                 sample_ids=[r["sample_id"] for r in good])
                    self.ooms.append(event)
                    gc.collect()
                    torch.cuda.empty_cache()
                    self.progress(batch_size, "OOM_CHECKPOINTED")
                    require(not benchmark, "OOM in benchmark: automatic proceed gate failed")
                    require(batch_size == 4, "OOM at smallest validated batch 2; stopping safely")
                    batch_size = 2
                    log("OOM: committed progress preserved; retrying the same sample position at validated batch 2.")
                    continue
                torch.cuda.synchronize()
                gpu_seconds = time.perf_counter()-gpu_start
                require(self.observed_dtype == "torch.float16", "Effective attention projection was not FP16")
                pending_ids.extend(r["sample_id"] for r in good)
                pending_features.append(feature)
                position += len(selected)
                persist_start = time.perf_counter()
                if len(pending_ids) >= CHECKPOINT_SAMPLES or position == len(selected_rows):
                    self.flush(pending_ids, pending_features, batch_size)
                    pending_ids, pending_features = [], []
                records.append(dict(batch_index=len(records), samples=len(good),
                      warmup_excluded=len(records)<2, prepare_seconds=prepare_seconds, gpu_seconds=gpu_seconds,
                      persist_seconds=time.perf_counter()-persist_start, wall_seconds=time.perf_counter()-batch_start))
        elapsed = time.perf_counter()-start
        steady = [r for r in records if not r["warmup_excluded"]]
        steady_count = sum(r["samples"] for r in steady)
        steady_seconds = sum(r["wall_seconds"] for r in steady)
        measurement = dict(name=name, batch_size=batch_size, samples=sum(r["samples"] for r in records),
             wall_seconds=elapsed, warmup_seconds=sum(r["wall_seconds"] for r in records if r["warmup_excluded"]),
             steady_samples=steady_count, steady_seconds=steady_seconds,
             steady_samples_per_second=steady_count/steady_seconds if steady_seconds else 0,
             steady_seconds_per_sample=steady_seconds/steady_count if steady_count else None,
             preprocessing_samples_per_second=steady_count/sum(r["prepare_seconds"] for r in steady) if steady_count else 0,
             peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             failures=len(self.failed), oom_events=len(self.ooms))
        csv_file(STORE + f"/runs/{self.run_id}/{name}_batches.csv", records)
        json_file(STORE + f"/runs/{self.run_id}/{name}_measurement.json", measurement)
        self.phase_stats.append(measurement)
        return measurement


def infer_or_oom(model, clips):
    """Let the exception/failed GPU frame leave scope before empty_cache/retry."""
    try:
        feature, _ = common.embedding_batch(model, clips)
        return feature, None
    except torch.cuda.OutOfMemoryError as exc:
        return None, str(exc)


def benchmark_cohorts(rows, completed):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["sample_id"] not in completed:
            groups[row["session_id"]][row["video"]].append(row)
    rng = np.random.default_rng(SEED)
    selected = []
    sessions = sorted(groups)
    count = min(384, sum(len(v) for videos in groups.values() for v in videos.values()))
    require(count >= 200, "Less than 200 missing samples; cannot run the requested representative gate")
    each, extra = divmod(count, len(sessions))
    for i, session in enumerate(sessions):
        videos = sorted(groups[session])
        candidates = groups[session][videos[int(rng.integers(len(videos)))]]
        candidates = sorted(candidates, key=lambda r: (int(r["frame_index"]), r["chimp_id"]))
        desired = each+int(i<extra)
        require(len(candidates) >= desired, "Benchmark video too small")
        start = int(rng.integers(len(candidates)-desired+1))
        selected.extend(candidates[start:start+desired])
    return selected[::2], selected[1::2]


def benchmark_and_resume(model, engine, rows, model_loading_seconds):
    gate_path = target(STORE + "/benchmark_gate.json")
    if gate_path.exists():
        gate = read_json(STORE + "/benchmark_gate.json")
        require(gate["status"] == "PASS" and gate["resume_test"]["status"] == "PASS", "Previous extraction gate failed")
        require(gate["extraction_config_sha256"] == common.pilot.sha256(target(CONFIG_NAME)), "Gate/config mismatch")
        log("Validated same-pipeline benchmark/resume gate already exists; reusing it rather than recomputing completed embeddings.")
        return gate
    two, four = benchmark_cohorts(rows, engine.mapping)
    csv_file(STORE + f"/runs/{engine.run_id}/benchmark_samples.csv",
             [dict(sample_id=r["sample_id"], video=r["video"], session_id=r["session_id"], batch_size=batch)
              for batch, selected in ((2,two),(4,four)) for r in selected])
    midpoint = (len(two)//2//2)*2
    log(f"Foreground benchmark: {len(two)+len(four)} real missing samples, batch 2 then 4; PID={os.getpid()}.")
    first = engine.phase(model, two[:midpoint], 2, "benchmark_batch2_partial", benchmark=True)
    first_ids = {r["sample_id"] for r in two[:midpoint]}
    require(first_ids.issubset(engine.mapping), "Partial benchmark did not persist")
    hashes = {v["source_file"]: common.pilot.sha256(Path(v["source_file"])) for sid,v in engine.mapping.items() if sid in first_ids}
    # Simulate a restart by throwing away the in-memory registry and rebuilding it
    # entirely from persisted validated cache/chunk IDs. Same foreground PID.
    verify_chunk_hashes()
    engine.mapping = registry(rows)
    remaining_two = [r for r in two if r["sample_id"] not in engine.mapping]
    skipped = len(two)-len(remaining_two)
    require(skipped == midpoint and not first_ids & {r["sample_id"] for r in remaining_two}, "Resume failed to skip completed IDs")
    second = engine.phase(model, remaining_two, 2, "benchmark_batch2_resumed", benchmark=True)
    for filename, digest in hashes.items():
        require(common.pilot.sha256(Path(filename)) == digest, "Resume altered previous features")
    total = torch.cuda.get_device_properties(0).total_memory
    free, _ = torch.cuda.mem_get_info()
    require(max(first["peak_reserved_bytes"],second["peak_reserved_bytes"]) < .65*total and free > 2*2**30,
            "Batch 2 leaves insufficient comfortable headroom for batch 4")
    fourth = engine.phase(model, four, 4, "benchmark_batch4", benchmark=True)
    require(fourth["peak_reserved_bytes"] < .75*total, "Batch 4 lacks reasonable VRAM headroom")
    require(not engine.ooms and not engine.failed, "Benchmark errors: do not proceed")
    reloaded = registry(rows)
    bench_ids = {r["sample_id"] for r in two+four}
    require(bench_ids.issubset(reloaded) and len(bench_ids) == len(two)+len(four), "Benchmark coverage/duplicates fail")
    engine.mapping = reloaded
    resume = dict(status="PASS", partial_saved=midpoint, restart_skipped=skipped,
                  unchanged_chunk_hashes=True, duplicate_features=0, simulated_restart_same_foreground_pid=os.getpid())
    gate = dict(status="PASS", benchmark_samples=len(two)+len(four), selected_batch_size=4,
        selection_policy="Batch 4 measured stable with comfortable headroom; no batch 8 test needed",
        model_loading_seconds=model_loading_seconds, measurements=[first,second,fourth], resume_test=resume,
        steady_samples_per_second=fourth["steady_samples_per_second"],
        projected_remaining_seconds=(len(rows)-len(engine.mapping))*fourth["steady_seconds_per_sample"],
        projected_remaining_samples=len(rows)-len(engine.mapping),
        failures=0, nans=0, ooms=0, extraction_config_sha256=common.pilot.sha256(target(CONFIG_NAME)))
    json_file(STORE + "/benchmark_gate.json", gate)
    json_file("features/benchmark_results.json", gate)
    log(f"AUTOMATIC PROCEED GATE PASS: batch 4, {gate['steady_samples_per_second']:.2f} samples/s, "
        f"{fourth['peak_reserved_bytes']/2**30:.2f} GiB peak reserved, projected remaining {gate['projected_remaining_seconds']/60:.1f} min; resume PASS.")
    return gate


def final_matrix(rows, mapping, config):
    ids = [r["sample_id"] for r in rows]
    require(set(ids) == set(mapping), "Final coverage incomplete; no ready matrix may be committed")
    by_file = defaultdict(list)
    for position, sid in enumerate(ids):
        by_file[mapping[sid]["source_file"]].append((position, sid, mapping[sid]["source_row"]))
    matrix = torch.empty((len(rows),1024),dtype=torch.float32)
    for filename, positions in by_file.items():
        value = torch.load(filename, weights_only=True, map_location="cpu")
        features, source_ids = common.pilot.extract_features_and_ids(value)
        for position,sid,source_row in positions:
            require(source_ids[source_row] == sid, "Final source-row identity mismatch")
            matrix[position] = features[source_row]
    require(torch.isfinite(matrix).all(), "NaN/Inf in combined matrix")
    index = [dict(sample_id=sid, matrix_row=i, **mapping[sid]) for i,sid in enumerate(ids)]
    csv_file("features/feature_index.csv", index)
    name = "features/full_training_features_v1.pt"
    value = dict(features=matrix, sample_ids=ids, feature_dimension=1024, input_semantics=config,
                 feature_index_sha256=common.pilot.sha256(target("features/feature_index.csv")),
                 historical_provenance_note="Old cache creation checkpoint/window/layer fingerprints were not recorded; no retroactive hashes fabricated. Per-row inference precision is in feature_index.csv.")
    atomic(name, lambda stream: torch.save(value, stream))
    saved = torch.load(target(name), weights_only=True, map_location="cpu")
    common.pilot.verify_alignment(ids, saved["sample_ids"])
    require(saved["features"].shape == (len(ids),1024) and torch.equal(saved["features"],matrix), "Combined matrix reload differs")
    return name


def main():
    require(ROOT == (PROJECT / "data_quality/chimpact/full_oof_v1").resolve(), "Wrong extraction script location")
    with foreground_lock():
        run_id = datetime.now(SGT).strftime("%Y%m%d_%H%M%S")+"_"+str(os.getpid())
        log(f"FOREGROUND FEATURES-ONLY RUN {run_id}. No background process, OOF heads or Cleanlab.")
        log("Checking existing corrected-target/source fingerprints; no targets or pilot stages are regenerated.")
        common.pilot.verify_sources(common.read_json("protected_sources_v1.json"))
        rows = load_population()
        baseline = json.loads((ROOT / "features/extraction_config.json").read_text())
        config = dict(baseline, precision="explicit FP16 autocast (dtype=float16) with FP32 embedding storage",
                      dtype="float16", output_dtype="float32", extraction_kind="foreground features only",
                      decode_workers=2, checkpoint_samples=CHECKPOINT_SAMPLES)
        verify_semantics(config, baseline)
        json_file(CONFIG_NAME, config)
        verify_chunk_hashes()
        existing = registry(rows)
        ready = target(STORE + "/full_feature_verification.json")
        if ready.exists():
            saved_summary = read_json(STORE + "/full_feature_verification.json")
            require(saved_summary["status"] == "READY FOR FULL OOF TRAINING" and len(existing) == len(rows), "Prior ready output no longer aligns")
            saved_matrix = torch.load(target("features/full_training_features_v1.pt"), weights_only=True, map_location="cpu")
            common.pilot.verify_alignment([r["sample_id"] for r in rows], saved_matrix["sample_ids"])
            require(saved_matrix["features"].shape == (len(rows),1024) and torch.isfinite(saved_matrix["features"]).all(), "Prior final feature matrix invalid")
            common.pilot.verify_sources(read_json(STORE + "/source_integrity_before.json"))
            log("READY FOR FULL OOF TRAINING: existing complete extraction verified; no GPU inference or training repeated.")
            return
        statuses = [dict(sample_id=r["sample_id"], video=r["video"], session_id=r["session_id"],
                        feature_status="REUSED_EXISTING" if r["sample_id"] in existing else "NEEDS_EXTRACTION",
                        source_file=existing.get(r["sample_id"],{}).get("source_file","")) for r in rows]
        require(len(rows) == len(existing)+sum(s["feature_status"] == "NEEDS_EXTRACTION" for s in statuses), "Coverage arithmetic failed")
        # Preserve the explicitly superseded working coverage/progress snapshots.
        for old_name in AUTHORIZED_MUTABLE:
            old = ROOT / old_name
            if old.exists():
                data = old.read_bytes()
                atomic(STORE + f"/runs/{run_id}/before_"+old.name, lambda stream,data=data: stream.write(data))
        csv_file("feature_coverage_before_extraction.csv", statuses, replace=True)
        csv_file(STORE + f"/runs/{run_id}/coverage_before.csv", statuses)
        origins = Counter(v["feature_origin"] for v in existing.values())
        log(f"PRE-GPU COVERAGE PASS: {len(rows):,} training samples = {len(existing):,} reusable + {len(rows)-len(existing):,} missing + 0 invalid/ambiguous; origins={dict(origins)}.")
        snapshot = snapshot_sources(rows)
        require(common.pilot.sha256(common.CHECKPOINT) == config["checkpoint_sha256"], "PriVi checkpoint changed")
        require(common.pilot.sha256(PROJECT / "notebooks/video_pipeline/video.py") == config["preprocessing_source_sha256"], "Preprocessor changed")
        nvidia = common.pilot.subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv,noheader"],text=True).strip()
        require(torch.cuda.is_available(), "CUDA unavailable")
        environment = dict(pytorch=str(torch.__version__), cuda=torch.version.cuda, nvidia_smi=nvidia,
                           torch_free_total_bytes=list(torch.cuda.mem_get_info()), python=sys.version,
                           gpu=torch.cuda.get_device_name(0), total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                           git_branch=common.pilot.git("branch","--show-current"), git_commit=common.pilot.git("rev-parse","HEAD"),
                           script_sha256=common.pilot.sha256(Path(__file__)), process_id=os.getpid())
        json_file(STORE + f"/runs/{run_id}/environment.json", environment)
        log("GPU ENVIRONMENT: "+json.dumps(environment))
        engine = Extraction(rows, existing, run_id)
        model, load_seconds = load_model(run_id)
        hook = model.encoder.blocks[0].attn.qkv.register_forward_hook(
            lambda module,inputs,output: setattr(engine,"observed_dtype",str(output.dtype)))
        sys.path.insert(0,str(ROOT / "gpu_benchmark_fp16_v1"))
        from benchmark import Telemetry  # Sampler only, never its writer/training paths.
        telemetry = Telemetry()
        telemetry.thread.start()
        try:
            gate = benchmark_and_resume(model, engine, rows, load_seconds)
            remaining = [r for r in rows if r["sample_id"] not in engine.mapping]
            if remaining:
                engine.phase(model, remaining, gate["selected_batch_size"], "full_missing_extraction")
            verify_chunk_hashes()
            engine.mapping = registry(rows)
            engine.progress(gate["selected_batch_size"], "VERIFYING")
        finally:
            telemetry.stop.set()
            telemetry.thread.join(timeout=6)
            hook.remove()
        if telemetry.rows:
            csv_file(STORE + f"/runs/{run_id}/gpu_telemetry.csv", telemetry.rows)
        json_file(STORE + f"/runs/{run_id}/phase_measurements.json", engine.phase_stats)
        if engine.failed:
            csv_file(STORE + f"/runs/{run_id}/failed_samples.csv", list(engine.failed.values()))
        require(len(engine.mapping)+len(engine.failed) == len(rows), "Feature successes+reported failures do not cover population")
        require(not engine.failed and len(engine.mapping) == len(rows), "NOT READY: unresolved failures/missing features")
        log("Extraction finished. Rechecking source/video/cache/pilot/audit SHA-256 integrity before final consolidation...")
        common.pilot.verify_sources(snapshot)
        model_loading = load_seconds
        del model
        gc.collect()
        torch.cuda.empty_cache()
        matrix_name = final_matrix(rows, engine.mapping, config)
        common.pilot.verify_sources(snapshot)
        new_count = len(engine.mapping)-len(existing)
        actual_seconds = sum(item["wall_seconds"] for item in engine.phase_stats)
        peak = max((item["peak_reserved_bytes"] for item in engine.phase_stats), default=0)
        telemetry_summary = dict(samples=len(telemetry.rows), mean_utilization_percent=float(np.mean([r["gpu_util_percent"] for r in telemetry.rows])) if telemetry.rows else None,
                                 max_utilization_percent=max((r["gpu_util_percent"] for r in telemetry.rows), default=None), errors=telemetry.errors)
        summary = dict(status="READY FOR FULL OOF TRAINING", population=len(rows), existing_reusable=len(existing),
            original_cached_training=origins["original_cached_training"], previous_validated_extraction=len(existing)-origins["original_cached_training"],
            new_required=len(rows)-len(existing), new_extracted=new_count, failures=0, final_shape=[len(rows),1024],
            duplicate_ids=0, missing_ids=0, nan_values=0, inf_values=0, resume_test=gate["resume_test"],
            selected_batch_size=gate["selected_batch_size"], steady_samples_per_second=gate["steady_samples_per_second"],
            projected_remaining_seconds_after_benchmark=gate["projected_remaining_seconds"],
            actual_extraction_seconds_this_run=actual_seconds, model_loading_seconds=model_loading,
            peak_reserved_bytes=peak, oom_events=engine.ooms, telemetry=telemetry_summary,
            source_integrity="PASS", source_hashes_checked=len(snapshot),
            matrix_file=str(target(matrix_name)), matrix_sha256=common.pilot.sha256(target(matrix_name)),
            background_process_used=False, privi_finetuned=False, official_val_test_used=False,
            oof_heads_trained=False, cleanlab_run=False)
        json_file(STORE + "/full_feature_verification.json", summary)
        json_file(STORE + "/feature_provenance.json", dict(config=config, environment=environment,
            source_snapshot_sha256=common.pilot.sha256(target(STORE + "/source_integrity_before.json")),
            feature_chunks={str(p.relative_to(ROOT)):common.pilot.sha256(p) for p in target(STORE+"/chunks").glob("*.pt")},
            feature_index_sha256=common.pilot.sha256(target("features/feature_index.csv")),
            historical_cache_unknown_fields=["creation-time checkpoint hash","recorded temporal window","recorded layer/pooling fingerprint","source-video hashes at original extraction"],
            numeric_precision_note="Historical FP32 and explicitly benchmarked FP16 vectors share model/preprocessing semantics; precision recorded per row, not claimed bitwise equal.",
            summary=summary))
        lines=["# Full ChimpACT frozen-feature verification", "", "**READY FOR FULL OOF TRAINING**. This run stops here; no heads or Cleanlab were run.",
            "", "## Population and reuse", "",f"Official-training samples: {len(rows):,}; videos: {len({r['video'] for r in rows})}; sessions: {len({r['session_id'] for r in rows})}.",
            f"Reusable at start: {len(existing):,} ({origins['original_cached_training']:,} original cached + {len(existing)-origins['original_cached_training']} validated prior extraction/benchmark samples).",
            f"New embeddings required/extracted: {len(rows)-len(existing):,}/{new_count:,}; failures: 0. Existing sample IDs were skipped, not recomputed.",
            "", "## Benchmark and extraction", "",f"Fresh real missing-sample benchmark: {gate['benchmark_samples']} samples; tested batch 2 then 4; selected batch {gate['selected_batch_size']} for stability/headroom. Same foreground PID for benchmark and complete extraction.",
            f"Model loading: {model_loading:.2f} s separately. Selected steady throughput: {gate['steady_samples_per_second']:.2f} samples/s. Warm-up and per-phase times are recorded in phase_measurements.json.",
            f"Projected remaining after benchmark: {gate['projected_remaining_seconds']/60:.1f} min; actual extraction phase wall time this run: {actual_seconds/60:.1f} min (excluding model loading/source hashing/consolidation).",
            f"Peak reserved VRAM across this run: {peak/2**30:.2f} GiB. OOM events: {len(engine.ooms)}. Device-wide utilization summary: {telemetry_summary}.",
            "Chunks committed at most every 128 successful samples, with read-back and SHA-256. Progress and visible log were updated at commits; incomplete .partial files are never loaded.",
            f"Resume gate PASS: saved {gate['resume_test']['partial_saved']}, rebuilt registry from disk, skipped {gate['resume_test']['restart_skipped']}, preserved prior chunk hashes, zero duplicates.",
            "", "## Final matrix and provenance", "",f"features/full_training_features_v1.pt: **[{len(rows)},1024] float32**. Exact corrected-target sample order; all feature source rows checked. Duplicate IDs, missing IDs, NaNs and Infs: 0.",
            "Checkpoint target_encoder, 16 input frames/64-source-frame window, fixed centre bbox, context 1.4, 224×224 RGB/INTER_AREA/ImageNet, block 23 token mean. No feature semantics changed for speed.",
            "FP16 explicitly enabled in VJEPA wrapper; output stored float32. Constructor's historical 8-frame positional encoding/interpolation retained. Per-row source/precision in features/feature_index.csv.",
            "Historical cached vectors have incomplete original fingerprint metadata, which is recorded as unknown rather than fabricated. FP32/FP16 rounding is not claimed bitwise identical; preprocessing/model semantics match the inspected implementation.",
            "New checkpoint SHA-256, preprocessing/vendor source hashes, config/dtype and chunk hashes are in features/fp16_v1/feature_provenance.json.",
            "", "## Source integrity and stop point", "",f"PASS: {len(snapshot):,} protected file SHA-256 checks, including training videos/raw JSON, old manifests/caches/heads, pilot and audit outputs. Only explicitly authorized working coverage/progress files were refreshed, with prior copies preserved.",
            "Background process: NO. Fine-tuning: NO. Official val/test used for features: NO. Full OOF heads trained: NO. Cleanlab run: NO. Review this report before any next stage."]
        data=("\n".join(lines)+"\n").encode()
        atomic("FULL_FEATURE_VERIFICATION_REPORT.md", lambda stream:stream.write(data), expected_bytes=data)
        engine.progress(gate["selected_batch_size"], "READY FOR FULL OOF TRAINING")
        log("ChimpACT full frozen-feature extraction complete.\n"+json.dumps(summary,indent=2)+"\nReport: "+str(target("FULL_FEATURE_VERIFICATION_REPORT.md")))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        try:
            log(f"NOT READY — {type(exc).__name__}: {exc}. Committed chunks preserved; no later stage will run.")
        finally:
            raise
