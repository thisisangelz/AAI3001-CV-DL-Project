"""Small conditional gradient check: shared RoI head, no optimizer updates."""
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import torch

from . import mobilenet_ranking_pipeline_audit as audit


def run(report):
    audit.bench.seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(False)
    rows = report["selected"].loc[report["selected"].main & report["selected"].split.eq("train")].copy()
    rows["order"] = [audit.digest([42, "gradient_diagnostic", s]) for s in rows.sample_id]
    rows = rows.sort_values("order").groupby("source_id", sort=True).head(8).sort_values("order").reset_index(drop=True)
    identity = dict(schema=1, report=report["status"]["identity"], code=audit.file_hash(__file__),
        selected=rows.sample_id.tolist(), physical_batch=2, flip=.5, seed=42, epoch=19,
        parameters="RoI box_head and classifier cls_score only; not a whole-network gradient norm",
        meaning="fresh endpoint gradients, not a historical training explanation or optimal weight estimate")
    directory = report["directory"]/"gradient_probe"/audit.digest(identity)[:16]
    if not (directory/"complete.json").exists():
        context = dict(config=report["identity"]["config"], ranking=report["identity"]["ranking"], device=report["identity"]["device"],
            paths=dict(original_control=report["project"]/"notebooks/work/detector_model_comparison_artifacts/seven_models_512_v1/continuations/mobile_gpu_v1/models/fasterrcnn_mobile/best.pt",
                       ranking=report["run"]/"exports/epoch_0020_e1cdbbdace59/mobilenet_ranking.pt"))
        data = audit.bench.Frames(rows, context["config"]["resolution"], seed=42, epoch=19, flip=.5)
        results = []
        for method in audit.METHODS:
            adapter = audit._adapter(context, method)
            audit.ranking.install_objective(adapter, context["ranking"])
            adapter.model.roi_heads.rank_weight = .02
            params = list(adapter.model.roi_heads.box_head.parameters())+list(adapter.model.roi_heads.box_predictor.cls_score.parameters())
            try:
                for start in range(0, len(rows), 2):
                    images, boxes, metadata = audit.bench.collate([data[j] for j in range(start, start+2)])
                    targets = [dict(boxes=b.to(adapter.device), labels=torch.ones(len(b), dtype=torch.long, device=adapter.device)) for b in boxes]
                    before = audit.lean.state_hash(adapter.model.state_dict())
                    with audit.sampler._preserved(adapter.model):
                        adapter.model.train(); audit.bench.seed_all(42+start//2)
                        losses = adapter.model(list(images.to(adapter.device)), targets)
                        native = sum(value for key, value in losses.items() if key != "loss_ranking")
                        auxiliary = losses["loss_ranking"]
                        native_grad = torch.autograd.grad(native, params, retain_graph=True, allow_unused=True)
                        auxiliary_grad = torch.autograd.grad(auxiliary, params, allow_unused=True)
                        norm = lambda parts: float(torch.sqrt(sum(g.detach().double().square().sum() for g in parts if g is not None)))
                        nn, na = norm(native_grad), norm(auxiliary_grad)
                        dot = float(sum((a.detach().double()*b.detach().double()).sum()
                                        for a, b in zip(native_grad, auxiliary_grad) if a is not None and b is not None))
                        results.append(dict(method=method, batch=start//2, frames=2,
                            sources="+".join(r["source_id"] for r in metadata),
                            eligible_pairs=int(adapter.model.roi_heads.last_rank_stats[1]),
                            weighted_auxiliary=float(auxiliary.detach()), native_loss=float(native.detach()),
                            native_head_grad_norm=nn, weighted_auxiliary_head_grad_norm=na,
                            auxiliary_over_native=na/nn if nn else None,
                            cosine=dot/(nn*na) if nn and na else None))
                        del losses, native, auxiliary, native_grad, auxiliary_grad
                    if audit.lean.state_hash(adapter.model.state_dict()) != before: raise ValueError("Gradient probe changed model state")
                    print(f"Gradient diagnostic {method}: {start+2}/{len(rows)} frames, no optimizer", flush=True)
            finally:
                del adapter; gc.collect()
                if context["device"].startswith("cuda"): torch.cuda.empty_cache()
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(directory/"batches.csv", index=False)
        audit.write(directory/"identity.json", identity)
        audit.write(directory/"complete.json", dict(identity=audit.digest(identity), optimizer_steps=0,
            all_state_and_rng_restored=True, fresh_images=len(rows)*len(audit.METHODS)))
    audit.write(report["directory"]/"gradient_probe_LATEST.json", dict(directory=str(directory), identity=audit.digest(identity)))
    return load(report)


def load(report):
    pointer = audit.read(report["directory"]/"gradient_probe_LATEST.json")
    directory = Path(pointer["directory"])
    if not directory.exists(): directory = report["directory"]/"gradient_probe"/directory.name
    identity = audit.read(directory/"identity.json")
    if identity["code"] != audit.file_hash(__file__) or audit.digest(identity) != pointer["identity"]:
        raise ValueError("Gradient probe changed; rebuild")
    batches = pd.read_csv(directory/"batches.csv")
    summaries = []
    for method, group in batches.groupby("method"):
        active = group.loc[group.eligible_pairs.gt(0)]
        summaries.append(dict(method=method, batches=len(group), active_batches=len(active),
            eligible_pairs=int(group.eligible_pairs.sum()),
            median_auxiliary_over_native=active.auxiliary_over_native.median(),
            min_auxiliary_over_native=active.auxiliary_over_native.min(),
            max_auxiliary_over_native=active.auxiliary_over_native.max(),
            median_cosine=active.cosine.median(),
            conflicting_active_batches=int((active.cosine < 0).sum())))
    return dict(directory=directory, batches=batches, summary=pd.DataFrame(summaries), identity=identity)
