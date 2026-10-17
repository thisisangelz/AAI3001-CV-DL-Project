"""Frozen PriVi loading, feature extraction, pooling, and cache validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

import torch
from tqdm.auto import tqdm

from .checkpoint import prepare_privi_checkpoint


_POOLING_METHODS = {"mean", "max", "mean_max", "none"}
_CACHE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class PriViFeatureConfig:
    """Settings that materially identify a reusable PriVi feature cache."""

    num_frames: int
    temporal_window_frames: int
    image_size: int
    context_scale: float
    feature_layer: int = 23
    pooling: str = "mean"
    checkpoint_id: str = "privi_original"
    preprocessing_id: str = "rgb_imagenet_v1"

    def __post_init__(self) -> None:
        if self.num_frames <= 0 or self.temporal_window_frames <= 0 or self.image_size <= 0:
            raise ValueError("Frame counts and image_size must be positive.")
        if self.context_scale <= 0:
            raise ValueError("context_scale must be positive.")
        if self.feature_layer < 0:
            raise ValueError("feature_layer must be non-negative.")
        if self.pooling not in _POOLING_METHODS:
            raise ValueError(f"pooling must be one of {sorted(_POOLING_METHODS)}.")
        if not self.checkpoint_id.strip() or not self.preprocessing_id.strip():
            raise ValueError("checkpoint_id and preprocessing_id must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def checkpoint_file_id(path: str | Path) -> str:
    """Return a lightweight checkpoint identifier based on name and byte size.

    This is intentionally not a cryptographic fingerprint of a multi-gigabyte
    file. Callers may instead supply a known release tag or hash directly as
    ``checkpoint_id`` when stronger provenance is available.
    """

    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    return f"{checkpoint.name}:{checkpoint.stat().st_size}"


def pool_privi_tokens(tokens: torch.Tensor, pooling: str = "mean") -> torch.Tensor:
    """Pool ``(batch,tokens,channels)`` PriVi tokens or preserve them unchanged."""

    if pooling not in _POOLING_METHODS:
        raise ValueError(f"pooling must be one of {sorted(_POOLING_METHODS)}.")
    if tokens.ndim != 3:
        raise ValueError(
            f"Expected PriVi tokens with shape (batch, tokens, channels), got {tuple(tokens.shape)}."
        )
    if pooling == "none":
        return tokens
    if pooling == "mean":
        return tokens.mean(dim=1)
    if pooling == "max":
        return tokens.max(dim=1).values
    return torch.cat((tokens.mean(dim=1), tokens.max(dim=1).values), dim=-1)


def load_frozen_privi(
    *,
    privi_root: str | Path,
    checkpoint_path: str | Path,
    patched_checkpoint_path: str | Path,
    device: str | torch.device,
    feature_layers: Sequence[int] = (23,),
    model_config: Mapping[str, Any] | None = None,
    model_class: Callable[..., torch.nn.Module] | None = None,
) -> torch.nn.Module:
    """Load an evaluation-only PriVi backbone without editing vendor sources.

    ``model_class`` is injectable for tests or a compatible future backbone.
    Additional PriVi constructor configuration may be supplied through
    ``model_config``; core checkpoint, frozen-mode, and output-layer settings
    remain controlled by the explicit arguments.
    """

    layers = [int(layer) for layer in feature_layers]
    if not layers or any(layer < 0 for layer in layers):
        raise ValueError("feature_layers must contain non-negative layer indices.")
    root = Path(privi_root)
    if not root.is_dir():
        raise NotADirectoryError(f"PriVi source directory does not exist: {root}")
    patched = prepare_privi_checkpoint(checkpoint_path, patched_checkpoint_path)

    if model_class is None:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from privi.backbones.vjepa import VJEPA

        model_class = VJEPA

    config = dict(model_config or {})
    config.update(
        {
            "pretrained_path": str(patched),
            "training_mode": "frozen",
            "out_layers": layers,
        }
    )
    resolved_device = torch.device(device)
    model = model_class(cfg=config, device=str(resolved_device))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(resolved_device).eval()


def _layer_tokens(outputs: Any, feature_layer: int) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs
    if isinstance(outputs, Mapping):
        if feature_layer in outputs:
            return outputs[feature_layer]
        if str(feature_layer) in outputs:
            return outputs[str(feature_layer)]
    raise KeyError(f"Backbone output does not contain feature layer {feature_layer}.")


def _sample_ids_from_metadata(metadata: Any, key: str) -> list[str]:
    if isinstance(metadata, Mapping):
        if key not in metadata:
            raise KeyError(f"Batch metadata does not contain {key!r}.")
        values = metadata[key]
        if isinstance(values, (str, bytes)):
            return [str(values)]
        return [str(value) for value in values]
    ids: list[str] = []
    for item in metadata:
        if key not in item:
            raise KeyError(f"Batch metadata does not contain {key!r}.")
        ids.append(str(item[key]))
    return ids


@torch.inference_mode()
def extract_privi_features(
    backbone: torch.nn.Module,
    loader,
    *,
    config: PriViFeatureConfig,
    device: str | torch.device,
    class_names: Sequence[str] | None = None,
    sample_id_key: str = "sample_id",
    use_amp: bool = True,
    show_progress: bool = True,
    progress_description: str = "PriVi features",
) -> dict[str, Any]:
    """Extract CPU PriVi features from ``(videos, targets, metadata)`` batches."""

    resolved_device = torch.device(device)
    features: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    sample_ids: list[str] = []
    total = len(loader.dataset) if hasattr(loader, "dataset") else None
    progress = tqdm(
        total=total,
        desc=progress_description,
        unit="clip",
        disable=not show_progress,
    )
    backbone.eval()
    try:
        for videos, batch_targets, metadata in loader:
            videos = videos.to(resolved_device, non_blocking=True)
            amp_context = (
                torch.autocast("cuda", dtype=torch.float16)
                if use_amp and resolved_device.type == "cuda"
                else nullcontext()
            )
            try:
                with amp_context:
                    outputs = backbone.forward(videos)
                    tokens = _layer_tokens(outputs, config.feature_layer)
                    batch_features = pool_privi_tokens(tokens, config.pooling)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise RuntimeError(
                        "CUDA ran out of memory during PriVi extraction; reduce the feature batch size."
                    ) from exc
                raise

            batch_ids = _sample_ids_from_metadata(metadata, sample_id_key)
            if len(batch_ids) != len(videos):
                raise ValueError("Batch metadata count does not match the video batch size.")
            features.append(batch_features.float().cpu())
            targets.append(batch_targets.float().cpu())
            sample_ids.extend(batch_ids)
            progress.update(len(videos))
    finally:
        progress.close()

    if not features:
        raise ValueError("Feature loader produced no batches.")
    feature_tensor = torch.cat(features)
    target_tensor = torch.cat(targets)
    if len(feature_tensor) != len(target_tensor) or len(feature_tensor) != len(sample_ids):
        raise ValueError("Extracted features, targets, and sample IDs have different lengths.")
    return {
        "cache_format_version": _CACHE_FORMAT_VERSION,
        "features": feature_tensor,
        "targets": target_tensor,
        "sample_ids": sample_ids,
        "class_names": None if class_names is None else list(class_names),
        "feature_config": config.to_dict(),
    }


def feature_cache_mismatches(
    bundle: Mapping[str, Any],
    *,
    expected_sample_ids: Sequence[str],
    expected_config: PriViFeatureConfig,
    expected_class_names: Sequence[str] | None = None,
) -> list[str]:
    """Return human-readable reasons why a feature cache is incompatible."""

    reasons: list[str] = []
    if bundle.get("cache_format_version") != _CACHE_FORMAT_VERSION:
        reasons.append("cache format version differs")
    if bundle.get("feature_config") != expected_config.to_dict():
        reasons.append("feature preprocessing/configuration differs")
    cached_ids = bundle.get("sample_ids")
    wanted_ids = [str(value) for value in expected_sample_ids]
    if cached_ids != wanted_ids:
        reasons.append("ordered sample IDs differ")
    if expected_class_names is not None and bundle.get("class_names") != list(expected_class_names):
        reasons.append("class names/order differ")

    features = bundle.get("features")
    targets = bundle.get("targets")
    if not isinstance(features, torch.Tensor):
        reasons.append("features tensor is missing")
    elif len(features) != len(wanted_ids):
        reasons.append("feature count differs from sample count")
    if not isinstance(targets, torch.Tensor):
        reasons.append("targets tensor is missing")
    elif len(targets) != len(wanted_ids):
        reasons.append("target count differs from sample count")
    return reasons


def save_feature_cache(
    path: str | Path,
    *,
    features: torch.Tensor,
    targets: torch.Tensor,
    sample_ids: Sequence[str],
    config: PriViFeatureConfig,
    class_names: Sequence[str] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and save one portable CPU feature-cache bundle."""

    ids = [str(value) for value in sample_ids]
    if len(features) != len(targets) or len(features) != len(ids):
        raise ValueError("features, targets, and sample_ids must have equal lengths.")
    reserved = {
        "cache_format_version",
        "features",
        "targets",
        "sample_ids",
        "class_names",
        "feature_config",
    }
    if extra_metadata and reserved & set(extra_metadata):
        raise ValueError(
            f"extra_metadata cannot replace reserved keys: {sorted(reserved & set(extra_metadata))}"
        )
    bundle: dict[str, Any] = {
        "cache_format_version": _CACHE_FORMAT_VERSION,
        "features": features.detach().float().cpu(),
        "targets": targets.detach().float().cpu(),
        "sample_ids": ids,
        "class_names": None if class_names is None else list(class_names),
        "feature_config": config.to_dict(),
    }
    if extra_metadata:
        bundle.update(dict(extra_metadata))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, destination)
    return destination


def load_compatible_feature_cache(
    path: str | Path,
    *,
    expected_sample_ids: Sequence[str],
    expected_config: PriViFeatureConfig,
    expected_class_names: Sequence[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any] | None:
    """Load a trusted local cache, returning ``None`` when it is stale."""

    cache_path = Path(path)
    if not cache_path.is_file():
        return None
    bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
    if not isinstance(bundle, Mapping):
        if verbose:
            print(f"Cache is stale ({cache_path.name}): stored object is not a mapping")
        return None
    reasons = feature_cache_mismatches(
        bundle,
        expected_sample_ids=expected_sample_ids,
        expected_config=expected_config,
        expected_class_names=expected_class_names,
    )
    if reasons:
        if verbose:
            print(f"Cache is stale ({cache_path.name}): {'; '.join(reasons)}")
        return None
    if verbose:
        print(f"Loaded compatible feature cache: {cache_path.name}")
    return dict(bundle)
