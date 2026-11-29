"""Resolve deployment checkpoint sources for the selected pipeline."""

import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def hub_location(source):
    return (
        source.get("repo_id") or os.getenv("CHIMPWATCH_MODEL_REPO", ""),
        source.get("revision") or os.getenv("CHIMPWATCH_MODEL_REVISION", ""),
    )


def local_weight_path(source):
    if isinstance(source, str):
        return (ROOT / source).resolve()
    weights_dir = os.getenv("CANOPY_WEIGHTS_DIR")
    if weights_dir and isinstance(source, dict) and source.get("filename"):
        return (Path(weights_dir).expanduser() / source["filename"]).resolve()
    return None


def weight_status(weights):
    for source in weights.values():
        if not source:
            continue
        local = local_weight_path(source)
        if local is not None:
            if not local.is_file():
                return "A configured checkpoint is missing"
        elif isinstance(source, dict):
            repo, revision = hub_location(source)
            if "/" not in repo or not re.fullmatch(r"[a-f0-9]{40}", revision) or not source.get("filename"):
                return "Configure a model repository and pinned checkpoint revision"
        else:
            return "A configured checkpoint is missing"
    return None


def resolve_weights(weights):
    paths = {}
    for key, source in weights.items():
        if not source:
            paths[key] = None
            continue
        local = local_weight_path(source)
        if local is not None:
            paths[key] = str(local)
        else:
            from huggingface_hub import hf_hub_download

            repo, revision = hub_location(source)
            try:
                paths[key] = hf_hub_download(
                    repo_id=repo,
                    revision=revision,
                    filename=source["filename"],
                    token=os.getenv("HF_TOKEN") or False,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Could not download the {key} file. Check the Space's model repository, "
                    "revision, filename, and read access"
                ) from exc
    return paths


def resolve_pipeline(profile):
    """Keep the selected detector/classifier contract and resolve only this run."""
    device = os.getenv("CHIMPWATCH_DEVICE")
    resolved = dict(profile)
    for kind in ("detector", "classifier"):
        component = profile[kind]
        settings = dict(component.get("settings", {}))
        if device:
            settings["device"] = device
        resolved[kind] = {
            **component,
            "settings": settings,
            "weights": resolve_weights(component.get("weights", {})),
        }
    resolved["weights"] = {**resolved["detector"]["weights"], **resolved["classifier"]["weights"]}
    resolved["settings"] = dict(resolved["detector"]["settings"])
    return resolved
