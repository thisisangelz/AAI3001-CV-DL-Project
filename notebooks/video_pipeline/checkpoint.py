"""Trusted-checkpoint utility for PriVi's missing epoch metadata workaround."""

from __future__ import annotations

from pathlib import Path

import torch


def prepare_privi_checkpoint(
    source_path: str | Path, destination_path: str | Path, epoch_value: str = "unknown"
) -> Path:
    """Copy a trusted checkpoint and add missing epoch metadata when needed.

    The original source is never changed. An existing destination is never
    overwritten and is returned as-is. This function uses torch.load, so callers
    must use it only with checkpoints they trust.

    Raises FileNotFoundError when source is absent and ValueError when source
    and destination are identical or the checkpoint is not a mapping.
    """

    source = Path(source_path)
    destination = Path(destination_path)
    if source.resolve() == destination.resolve():
        raise ValueError("destination_path must differ from source_path.")
    if destination.is_file():
        print(f"Found {destination.name} at {destination}")
        return destination
    if destination.exists():
        raise ValueError(f"Checkpoint destination is not a file: {destination}")
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {source}")

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a trusted checkpoint stored as a dictionary.")
    patched = dict(checkpoint)
    patched.setdefault("epoch", epoch_value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(patched, destination)
    return destination
