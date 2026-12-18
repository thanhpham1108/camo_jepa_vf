"""Checkpoint persistence for trainable CaMo-JEPA modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

_MODULES = ("flow_encoder", "fusion", "factorizer", "confounder", "predictor", "target_encoder")


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    epoch: int,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    step: int = 0,
    running_loss: float = 0.0,
    best_loss: float = float("inf"),
) -> Path:
    """Include the EMA target even when its parameters have requires_grad=False."""
    checkpoint_path = Path(checkpoint_path).expanduser()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "epoch": epoch,
        "step": step,
        "running_loss": running_loss,
        "best_loss": best_loss,
    }
    if hasattr(model, "config"):
        payload["motion_config"] = model.config.motion_config
        payload["seed"] = model.config.seed
        payload["split"] = model.config.dataset_split

    for name in (*_MODULES, "context_encoder", "flow_estimator"):
        module = getattr(model, name, None)
        if isinstance(module, nn.Module) and (name in _MODULES or any(p.requires_grad for p in module.parameters())):
            payload[name] = module.state_dict()

    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()

    temporary = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    strict: bool = True,
) -> tuple[dict[str, Any], int, torch.optim.Optimizer | None]:
    """Check flow semantics before loading any tensors, even with strict=False."""
    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"[Checkpoint] File not found at {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if hasattr(model, "config"):
        saved = checkpoint.get("motion_config")
        current = model.config.motion_config
        if saved is None:
            if current["source"] != "legacy_raw" or current["patch_size"] != 16 or current["pos"]:
                raise ValueError("Legacy checkpoint lacks motion metadata. Use MOTION_SOURCE=legacy_raw "
                                 "or unset RESUME_CHECKPOINT to train a new variant.")
        elif saved != current:
            raise ValueError(f"Incompatible motion configuration: checkpoint={saved}, current={current}. "
                             "Unset RESUME_CHECKPOINT to train a new variant.")

    for module_name in (*_MODULES, "context_encoder", "flow_estimator"):
        if module_name in checkpoint and hasattr(model, module_name):
            module = getattr(model, module_name)
            if module is not None and isinstance(module, nn.Module):
                module.load_state_dict(checkpoint[module_name], strict=strict)

    epoch = checkpoint["epoch"]
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint, epoch, optimizer
