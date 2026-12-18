"""Versioned, tensor-only checkpoint serialization."""

from __future__ import annotations

from pathlib import Path

import torch

from .model import BrainSymphony


def save_checkpoint(model, path, version="custom"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_version": version,
            "architecture": model.config,
            "state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            },
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if set(payload) != {
        "format_version",
        "model_version",
        "architecture",
        "state_dict",
    }:
        raise ValueError("Unexpected checkpoint fields.")
    if payload["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format.")
    model = BrainSymphony(payload["architecture"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()
