"""Device and dtype selection, so the same code runs on CUDA, Apple Silicon and CPU."""

from __future__ import annotations

import torch


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device, precision: str = "auto") -> torch.dtype:
    """fp16 on CUDA, fp32 elsewhere unless asked otherwise."""
    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.float16 if device.type == "cuda" else torch.float32
