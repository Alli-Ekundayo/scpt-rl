"""Common utility functions for SCPT-RL."""
from __future__ import annotations

import contextlib
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml


def select_device():
    """Select the best available PyTorch device (CUDA, MPS, or CPU)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    import torch

    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)


def configure_torch_backends(allow_tf32: bool = True) -> None:
    """Enable TF32 matmul/cuDNN acceleration on Ampere+ CUDA GPUs when requested."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    if allow_tf32 and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def resolve_amp_dtype(device, precision: str | None = "auto"):
    """Resolve config precision string ('auto', 'bf16', 'fp16', 'fp32') to a torch.dtype or None.

    Autocast is only activated on CUDA devices; CPU/MPS run in fp32 to avoid
    emulated-bf16 slowdowns or unsupported ops.
    """
    import torch

    if precision is None:
        return None
    mode = str(precision).strip().lower()
    if mode in ("fp32", "float32", "none", "off", "false"):
        return None
    if getattr(device, "type", str(device)) != "cuda" or not torch.cuda.is_available():
        return None
    if mode in ("auto", "bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None
    if mode in ("fp16", "float16"):
        return torch.float16
    raise ValueError(f"Unsupported precision mode: {precision!r}")


def get_autocast_context(device, precision: str | None = "auto"):
    """Return an AMP autocast context manager (or nullcontext when running fp32)."""
    import torch

    amp_dtype = resolve_amp_dtype(device, precision)
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)


def dict_to_ns(d: dict[str, Any]) -> SimpleNamespace:
    """Recursively convert nested dicts into SimpleNamespace for dot-access."""
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, dict_to_ns(v) if isinstance(v, dict) else v)
    return ns


def ns_to_dict(ns: SimpleNamespace) -> dict[str, Any]:
    """Recursively convert SimpleNamespace back to plain dict for serialization."""
    out = {}
    for k, v in vars(ns).items():
        out[k] = ns_to_dict(v) if isinstance(v, SimpleNamespace) else v
    return out


def load_cfg(path: str) -> SimpleNamespace:
    """Load a YAML config file into a SimpleNamespace."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return dict_to_ns(raw if raw is not None else {})


def polygon_area(points: list) -> float:
    """Unsigned area of a simple polygon via the shoelace formula.
    
    Points can be [x, y] lists/tuples or {"x": ..., "y": ...} dicts.
    Returns 0.0 for degenerate polygons (< 3 points).
    """
    if len(points) < 3:
        return 0.0
    s = 0.0
    n = len(points)
    for i in range(n):
        j = (i + 1) % n
        x_i, y_i = points[i] if isinstance(points[i], (list, tuple)) else (points[i]["x"], points[i]["y"])
        x_j, y_j = points[j] if isinstance(points[j], (list, tuple)) else (points[j]["x"], points[j]["y"])
        s += x_i * y_j - x_j * y_i
    return abs(s) * 0.5


def validate_cfg(cfg: SimpleNamespace, required_paths: list[str]) -> None:
    """Validate that all required dot-separated paths exist in a SimpleNamespace.
    
    Raises AttributeError with a clear message if any field is missing.
    Example: validate_cfg(cfg, ["ppo.clip_eps", "ppo.gamma", "model.d"])
    """
    for path in required_paths:
        obj = cfg
        for part in path.split("."):
            if not hasattr(obj, part):
                raise AttributeError(
                    f"Config missing required field '{path}' "
                    f"(failed at '{part}'). Check your YAML config file."
                )
            obj = getattr(obj, part)
