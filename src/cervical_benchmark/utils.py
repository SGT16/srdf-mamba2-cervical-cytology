from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms are deliberately not forced: several Mamba CUDA
    # kernels do not have a deterministic implementation. Seeds are still logged.
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return _expand_environment(value)


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if "${" in expanded:
            raise RuntimeError(
                f"An environment variable in the configuration is not set: {value}"
            )
        return expanded
    return value


def save_json(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": str(torch.version.cuda),
    }
    for name in ("torchvision", "timm", "mamba_ssm", "mambavision", "sklearn", "pandas"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover - diagnostic only
            versions[name] = f"unavailable: {exc}"
    return versions


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU was not detected. Run this benchmark inside WSL2 with the "
            "CUDA-enabled environment created by scripts/setup_wsl.sh."
        )
    return torch.device("cuda")


def resolve_precision(requested: str, device: torch.device) -> tuple[torch.dtype | None, str]:
    requested = requested.lower()
    if requested == "auto":
        requested = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp16"
    if requested == "fp32":
        return None, "fp32"
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bfloat16; choose precision=fp16.")
        return torch.bfloat16, "bf16"
    if requested == "fp16":
        return torch.float16, "fp16"
    raise ValueError(f"Unsupported precision: {requested}")
