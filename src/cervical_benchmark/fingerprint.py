from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


FINGERPRINT_VERSION = 1
CORE_CODE_FILES = (
    "artifacts.py",
    "data.py",
    "engine.py",
    "fingerprint.py",
    "metrics.py",
    "models.py",
    "profiling.py",
    "protocol.py",
    "train.py",
)


def resolved_training_config(
    config: dict[str, Any],
    model_name: str,
    *,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    training = dict(config["training"])
    training.update(config["benchmark"].get("model_overrides", {}).get(model_name, {}))
    if epochs_override is not None:
        training["epochs"] = int(epochs_override)
    training["effective_batch_size"] = int(training["batch_size"]) * int(
        training.get("gradient_accumulation_steps", 1)
    )
    return training


def protocol_fingerprint(
    config: dict[str, Any],
    model_name: str,
    samples: pd.DataFrame,
    *,
    seed: int,
    fold: int | None,
    epochs_override: int | None = None,
) -> tuple[str, dict[str, Any]]:
    data_config = dict(config["data"])
    data_root = Path(str(data_config["root"])).resolve()
    data_config["root"] = data_root.as_posix()
    benchmark_protocol = {
        key: value
        for key, value in config["benchmark"].items()
        if key not in {"models", "model_overrides", "output_dir", "continue_on_error", "refresh_completed_metrics_workbook"}
    }
    payload = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "model_name": model_name,
        "seed": int(seed),
        "fold": fold,
        "data": data_config,
        "training": resolved_training_config(
            config, model_name, epochs_override=epochs_override
        ),
        "benchmark_protocol": benchmark_protocol,
        "artifacts": config.get("artifacts", {}),
        "sample_manifest_sha256": sample_manifest_hash(samples, data_root),
        "core_code_sha256": core_code_hash(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), payload


def sample_manifest_hash(samples: pd.DataFrame, data_root: Path) -> str:
    digest = hashlib.sha256()
    columns = ["path", "label", "class_name", "source_group"]
    missing = [column for column in columns if column not in samples]
    if missing:
        raise ValueError(f"Cannot fingerprint samples; missing columns: {missing}")
    ordered = samples.sort_values(columns).reset_index(drop=True)
    for row in ordered.itertuples(index=False):
        path = Path(str(row.path)).resolve()
        try:
            relative = path.relative_to(data_root).as_posix()
        except ValueError:
            relative = path.name
        size = path.stat().st_size
        digest.update(
            f"{relative}|{int(row.label)}|{row.class_name}|{row.source_group}|{size}\n".encode(
                "utf-8"
            )
        )
    return digest.hexdigest()


def core_code_hash() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for filename in CORE_CODE_FILES:
        path = root / filename
        digest.update(filename.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()
