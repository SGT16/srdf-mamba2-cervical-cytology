from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "protocols"
OUTPUT = ROOT / ".cache" / "cervical_results_catalog.json"

RESULT_ROOTS = {
    "current_valid": ROOT / "outputs" / "protocols",
    "archived_effective_batch16": ROOT / "outputs" / "archived_effective_batch16",
    "archived_vmamba_no_oflex": ROOT / "outputs" / "archived_vmamba_no_oflex",
    "archived_invalid_group_prefix": ROOT / "outputs" / "archived_invalid_group_prefix",
}

ARCHIVE_NOTES = {
    "current_valid": "Canonical output; valid under the current split and batch audit.",
    "archived_effective_batch16": "Effective batch was 16; repeat with effective batch 32.",
    "archived_vmamba_no_oflex": "VMamba used a fallback scan kernel; timing must be repeated with OFlex.",
    "archived_invalid_group_prefix": "Source group contained the class label; split is invalid and must be repeated.",
}


def nested(value: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def flatten_result(payload: dict[str, Any], source_status: str, path: Path) -> dict[str, Any]:
    dataset = payload.get("dataset", {})
    timing = payload.get("timing", {})
    inference = timing.get("inference", {})
    test = payload.get("test", {})
    parameters = payload.get("parameters", {})
    complexity = payload.get("complexity", {})
    training = payload.get("training_config", {})
    hardware = payload.get("hardware", {})
    return {
        "source_status": source_status,
        "status_note": ARCHIVE_NOTES[source_status],
        "relative_path": path.relative_to(ROOT).as_posix(),
        "dataset_slug": dataset.get("slug"),
        "base_dataset": dataset.get("base_slug"),
        "protocol": dataset.get("protocol"),
        "dataset_name": dataset.get("name"),
        "task": dataset.get("task"),
        "num_samples": dataset.get("num_samples"),
        "num_source_groups": dataset.get("num_source_groups"),
        "class_names": dataset.get("class_names", []),
        "class_counts": dataset.get("class_counts", {}),
        "model_name": payload.get("model_name"),
        "family": payload.get("family"),
        "implementation": payload.get("implementation"),
        "taxonomy": payload.get("taxonomy"),
        "paper_url": payload.get("paper_url"),
        "pretrained": payload.get("pretrained"),
        "seed": payload.get("seed"),
        "fold": payload.get("fold"),
        "precision_mode": payload.get("precision"),
        "accuracy": test.get("accuracy"),
        "balanced_accuracy": test.get("balanced_accuracy"),
        "precision_macro": test.get("precision_macro"),
        "recall_macro": test.get("recall_macro"),
        "f1_macro": test.get("f1_macro"),
        "f1_weighted": test.get("f1_weighted"),
        "mcc": test.get("mcc"),
        "cohen_kappa": test.get("cohen_kappa"),
        "roc_auc_macro": test.get("roc_auc_ovr_macro"),
        "average_precision_macro": test.get("average_precision_macro"),
        "specificity_macro": test.get("specificity_macro"),
        "npv_macro": test.get("npv_macro"),
        "log_loss": test.get("log_loss"),
        "brier_score": test.get("brier_score_multiclass"),
        "ece": test.get("expected_calibration_error"),
        "epochs_completed": timing.get("epochs_completed"),
        "best_epoch": timing.get("best_epoch"),
        "seconds_per_epoch": timing.get("seconds_per_epoch"),
        "training_seconds": timing.get("training_seconds"),
        "latency_mean_ms": inference.get("latency_mean_ms", timing.get("batch1_latency_ms")),
        "latency_p95_ms": inference.get("latency_p95_ms"),
        "throughput_images_s": inference.get("throughput_images_per_second"),
        "peak_gpu_memory_mib": timing.get("peak_gpu_memory_mib"),
        "parameters_total": parameters.get("total"),
        "parameters_trainable": parameters.get("trainable"),
        "fvcore_gflops": complexity.get("fvcore_gflops"),
        "fvcore_complete": complexity.get("fvcore_complete"),
        "flop_lower_bound_gflops": complexity.get("module_hook_lower_bound_gflops"),
        "physical_batch": training.get("batch_size"),
        "gradient_accumulation": training.get("gradient_accumulation_steps", 1),
        "effective_batch": training.get("effective_batch_size"),
        "configured_epochs": training.get("epochs"),
        "augmentation_policy": nested(payload, "data_config", "augmentation_policy"),
        "image_size": nested(payload, "data_config", "image_size"),
        "gpu": hardware.get("gpu"),
        "driver": hardware.get("nvidia_driver"),
        "cuda_runtime": hardware.get("cuda_runtime"),
        "torch_version": hardware.get("torch_version"),
    }


def collect_results() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_status, root in RESULT_ROOTS.items():
        if not root.exists():
            continue
        for path in sorted(root.rglob("result.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if payload.get("status") == "ok":
                rows.append(flatten_result(payload, source_status, path))
    return rows


def inventory_for_protocol(
    data: dict[str, Any], results: list[dict[str, Any]]
) -> tuple[dict[str, int], int, int]:
    slug = str(data["slug"])
    manifest = data.get("manifest")
    if manifest:
        manifest_path = ROOT / str(data["root"]) / str(manifest["file"])
        frame = pd.read_csv(manifest_path)
        class_column = str(manifest["class_column"])
        group_column = manifest.get("group_column")
        class_map = {str(key): str(value) for key, value in (data.get("class_map") or {}).items()}
        labels = frame[class_column].astype(str).map(lambda value: class_map.get(value, value))
        allowed = set(map(str, data.get("class_order") or labels.unique().tolist()))
        labels = labels[labels.isin(allowed)]
        filtered = frame.loc[labels.index]
        counts = labels.value_counts().to_dict()
        return (
            {str(name): int(count) for name, count in counts.items()},
            int(len(filtered)),
            int(filtered[str(group_column)].astype(str).nunique()) if group_column else int(len(filtered)),
        )

    existing = next((row for row in results if row["dataset_slug"] == slug), None)
    if existing is not None:
        return (
            {str(name): int(count) for name, count in existing["class_counts"].items()},
            int(existing["num_samples"]),
            int(existing["num_source_groups"]),
        )
    return {}, 0, 0


def main() -> None:
    results = collect_results()
    configs: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    dataset_inventory: list[dict[str, Any]] = []

    result_index = {
        (row["source_status"], row["dataset_slug"], row["model_name"], row["seed"], row["fold"]): row
        for row in results
    }

    for config_path in sorted(CONFIG_ROOT.glob("*.yaml")):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        data = config["data"]
        benchmark = config["benchmark"]
        models = list(benchmark["models"])
        seeds = list(benchmark["seeds"])
        folds = list(benchmark.get("folds", [None]))
        slug = str(data["slug"])
        expected = len(models) * len(seeds) * len(folds)
        completed = 0
        for model in models:
            for seed in seeds:
                for fold in folds:
                    key = ("current_valid", slug, model, seed, fold)
                    if key in result_index:
                        completed += 1
                        continue
                    reasons = []
                    for archive_status in (
                        "archived_effective_batch16",
                        "archived_vmamba_no_oflex",
                        "archived_invalid_group_prefix",
                    ):
                        if (archive_status, slug, model, seed, fold) in result_index:
                            reasons.append(ARCHIVE_NOTES[archive_status])
                    if model.startswith("srdf_mamba"):
                        reasons.append("New SRDF A1-A7 clean-name ablation has not yet run.")
                    if not reasons:
                        reasons.append("No completed current run was found.")
                    pending.append(
                        {
                            "dataset_slug": slug,
                            "base_dataset": data.get("base_slug"),
                            "protocol": data.get("protocol"),
                            "model_name": model,
                            "seed": seed,
                            "fold": fold,
                            "reason": " ".join(dict.fromkeys(reasons)),
                            "config": config_path.relative_to(ROOT).as_posix(),
                        }
                    )
        configs.append(
            {
                "dataset_slug": slug,
                "base_dataset": data.get("base_slug"),
                "dataset_name": data.get("name"),
                "protocol": data.get("protocol"),
                "task": data.get("task"),
                "models_expected": len(models),
                "folds_expected": len(folds),
                "expected_runs": expected,
                "completed_current_runs": completed,
                "pending_runs": expected - completed,
                "completion_fraction": completed / expected if expected else 0.0,
                "config": config_path.relative_to(ROOT).as_posix(),
            }
        )

        counts, total_samples, source_groups = inventory_for_protocol(data, results)
        class_order = [str(name) for name in data.get("class_order") or sorted(counts)]
        for class_name in class_order:
            if class_name not in counts:
                continue
            dataset_inventory.append(
                {
                    "dataset_slug": slug,
                    "base_dataset": data.get("base_slug"),
                    "dataset_name": data.get("name"),
                    "protocol": data.get("protocol"),
                    "class_name": class_name,
                    "sample_count": int(counts[class_name]),
                    "total_samples": total_samples,
                    "source_groups": source_groups,
                    "augmentation_policy": data.get("augmentation_policy"),
                    "split_strategy": data.get("split_strategy"),
                    "num_folds": data.get("num_folds"),
                }
            )

    current_models = {
        model
        for config_path in CONFIG_ROOT.glob("*.yaml")
        for model in yaml.safe_load(config_path.read_text(encoding="utf-8"))["benchmark"]["models"]
    }
    for row in results:
        row["in_current_protocol"] = row["model_name"] in current_models

    payload = {
        "generated_at": "2026-07-03",
        "current_model_count": len(current_models),
        "results": results,
        "protocol_status": configs,
        "pending_runs": pending,
        "dataset_inventory": dataset_inventory,
        "archive_notes": ARCHIVE_NOTES,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Catalog: {OUTPUT.relative_to(ROOT)}")
    print(f"Current canonical results: {sum(row['source_status'] == 'current_valid' for row in results)}")
    print(f"Current-protocol completed: {sum(row['completed_current_runs'] for row in configs)}")
    print(f"Pending current-protocol runs: {len(pending)}")
    print(f"Archived results: {sum(row['source_status'] != 'current_valid' for row in results)}")


if __name__ == "__main__":
    main()
