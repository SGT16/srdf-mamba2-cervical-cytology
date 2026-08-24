from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit completed benchmark runs and protocol configs for comparable "
            "training settings such as effective batch size, epoch budget, image size, "
            "augmentation policy, and split strategy."
        )
    )
    parser.add_argument("--results-root", default="outputs/v2/standalone")
    parser.add_argument("--configs-root", default="configs/protocols")
    parser.add_argument("--expected-effective-batch-size", type=int, default=64)
    parser.add_argument("--destination", default="outputs/v2/protocol_fairness_audit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)

    config_frame = audit_configs(Path(args.configs_root), args.expected_effective_batch_size)
    run_frame = audit_completed_runs(Path(args.results_root), args.expected_effective_batch_size)

    output_path = destination / "protocol_fairness_audit.xlsx"
    with pd.ExcelWriter(output_path) as writer:
        config_frame.to_excel(writer, sheet_name="config_model_settings", index=False)
        config_frame[config_frame["effective_batch_size"] != args.expected_effective_batch_size].to_excel(
            writer, sheet_name="config_batch_mismatch", index=False
        )
        run_frame.to_excel(writer, sheet_name="completed_runs", index=False)
        if not run_frame.empty:
            run_frame[run_frame["needs_effective_batch_rerun"]].to_excel(
                writer, sheet_name="rerun_effective_batch", index=False
            )
            summary = (
                run_frame.groupby(["dataset_slug", "model"], dropna=False)
                .agg(
                    runs=("result_path", "count"),
                    min_effective_batch=("effective_batch_size", "min"),
                    max_effective_batch=("effective_batch_size", "max"),
                    needs_rerun=("needs_effective_batch_rerun", "max"),
                    min_epochs_completed=("epochs_completed", "min"),
                    max_epochs_completed=("epochs_completed", "max"),
                )
                .reset_index()
            )
            summary.to_excel(writer, sheet_name="summary_by_model", index=False)

    print(f"Protocol fairness audit written to: {output_path}")
    if not run_frame.empty:
        print(f"Completed runs: {len(run_frame)}")
        print(f"Runs needing effective-batch rerun: {int(run_frame['needs_effective_batch_rerun'].sum())}")
    mismatched_configs = int(
        (config_frame["effective_batch_size"] != args.expected_effective_batch_size).sum()
    )
    print(f"Config model settings with mismatched effective batch: {mismatched_configs}")


def audit_configs(configs_root: Path, expected_effective_batch_size: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for config_path in sorted(configs_root.glob("*.yaml")):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        data = config["data"]
        training = config["training"]
        benchmark = config["benchmark"]
        base_batch = int(training["batch_size"])
        base_accumulation = int(training.get("gradient_accumulation_steps", 1))
        for model in benchmark["models"]:
            override = benchmark.get("model_overrides", {}).get(model, {})
            physical_batch = int(override.get("batch_size", base_batch))
            accumulation = int(
                override.get("gradient_accumulation_steps", base_accumulation)
            )
            effective_batch = physical_batch * accumulation
            rows.append(
                {
                    "config": config_path.as_posix(),
                    "dataset_slug": data.get("slug"),
                    "base_dataset": data.get("base_slug", data.get("slug")),
                    "protocol": data.get("protocol"),
                    "model": model,
                    "physical_batch_size": physical_batch,
                    "gradient_accumulation_steps": accumulation,
                    "effective_batch_size": effective_batch,
                    "expected_effective_batch_size": expected_effective_batch_size,
                    "epochs": training.get("epochs"),
                    "learning_rate": training.get("learning_rate"),
                    "weight_decay": training.get("weight_decay"),
                    "image_size": data.get("image_size"),
                    "augmentation_policy": data.get("augmentation_policy"),
                    "split_strategy": data.get("split_strategy"),
                    "split_seed": data.get("split_seed"),
                    "group_level": data.get("group_level"),
                    "grouping_verified": data.get("grouping_verified"),
                    "num_folds": data.get("num_folds"),
                    "pretrained": training.get("pretrained"),
                }
            )
    return pd.DataFrame(rows)


def audit_completed_runs(results_root: Path, expected_effective_batch_size: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for result_path in sorted(results_root.rglob("result.json")):
        with result_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        training = result.get("training_config", {}) or {}
        data = result.get("data_config", {}) or {}
        dataset = result.get("dataset", {}) or {}
        physical_batch = _as_int(training.get("batch_size"))
        accumulation = _as_int(training.get("gradient_accumulation_steps", 1))
        effective_batch = _as_int(training.get("effective_batch_size"))
        if effective_batch is None and physical_batch is not None and accumulation is not None:
            effective_batch = physical_batch * accumulation
        rows.append(
            {
                "result_path": result_path.as_posix(),
                "dataset_slug": dataset.get("slug"),
                "base_dataset": dataset.get("base_slug"),
                "protocol": dataset.get("protocol"),
                "model": result.get("model_name"),
                "family": result.get("family"),
                "fold": result.get("fold"),
                "epochs_configured": training.get("epochs"),
                "epochs_completed": (result.get("timing") or {}).get("epochs_completed"),
                "physical_batch_size": physical_batch,
                "gradient_accumulation_steps": accumulation,
                "effective_batch_size": effective_batch,
                "expected_effective_batch_size": expected_effective_batch_size,
                "needs_effective_batch_rerun": effective_batch != expected_effective_batch_size,
                "learning_rate": training.get("learning_rate"),
                "weight_decay": training.get("weight_decay"),
                "image_size": data.get("image_size"),
                "augmentation_policy": data.get("augmentation_policy"),
                "split_strategy": data.get("split_strategy"),
                "training_seed": result.get("training_seed", result.get("seed")),
                "split_seed": result.get("split_seed", data.get("split_seed")),
                "group_level": data.get("group_level"),
                "grouping_verified": data.get("grouping_verified"),
                "group_leakage_audit_passed": (
                    result.get("group_leakage_audit") or {}
                ).get("passed"),
                "pretrained": training.get("pretrained"),
            }
        )
    return pd.DataFrame(rows)


def _as_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


if __name__ == "__main__":
    main()
