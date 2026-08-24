from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from cervical_benchmark.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
)
from cervical_benchmark.reporting import save_table
from cervical_benchmark.utils import save_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute source-group bootstrap intervals from seed-averaged "
            "out-of-fold predictions."
        )
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        default=[
            "outputs/v2/standalone/core",
            "outputs/v2/standalone/progressive",
            "outputs/v2/standalone/ablation",
        ],
    )
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument(
        "--output",
        default=(
            "outputs/v2/live_results/"
            "oof_group_bootstrap_confidence_intervals.json"
        ),
    )
    args = parser.parse_args()

    grouped = _collect_predictions([Path(root) for root in args.roots])
    rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    grouped_items = sorted(grouped.items())
    print(
        f"Starting OOF post-processing for {len(grouped_items)} "
        "dataset-model combinations.",
        flush=True,
    )
    for item_index, ((dataset, model_name), entries) in enumerate(
        grouped_items,
        start=1,
    ):
        averaged, metadata = _average_seed_predictions(
            entries,
            expected_seeds=args.expected_seeds,
            expected_folds=args.expected_folds,
        )
        probability_columns = metadata["probability_columns"]
        class_names = metadata["class_names"]
        targets = averaged["true_index"].to_numpy(dtype=int)
        probabilities = averaged[probability_columns].to_numpy(dtype=float)
        groups = averaged["source_group"].astype(str).to_numpy()
        print(
            f"postprocess={item_index}/{len(grouped_items)} "
            f"dataset={dataset} model={model_name} "
            f"oof_samples={len(averaged)} source_groups={averaged['source_group'].nunique()} "
            f"bootstrap_samples={args.bootstrap_samples}",
            flush=True,
        )
        point = classification_metrics(targets, probabilities, class_names)
        for fold, fold_frame in averaged.groupby("fold", sort=True):
            fold_targets = fold_frame["true_index"].to_numpy(dtype=int)
            fold_probabilities = fold_frame[probability_columns].to_numpy(dtype=float)
            fold_metrics = classification_metrics(
                fold_targets,
                fold_probabilities,
                class_names,
            )
            fold_row: dict[str, object] = {
                "dataset.slug": dataset,
                "dataset.name": metadata["dataset_name"],
                "dataset.protocol": metadata["protocol"],
                "family": metadata["family"],
                "publication_name": metadata["publication_name"],
                "implementation": metadata["implementation"],
                "model_name": model_name,
                "fold": int(fold),
                "seeds_averaged": args.expected_seeds,
                "oof_samples": int(len(fold_frame)),
                "source_groups": int(fold_frame["source_group"].nunique()),
            }
            for metric, value in fold_metrics.items():
                if isinstance(value, (int, float)):
                    fold_row[f"test.{metric}"] = _finite_or_none(value)
            fold_rows.append(fold_row)
        intervals = bootstrap_confidence_intervals(
            targets,
            probabilities,
            samples=args.bootstrap_samples,
            confidence_level=args.confidence_level,
            seed=42,
            groups=groups,
        )
        row: dict[str, object] = {
            "Dataset": metadata["dataset_name"],
            "Protocol": metadata["protocol"],
            "Family": metadata["family"],
            "Model": metadata["publication_name"] or metadata["implementation"],
            "Model ID": model_name,
            "OOF samples": int(len(averaged)),
            "Source groups": int(averaged["source_group"].nunique()),
            "Seeds averaged": args.expected_seeds,
            "Folds": args.expected_folds,
            "Bootstrap samples": args.bootstrap_samples,
            "Confidence level": args.confidence_level,
        }
        for metric, interval in intervals.items():
            row[f"{metric} Estimate"] = _finite_or_none(point.get(metric))
            row[f"{metric} CI Lower"] = _finite_or_none(interval.get("lower"))
            row[f"{metric} CI Upper"] = _finite_or_none(interval.get("upper"))
            row[f"{metric} Valid resamples"] = interval.get(
                "valid_bootstrap_samples"
            )
        rows.append(row)
        print(
            f"postprocess_completed={item_index}/{len(grouped_items)} "
            f"dataset={dataset} model={model_name}",
            flush=True,
        )

    fold_aggregate_rows = _aggregate_seed_averaged_folds(fold_rows)
    output = Path(args.output)
    save_json(
        {
            "method": (
                "source-group cluster bootstrap on training-seed-averaged "
                "out-of-fold probabilities"
            ),
            "fold_statistics_method": (
                "three training seeds averaged at the probability level within "
                "each fold; mean and sample standard deviation computed across "
                "five folds"
            ),
            "rows": rows,
            "fold_rows": fold_rows,
            "fold_aggregate_rows": fold_aggregate_rows,
        },
        output,
    )
    save_table(
        pd.DataFrame(fold_rows),
        output.with_name("seed_averaged_fold_metrics.xlsx"),
        index=False,
    )
    save_table(
        pd.DataFrame(fold_aggregate_rows),
        output.with_name("seed_averaged_fold_aggregate.xlsx"),
        index=False,
    )
    print(
        f"OOF group bootstrap and fold statistics: {output} "
        f"({len(rows)} model-dataset rows, {len(fold_rows)} fold rows)"
    )


def _aggregate_seed_averaged_folds(
    fold_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    frame = pd.DataFrame(fold_rows)
    if frame.empty:
        return []
    identity_columns = [
        "dataset.slug",
        "dataset.name",
        "dataset.protocol",
        "family",
        "publication_name",
        "implementation",
        "model_name",
    ]
    metric_columns = [column for column in frame if column.startswith("test.")]
    rows: list[dict[str, object]] = []
    for identity, group in frame.groupby(identity_columns, dropna=False, sort=True):
        row = dict(zip(identity_columns, identity, strict=True))
        row["runs"] = int(len(group) * int(group["seeds_averaged"].iloc[0]))
        row["folds"] = int(group["fold"].nunique())
        row["seeds_averaged"] = int(group["seeds_averaged"].iloc[0])
        row["uncertainty_unit"] = "seed-averaged fold"
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}.mean"] = _finite_or_none(values.mean())
            row[f"{metric}.std"] = _finite_or_none(values.std(ddof=1))
        rows.append(row)
    return rows


def _collect_predictions(
    roots: list[Path],
) -> dict[tuple[str, str], list[tuple[dict, pd.DataFrame]]]:
    grouped: dict[tuple[str, str], list[tuple[dict, pd.DataFrame]]] = {}
    result_paths = [
        result_path
        for root in roots
        for result_path in sorted(root.rglob("result.json"))
    ]
    print(
        f"Loading {len(result_paths)} completed result/prediction pairs...",
        flush=True,
    )
    for result_index, result_path in enumerate(result_paths, start=1):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") != "ok":
            continue
        predictions_path = result_path.with_name("test_predictions.xlsx")
        if not predictions_path.exists():
            raise FileNotFoundError(
                f"Missing test predictions for {result_path}: {predictions_path}"
            )
        dataset = str(result.get("dataset", {}).get("slug", "dataset"))
        model_name = str(result.get("model_name", "model"))
        grouped.setdefault((dataset, model_name), []).append(
            (result, pd.read_excel(predictions_path))
        )
        if result_index % 100 == 0 or result_index == len(result_paths):
            print(
                f"predictions_loaded={result_index}/{len(result_paths)}",
                flush=True,
            )
    if not grouped:
        raise RuntimeError("No completed standalone predictions were found")
    return grouped


def _average_seed_predictions(
    entries: list[tuple[dict, pd.DataFrame]],
    *,
    expected_seeds: int,
    expected_folds: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    frames: list[pd.DataFrame] = []
    reference = entries[0][0]
    for result, frame in entries:
        frame = frame.copy()
        frame.insert(0, "seed", int(result["seed"]))
        frame.insert(0, "fold", int(result["fold"]))
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    folds = sorted(combined["fold"].unique().tolist())
    if len(folds) != expected_folds:
        raise ValueError(
            f"Expected {expected_folds} folds, found {len(folds)}: {folds}"
        )
    probability_columns = [
        column for column in combined if column.startswith("probability_")
    ]
    keys = ["fold", "path"]
    metadata_columns = [
        "source_group",
        "true_label",
        "true_index",
    ]
    consistency = combined.groupby(keys)[metadata_columns].nunique(dropna=False)
    if (consistency > 1).any().any():
        raise ValueError("Seed predictions disagree on OOF sample metadata")
    grouped = combined.groupby(keys, sort=True, dropna=False)
    seed_counts = grouped["seed"].nunique()
    if not (seed_counts == expected_seeds).all():
        raise ValueError(
            "At least one OOF sample does not contain the expected number of seeds"
        )
    averaged = grouped[probability_columns].mean().reset_index()
    for column in metadata_columns:
        averaged[column] = grouped[column].first().to_numpy()
    if averaged["path"].duplicated().any():
        raise ValueError("At least one OOF image appears in more than one fold")
    dataset = reference.get("dataset", {})
    class_names = list(dataset.get("class_names", []))
    if len(class_names) != len(probability_columns):
        raise ValueError("Class metadata and probability columns do not agree")
    return averaged, {
        "dataset_name": dataset.get("name", dataset.get("slug", "")),
        "protocol": dataset.get("protocol", ""),
        "family": reference.get("family", ""),
        "publication_name": reference.get("publication_name", ""),
        "implementation": reference.get(
            "implementation",
            reference.get("model_name", ""),
        ),
        "class_names": class_names,
        "probability_columns": probability_columns,
    }


def _finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


if __name__ == "__main__":
    main()
