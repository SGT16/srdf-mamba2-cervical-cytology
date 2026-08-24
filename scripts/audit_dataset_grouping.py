from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cervical_benchmark.data import (
    build_group_leakage_audit,
    discover_samples_from_config,
    make_grouped_cv_split,
    make_grouped_split,
)
from cervical_benchmark.utils import load_yaml


DEFAULT_CONFIGS = sorted(Path("configs/protocols").glob("*.yaml"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export split-unit and leakage audits for every configured dataset"
    )
    parser.add_argument("--configs", nargs="*", default=[str(path) for path in DEFAULT_CONFIGS])
    parser.add_argument(
        "--output",
        default="outputs/v2/protocol_audits/dataset_grouping_audit.xlsx",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overview_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    assignment_rows: list[dict[str, object]] = []

    for config_text in args.configs:
        config_path = Path(config_text)
        config = load_yaml(config_path)
        data = config["data"]
        base = {
            "config": config_path.as_posix(),
            "dataset": data.get("name"),
            "dataset_slug": data.get("slug"),
            "protocol": data.get("protocol"),
            "group_level": data.get("group_level", "source_group"),
            "group_description": data.get("group_description"),
            "split_strategy": data.get("split_strategy", "holdout"),
            "split_seed": int(data.get("split_seed", 42)),
            "grouping_verified": data.get("grouping_verified"),
        }
        try:
            samples = discover_samples_from_config(data)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            overview_rows.append(
                {**base, "status": "BLOCKED", "reason": str(exc)}
            )
            continue

        overview_rows.append(
            {
                **base,
                "status": "READY",
                "reason": "",
                "samples": int(len(samples)),
                "groups": int(samples["source_group"].nunique()),
                "classes": int(samples["class_name"].nunique()),
            }
        )
        if data.get("split_strategy", "holdout") == "stratified_group_kfold":
            folds: list[int | None] = list(range(int(data.get("num_folds", 5))))
        else:
            folds = [None]
        for fold in folds:
            if fold is None:
                split = make_grouped_split(
                    samples,
                    seed=base["split_seed"],
                    val_fraction=float(data.get("val_fraction", 0.15)),
                    test_fraction=float(data.get("test_fraction", 0.15)),
                )
            else:
                split = make_grouped_cv_split(
                    samples,
                    seed=base["split_seed"],
                    fold=fold,
                    num_folds=int(data.get("num_folds", 5)),
                )
            audit = build_group_leakage_audit(split)
            fold_rows.append(
                {
                    **base,
                    "fold": fold,
                    "leakage_audit_passed": audit["passed"],
                    **audit["group_counts"],
                    **audit["pairwise_intersection_counts"],
                }
            )
            counts = split.groupby(["split", "class_name"]).size()
            for (split_name, class_name), count in counts.items():
                class_rows.append(
                    {
                        **base,
                        "fold": fold,
                        "split": split_name,
                        "class_name": class_name,
                        "sample_count": int(count),
                    }
                )
            grouped = split.groupby("source_group", sort=True).agg(
                split=("split", "first"),
                sample_count=("path", "size"),
                class_count=("class_name", "nunique"),
            )
            for group, row in grouped.iterrows():
                assignment_rows.append(
                    {
                        "dataset_slug": data.get("slug"),
                        "fold": fold,
                        "source_group": group,
                        "split": row["split"],
                        "sample_count": int(row["sample_count"]),
                        "class_count": int(row["class_count"]),
                    }
                )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output) as writer:
        pd.DataFrame(overview_rows).to_excel(writer, sheet_name="dataset_overview", index=False)
        pd.DataFrame(fold_rows).to_excel(writer, sheet_name="fold_leakage_audit", index=False)
        pd.DataFrame(class_rows).to_excel(writer, sheet_name="class_split_counts", index=False)
        pd.DataFrame(assignment_rows).to_excel(
            writer, sheet_name="group_assignments", index=False
        )
    print(f"Dataset grouping audit: {output}")


if __name__ == "__main__":
    main()
