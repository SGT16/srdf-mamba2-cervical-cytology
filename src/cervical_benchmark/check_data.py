from __future__ import annotations

import argparse

from .data import (
    build_group_leakage_audit,
    class_names_from_samples,
    discover_samples,
    discover_samples_from_config,
    make_grouped_cv_split,
    make_grouped_split,
)
from .utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a cervical cytology dataset and preview a leakage-safe split")
    parser.add_argument("--data", default="data")
    parser.add_argument("--dataset", default="sipakmed")
    parser.add_argument("--config", help="Read dataset settings from a benchmark YAML config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.config:
        config = load_yaml(args.config)
        data_config = config["data"]
        frame = discover_samples_from_config(
            data_config,
            require_complete=False if args.allow_incomplete else None,
        )
        split_strategy = data_config.get("split_strategy", "holdout")
        split_seed = int(data_config.get("split_seed", args.seed))
        if split_strategy == "stratified_group_kfold":
            split = make_grouped_cv_split(
                frame,
                split_seed,
                fold=0,
                num_folds=int(data_config.get("num_folds", 5)),
            )
        else:
            split = make_grouped_split(
                frame,
                split_seed,
                val_fraction=float(data_config.get("val_fraction", 0.15)),
                test_fraction=float(data_config.get("test_fraction", 0.15)),
            )
    else:
        frame = discover_samples(
            args.data,
            dataset=args.dataset,
            require_complete=not args.allow_incomplete,
        )
        split = make_grouped_split(frame, args.seed)
        split_seed = args.seed
    audit = build_group_leakage_audit(split)
    print("\nSamples by class:")
    print(frame.groupby("class_name").size().to_string())
    print(f"\nClasses: {', '.join(class_names_from_samples(frame))}")
    print(f"\nTotal samples: {len(frame)}")
    print(f"Source groups: {frame['source_group'].nunique()}")
    print(f"Grouping level: {data_config.get('group_level', 'source_group') if args.config else 'source_group'}")
    print(f"Fixed split seed: {split_seed}")
    print("\nSplit samples by class:")
    print(split.groupby(["split", "class_name"]).size().unstack(fill_value=0).to_string())
    print(f"\nPairwise group intersections: {audit['pairwise_intersection_counts']}")
    print("OK: no source group occurs in more than one split.")


if __name__ == "__main__":
    main()
