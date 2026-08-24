from __future__ import annotations

import argparse

from .reporting import build_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild benchmark CSV and comparison plot")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    summary = build_summary(args.output_dir)
    if summary.empty:
        print("No successful result.json files found.")
    else:
        print(summary[["model_name", "seed", "test.f1_macro", "timing.training_seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()
