from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize validation-only sensitivity probes")
    parser.add_argument(
        "--root", default="outputs/v2/pilots/hyperparameter_sensitivity"
    )
    args = parser.parse_args()
    root = Path(args.root)
    rows = []
    for path in root.rglob("result.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "validation_probe":
            continue
        training = result["training_config"]
        rows.append(
            {
                "dataset": result["dataset"]["slug"],
                "model": result["model_name"],
                "seed": result["seed"],
                "fold": result["fold"],
                "learning_rate": training["learning_rate"],
                "weight_decay": training["weight_decay"],
                "early_stopping_min_epochs": training["early_stopping_min_epochs"],
                "best_validation_macro_f1": result["validation"]["best_f1_macro"],
                "best_epoch": result["validation"]["best_epoch"],
                "epochs_completed": result["timing"]["epochs_completed"],
                "result_path": path.as_posix(),
            }
        )
    if not rows:
        print("No completed validation probes found.")
        return
    frame = pd.DataFrame(rows).sort_values(
        ["dataset", "model", "best_validation_macro_f1"],
        ascending=[True, True, False],
    )
    output = root / "validation_sensitivity_summary.xlsx"
    frame.to_excel(output, index=False)
    print(f"Summary: {output}")


if __name__ == "__main__":
    main()
