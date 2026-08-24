from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


MAX_ROWS_PER_SHEET = 900_000


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine fold-level test predictions into publication-ready OOF tables"
    )
    parser.add_argument("--root", default="outputs/v2/standalone")
    parser.add_argument(
        "--output", default="outputs/v2/live_results/out_of_fold_predictions.xlsx"
    )
    args = parser.parse_args()
    grouped: dict[str, list[pd.DataFrame]] = {}
    for result_path in Path(args.root).rglob("result.json"):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("status") != "ok":
            continue
        predictions_path = result_path.with_name("test_predictions.xlsx")
        if not predictions_path.exists():
            continue
        frame = pd.read_excel(predictions_path)
        frame.insert(0, "fold", result.get("fold"))
        frame.insert(0, "seed", result.get("seed"))
        frame.insert(0, "model", result.get("model_name"))
        dataset = str(result.get("dataset", {}).get("slug", "dataset"))
        frame.insert(0, "dataset", dataset)
        data_root = (
            result.get("protocol_fingerprint_payload", {})
            .get("data", {})
            .get("root", "")
        )
        frame["_data_root"] = str(data_root)
        grouped.setdefault(dataset, []).append(frame)
    if not grouped:
        print("No completed fold predictions were found.")
        return
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output) as writer:
        for dataset, frames in sorted(grouped.items()):
            combined = _average_training_seed_predictions(
                pd.concat(frames, ignore_index=True, sort=False)
            )
            combined["sample_id"] = [
                _public_sample_id(path, root)
                for path, root in zip(combined["path"], combined["_data_root"], strict=True)
            ]
            public_keys = ["dataset", "model", "fold", "sample_id"]
            if combined.duplicated(public_keys).any():
                raise ValueError(
                    "Sanitized sample IDs are not unique. Ensure each recorded path "
                    "is below the dataset root stored in result.json."
                )
            combined = combined.drop(columns=["path", "_data_root"])
            for part, start in enumerate(range(0, len(combined), MAX_ROWS_PER_SHEET), start=1):
                suffix = "" if len(combined) <= MAX_ROWS_PER_SHEET else f"_{part}"
                sheet = _sheet_name(dataset + suffix)
                combined.iloc[start : start + MAX_ROWS_PER_SHEET].to_excel(
                    writer, sheet_name=sheet, index=False
                )
    print(f"OOF predictions: {output}")


def _average_training_seed_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    probability_columns = [
        column for column in frame if column.startswith("probability_")
    ]
    if not probability_columns:
        raise ValueError("OOF predictions do not contain probability columns")
    keys = ["dataset", "model", "fold", "path"]
    metadata_columns = [
        column
        for column in ("source_group", "true_label", "true_index", "_data_root")
        if column in frame
    ]
    consistency = frame.groupby(keys, dropna=False)[metadata_columns].nunique(dropna=False)
    if not consistency.empty and (consistency > 1).any().any():
        raise ValueError("Seed predictions disagree on OOF sample metadata")
    grouped = frame.groupby(keys, sort=True, dropna=False)
    averaged = grouped[probability_columns].mean().reset_index()
    for column in metadata_columns:
        averaged[column] = grouped[column].first().to_numpy()
    averaged["training_seed_count"] = grouped["seed"].nunique().to_numpy(dtype=int)
    averaged["training_seeds"] = grouped["seed"].agg(
        lambda values: ",".join(map(str, sorted(set(values))))
    ).to_numpy()
    probabilities = averaged[probability_columns].to_numpy(dtype=float)
    averaged["predicted_index"] = probabilities.argmax(axis=1)
    class_by_index = (
        frame[["true_index", "true_label"]]
        .drop_duplicates()
        .set_index("true_index")["true_label"]
        .to_dict()
    )
    averaged["predicted_label"] = [
        class_by_index.get(index, str(index)) for index in averaged["predicted_index"]
    ]
    averaged["confidence"] = probabilities.max(axis=1)
    if "true_index" in averaged:
        averaged["correct"] = averaged["predicted_index"] == averaged["true_index"]
    return averaged


def _public_sample_id(value: object, data_root: object) -> str:
    """Return a root-relative identifier without publishing a local filesystem path."""
    raw = str(value).replace("\\", "/")
    root = str(data_root).replace("\\", "/").rstrip("/")
    if root and raw.startswith(root + "/"):
        return raw[len(root) + 1 :]
    if not raw.startswith("/") and not re.match(r"^[A-Za-z]:/", raw):
        return raw.lstrip("./")
    basename = raw.rsplit("/", maxsplit=1)[-1]
    return f"unresolved/{basename}"


def _sheet_name(value: str) -> str:
    return re.sub(r"[\\/*?:\[\]]", "_", value)[:31]


if __name__ == "__main__":
    main()
