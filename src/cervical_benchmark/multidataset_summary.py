from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

from .reporting import build_summary, read_table, save_table
from .statistical_analysis import build_statistical_workbook


DEFAULT_OUTPUTS = [
    "outputs/v2/standalone/core/*",
    "outputs/v2/standalone/ablation/*",
]

FAMILY_LABELS = {
    "cnn": "CNN",
    "transformer": "Transformer",
    "metaformer": "MetaFormer",
    "mamba_baseline": "Mamba",
    "mamba2": "Mamba",
    "proposed": "Proposed",
}
FAMILY_ORDER = {
    "CNN": 0,
    "Transformer": 1,
    "MetaFormer": 2,
    "Mamba": 3,
    "Proposed": 4,
}
DATASET_HEADER_FILLS = {
    "sipakmed": "#3F6170",
    "herlev": "#536878",
    "cric": "#5D647B",
    "large tct": "#4E6D69",
    "riva": "#6A6077",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Combine benchmark summaries from SIPaKMeD and additional cervical datasets"
        )
    )
    parser.add_argument("--outputs", nargs="*", default=DEFAULT_OUTPUTS)
    parser.add_argument("--destination", default="outputs/v2/live_results")
    refresh_mode = parser.add_mutually_exclusive_group()
    refresh_mode.add_argument(
        "--live-fast",
        action="store_true",
        help=(
            "Refresh the compact live workbook from the already generated per-dataset "
            "summary tables. Expensive all-run and statistical sheets are deferred to "
            "the final post-processing pass."
        ),
    )
    refresh_mode.add_argument(
        "--full",
        action="store_true",
        help="Force the complete publication/statistical workbook export.",
    )
    args = parser.parse_args()
    live_fast = args.live_fast or (
        not args.full and bool(os.environ.get("CERVICAL_LIVE_EXCEL_FORMATTER"))
    )

    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)

    summaries: list[pd.DataFrame] = []
    aggregates: list[pd.DataFrame] = []
    for output_dir in _resolve_output_dirs(args.outputs):
        if not (output_dir / "runs").exists():
            print(f"skip missing output directory: {output_dir}")
            continue
        summary_path = output_dir / "benchmark_summary.xlsx"
        aggregate_path = output_dir / "benchmark_aggregate.xlsx"
        if live_fast and summary_path.exists() and aggregate_path.exists():
            summary = read_table(summary_path)
        else:
            summary = build_summary(output_dir)
        if summary.empty:
            print(f"skip empty output directory: {output_dir}")
            continue
        if aggregate_path.exists() or aggregate_path.with_suffix(".csv").exists():
            aggregate = read_table(aggregate_path)
            aggregate["source_output_dir"] = str(output_dir)
            aggregates.append(aggregate)
        summary["source_output_dir"] = str(output_dir)
        summaries.append(summary)

    if not summaries:
        print("No successful benchmark summaries were found.")
        return

    combined_summary = _sort_for_live_workbook(
        _concat_frames(summaries),
        f1_column="test.f1_macro",
    )
    if not live_fast:
        save_table(
            combined_summary,
            destination / "combined_benchmark_summary.xlsx",
            index=False,
        )

    if aggregates:
        combined_aggregate = _sort_for_live_workbook(
            _concat_frames(aggregates),
            f1_column="test.f1_macro.mean",
        )
        if live_fast:
            # Interim live values use all completed seed-fold runs. The final
            # post-processing pass replaces these with seed-averaged fold statistics.
            uses_final_fold_statistics = False
        else:
            combined_aggregate, uses_final_fold_statistics = (
                _apply_seed_averaged_fold_statistics(combined_aggregate, destination)
            )
        combined_aggregate = _sort_for_live_workbook(
            combined_aggregate,
            f1_column="test.f1_macro.mean",
        )
        save_table(
            combined_aggregate,
            destination / "combined_benchmark_aggregate.xlsx",
            index=False,
        )
        _save_publication_ready_metrics(combined_aggregate, destination)
        _save_live_workbook(
            combined_summary,
            combined_aggregate,
            destination,
            uses_final_fold_statistics=uses_final_fold_statistics,
            compact=live_fast,
        )
        if not live_fast:
            fold_metrics_path = destination / "seed_averaged_fold_metrics.xlsx"
            if not fold_metrics_path.exists():
                raise FileNotFoundError(
                    "Final statistical analysis requires seed-averaged fold "
                    f"metrics: {fold_metrics_path}"
                )
            build_statistical_workbook(
                read_table(fold_metrics_path),
                destination / "statistical_tests.xlsx",
            )

    print(f"Combined summary written to: {destination}")


def _apply_seed_averaged_fold_statistics(
    aggregate: pd.DataFrame,
    destination: Path,
) -> tuple[pd.DataFrame, bool]:
    """Replace run-level metric dispersion with final seed-averaged fold statistics."""

    path = destination / "oof_group_bootstrap_confidence_intervals.json"
    if not path.exists():
        return aggregate, False
    data = json.loads(path.read_text(encoding="utf-8"))
    final_rows = pd.DataFrame(data.get("fold_aggregate_rows", []))
    required = {"dataset.slug", "model_name", "folds", "seeds_averaged"}
    if final_rows.empty or not required.issubset(final_rows.columns):
        return aggregate, False

    final_rows = final_rows.set_index(["dataset.slug", "model_name"])
    updated = aggregate.copy()
    applied = 0
    for index, row in updated.iterrows():
        key = (row.get("dataset.slug"), row.get("model_name"))
        if key not in final_rows.index:
            continue
        final = final_rows.loc[key]
        if isinstance(final, pd.DataFrame):
            raise ValueError(f"Duplicate final fold statistics for {key}")
        for column in final.index:
            if column.startswith("test.") and (
                column.endswith(".mean") or column.endswith(".std")
            ):
                updated.at[index, column] = final[column]
        updated.at[index, "folds"] = int(final["folds"])
        updated.at[index, "seeds_averaged"] = int(final["seeds_averaged"])
        updated.at[index, "uncertainty_unit"] = str(final["uncertainty_unit"])
        applied += 1
    if applied != len(final_rows):
        raise ValueError(
            "Final fold statistics and combined aggregate contain different "
            f"model-dataset counts ({applied} applied, {len(final_rows)} available)"
        )
    return updated, applied > 0


def _resolve_output_dirs(values: list[str]) -> list[Path]:
    """Expand direct output directories and glob patterns."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for value in values:
        pattern = Path(value)
        if any(character in value for character in "*?["):
            candidates = [Path(match) for match in sorted(glob.glob(value))]
        else:
            candidates = [pattern]
        for candidate in candidates:
            if not candidate.exists():
                key = (
                    candidate.resolve()
                    if candidate.is_absolute()
                    else (Path.cwd() / candidate).resolve()
                )
                if key not in seen:
                    resolved.append(candidate)
                    seen.add(key)
                continue
            if candidate.is_dir() and (candidate / "runs").exists():
                children = [candidate]
            elif candidate.is_dir():
                children = sorted(
                    child
                    for child in candidate.iterdir()
                    if child.is_dir() and (child / "runs").exists()
                )
                if not children:
                    children = [candidate]
            else:
                children = []
            for child in children:
                key = child.resolve()
                if key not in seen:
                    resolved.append(child)
                    seen.add(key)
    return resolved


def _concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine report frames without pandas' deprecated all-NA dtype inference."""

    cleaned = [frame.dropna(axis=1, how="all") for frame in frames]
    return pd.concat(cleaned, ignore_index=True, sort=False)


def _save_publication_ready_metrics(
    aggregate: pd.DataFrame,
    destination: Path,
) -> None:
    preferred_metrics = [
        "test.accuracy",
        "test.balanced_accuracy",
        "test.precision_macro",
        "test.recall_macro",
        "test.specificity_macro",
        "test.npv_macro",
        "test.false_positive_rate_macro",
        "test.false_negative_rate_macro",
        "test.precision_micro",
        "test.recall_micro",
        "test.f1_micro",
        "test.precision_weighted",
        "test.recall_weighted",
        "test.f1_weighted",
        "test.specificity_weighted",
        "test.npv_weighted",
        "test.false_positive_rate_weighted",
        "test.false_negative_rate_weighted",
        "test.jaccard_macro",
        "test.jaccard_weighted",
        "test.f1_macro",
        "test.roc_auc_ovr_macro",
        "test.roc_auc_ovr_weighted",
        "test.roc_auc_ovr_micro",
        "test.average_precision_macro",
        "test.average_precision_weighted",
        "test.average_precision_micro",
        "test.mcc",
        "test.cohen_kappa",
        "test.log_loss",
        "test.brier_score_multiclass",
        "test.expected_calibration_error",
        "timing.seconds_per_epoch",
        "timing.batch1_latency_ms",
        "timing.inference.latency_p95_ms",
        "timing.peak_gpu_memory_mib",
        "parameters.total",
        "complexity.fvcore_gflops",
        "complexity.module_hook_lower_bound_gflops",
    ]
    rows: list[dict[str, object]] = []
    for _, row in aggregate.iterrows():
        output: dict[str, object] = {
            "Dataset": row.get("dataset.name", row.get("dataset.slug", "")),
            "Base dataset": row.get("dataset.base_slug", ""),
            "Protocol": row.get("dataset.protocol", ""),
            "Task": row.get("dataset.task", ""),
            "Model": _model_display_name(row),
            "Model ID": row.get("model_name", ""),
            "Family": _family_display_name(row.get("family", "")),
            "Runs": row.get("runs", ""),
        }
        for metric in preferred_metrics:
            mean_key = f"{metric}.mean"
            std_key = f"{metric}.std"
            if mean_key not in aggregate.columns:
                continue
            output[metric] = _mean_std(row.get(mean_key), row.get(std_key))
        rows.append(output)
    save_table(
        pd.DataFrame(rows),
        destination / "combined_all_metrics_mean_std.xlsx",
        index=False,
    )


def _mean_std(mean: object, std: object) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{float(mean):.4f}"
    return f"{float(mean):.4f} ± {float(std):.4f}"


def _sort_for_live_workbook(
    frame: pd.DataFrame,
    *,
    f1_column: str,
) -> pd.DataFrame:
    frame = frame.copy()
    families = (
        frame["family"]
        if "family" in frame
        else pd.Series("", index=frame.index, dtype=object)
    )
    frame["Family group"] = families.map(_family_display_name)
    frame["Model display"] = frame.apply(_model_display_name, axis=1)
    frame["_family_order"] = frame["Family group"].map(FAMILY_ORDER).fillna(99)
    sort_columns = [
        column
        for column in (
            "dataset.slug",
            "dataset.protocol",
            "_family_order",
            f1_column,
        )
        if column in frame
    ]
    ascending = [column != f1_column for column in sort_columns]
    if sort_columns:
        frame = frame.sort_values(
            sort_columns,
            ascending=ascending,
            na_position="last",
        )
    return frame.drop(columns=["_family_order"])


def _family_display_name(value: object) -> str:
    text = str(value)
    return FAMILY_LABELS.get(text, text.replace("_", " ").title())


def _model_display_name(row: pd.Series) -> str:
    for column in ("publication_name", "implementation", "model_name"):
        value = row.get(column, "")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _build_results_table(aggregate: pd.DataFrame) -> pd.DataFrame:
    mappings = {
        "dataset.name": "Dataset",
        "dataset.protocol": "Protocol",
        "Family group": "Family",
        "Model display": "Model",
        "model_name": "Model ID",
        "runs": "Runs",
        "test.f1_macro.mean": "Macro-F1 Mean",
        "test.f1_macro.std": "Macro-F1 SD",
        "test.precision_macro.mean": "Precision Mean",
        "test.precision_macro.std": "Precision SD",
        "test.recall_macro.mean": "Recall Mean",
        "test.recall_macro.std": "Recall SD",
        "test.specificity_macro.mean": "Specificity Mean",
        "test.specificity_macro.std": "Specificity SD",
        "test.roc_auc_ovr_macro.mean": "ROC-AUC Mean",
        "test.roc_auc_ovr_macro.std": "ROC-AUC SD",
        "test.average_precision_macro.mean": "PR-AUC/AP Mean",
        "test.average_precision_macro.std": "PR-AUC/AP SD",
        "test.mcc.mean": "MCC Mean",
        "test.mcc.std": "MCC SD",
        "timing.training_seconds.mean": "Training Time (s)",
        "timing.seconds_per_epoch.mean": "Seconds/Epoch",
        "timing.batch1_latency_ms.mean": "Latency (ms)",
        "timing.peak_gpu_memory_mib.mean": "Peak GPU Memory (MiB)",
        "parameters.total.mean": "Parameters",
        "complexity.fvcore_gflops.mean": "GFLOPs",
    }
    selected = {
        source: destination
        for source, destination in mappings.items()
        if source in aggregate
    }
    return aggregate[list(selected)].rename(columns=selected)


def _save_live_workbook(
    combined_summary: pd.DataFrame,
    combined_aggregate: pd.DataFrame,
    destination: Path,
    *,
    uses_final_fold_statistics: bool = False,
    compact: bool = False,
) -> None:
    output = destination / "combined_cervical_benchmark_results.xlsx"
    payload_path = destination / ".combined_cervical_benchmark_results.json"
    formatter = os.environ.get("CERVICAL_LIVE_EXCEL_FORMATTER", "")
    node = os.environ.get("CERVICAL_ARTIFACT_NODE", "")
    results = _build_results_table(combined_aggregate)
    dataset_sheets = _build_dataset_sheet_payloads(results)
    publication_path = destination / "combined_all_metrics_mean_std.xlsx"
    publication = (
        read_table(publication_path)
        if publication_path.exists()
        else pd.DataFrame()
    )
    guide = pd.DataFrame(
        [
            {
                "Item": "Ordering",
                "Description": (
                    "Rows are grouped by dataset, protocol and model family; "
                    "models within each group are ordered by descending macro-F1."
                ),
            },
            {
                "Item": "Bold",
                "Description": (
                    "The highest macro-F1 within each dataset/protocol/family "
                    "group is bold."
                ),
            },
            {
                "Item": "Top-three colors",
                "Description": (
                    "Gold, silver and bronze cells identify the first, second "
                    "and third distinct values within each dataset."
                ),
            },
            {
                "Item": "1st place",
                "Description": "Muted gold — highest distinct value in the dataset.",
            },
            {
                "Item": "2nd place",
                "Description": "Muted silver — second-highest distinct value in the dataset.",
            },
            {
                "Item": "3rd place",
                "Description": "Muted bronze — third-highest distinct value in the dataset.",
            },
            {
                "Item": "Dataset Rank",
                "Description": (
                    "Dataset Rank is based on descending mean macro-F1; it keeps "
                    "the top-three result explicit independently of cell color."
                ),
            },
            {
                "Item": "Dataset sheets",
                "Description": (
                    "Each available dataset has a separate compact sheet while "
                    "Results remains the combined overview."
                ),
            },
            {
                "Item": "Live status",
                "Description": (
                    "Ranks and colors are provisional while a model has fewer "
                    "than the planned 15 completed seed-fold runs."
                ),
            },
            {
                "Item": "Uncertainty",
                "Description": (
                    "SD denotes sample standard deviation across the five folds "
                    "after averaging three training seeds within each fold."
                    if uses_final_fold_statistics
                    else "Interim SD denotes standard deviation across completed "
                    "seed-fold runs; the final workbook will use five "
                    "seed-averaged folds."
                ),
            },
        ]
    )
    live_sheets = [
        _sheet_payload(
            "Results",
            results,
            group_columns=["Dataset", "Protocol", "Family"],
            f1_column="Macro-F1 Mean",
            top_three_group_columns=["Dataset", "Protocol"],
            higher_is_better=[
                "Macro-F1 Mean",
                "Precision Mean",
                "Recall Mean",
                "Specificity Mean",
                "ROC-AUC Mean",
                "PR-AUC/AP Mean",
                "MCC Mean",
            ],
        ),
        *dataset_sheets,
    ]
    if not compact:
        live_sheets.extend(
            [
                _sheet_payload(
                    "All Metrics",
                    combined_aggregate,
                    group_columns=[
                        "dataset.name",
                        "dataset.protocol",
                        "Family group",
                    ],
                    f1_column="test.f1_macro.mean",
                    higher_is_better=_higher_is_better_aggregate_columns(
                        combined_aggregate
                    ),
                ),
                _sheet_payload(
                    "All Runs",
                    combined_summary,
                    group_columns=[
                        "dataset.name",
                        "dataset.protocol",
                        "Family group",
                    ],
                    f1_column="test.f1_macro",
                    higher_is_better=_higher_is_better_run_columns(combined_summary),
                ),
                _sheet_payload(
                    "Publication",
                    publication,
                    group_columns=["Dataset", "Protocol", "Family"],
                    f1_column="test.f1_macro",
                ),
            ]
        )
    live_sheets.append(_sheet_payload("Guide", guide))
    payload = {"sheets": live_sheets}
    bootstrap_path = (
        destination / "oof_group_bootstrap_confidence_intervals.json"
    )
    if bootstrap_path.exists() and not compact:
        bootstrap_data = json.loads(bootstrap_path.read_text(encoding="utf-8"))
        final_folds = pd.DataFrame(bootstrap_data.get("fold_rows", []))
        if not final_folds.empty:
            final_folds["Family"] = final_folds["family"].map(
                _family_display_name
            )
            final_folds["Model"] = final_folds.apply(
                _model_display_name,
                axis=1,
            )
            final_folds = final_folds.sort_values(
                [
                    "dataset.name",
                    "dataset.protocol",
                    "Family",
                    "test.f1_macro",
                    "fold",
                ],
                ascending=[True, True, True, False, True],
                na_position="last",
            )
            payload["sheets"].insert(
                -1,
                _sheet_payload(
                    "Seed-Averaged Folds",
                    final_folds,
                    group_columns=["dataset.name", "dataset.protocol", "Family"],
                    f1_column="test.f1_macro",
                    higher_is_better=_higher_is_better_run_columns(final_folds),
                ),
            )
        bootstrap = pd.DataFrame(bootstrap_data.get("rows", []))
        if not bootstrap.empty:
            bootstrap["Family"] = bootstrap["Family"].map(
                _family_display_name
            )
            bootstrap = bootstrap.sort_values(
                ["Dataset", "Protocol", "Family", "f1_macro Estimate"],
                ascending=[True, True, True, False],
                na_position="last",
            )
            payload["sheets"].insert(
                -1,
                _sheet_payload(
                    "Bootstrap CIs",
                    bootstrap,
                    group_columns=["Dataset", "Protocol", "Family"],
                    f1_column="f1_macro Estimate",
                    higher_is_better=[
                        column
                        for column in bootstrap
                        if column.endswith(" Estimate")
                    ],
                ),
            )
    payload_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    try:
        if not node or not formatter:
            raise RuntimeError(
                "CERVICAL_ARTIFACT_NODE and CERVICAL_LIVE_EXCEL_FORMATTER "
                "are required"
            )
        command = [
            node,
            _external_path(formatter),
            _external_path(payload_path),
            _external_path(output),
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                detail or f"formatter exited with {completed.returncode}"
            )
    except Exception as exc:
        print(
            "Styled live Excel export skipped "
            f"({exc}). Primary metric files were still written."
        )
    finally:
        payload_path.unlink(missing_ok=True)


def _higher_is_better_aggregate_columns(frame: pd.DataFrame) -> list[str]:
    excluded = (
        "loss",
        "false_positive",
        "false_negative",
        "brier",
        "calibration_error",
    )
    return [
        column
        for column in frame
        if column.startswith("test.")
        and column.endswith(".mean")
        and not any(term in column for term in excluded)
    ]


def _higher_is_better_run_columns(frame: pd.DataFrame) -> list[str]:
    included = (
        "f1",
        "precision",
        "recall",
        "specificity",
        "roc_auc",
        "average_precision",
        "mcc",
    )
    return [
        column
        for column in frame
        if column.startswith("test.") and any(term in column for term in included)
    ]


def _sheet_payload(
    name: str,
    frame: pd.DataFrame,
    *,
    group_columns: list[str] | None = None,
    f1_column: str = "",
    higher_is_better: list[str] | None = None,
    top_three_group_columns: list[str] | None = None,
    rank_column: str = "",
    header_fill: str = "",
) -> dict[str, object]:
    return {
        "name": name,
        "rows": [list(map(str, frame.columns))]
        + [
            [_json_cell(value) for value in row]
            for row in frame.itertuples(index=False, name=None)
        ],
        "groupColumns": group_columns or [],
        "f1Column": f1_column,
        "higherIsBetter": higher_is_better or [],
        "topThreeGroupColumns": top_three_group_columns or [],
        "rankColumn": rank_column,
        "headerFill": header_fill,
    }


def _build_dataset_sheet_payloads(results: pd.DataFrame) -> list[dict[str, object]]:
    if results.empty or "Dataset" not in results or "Protocol" not in results:
        return []
    sheets: list[dict[str, object]] = []
    used_names: set[str] = set()
    metric_columns = [
        "Macro-F1 Mean",
        "Precision Mean",
        "Recall Mean",
        "Specificity Mean",
        "ROC-AUC Mean",
        "PR-AUC/AP Mean",
        "MCC Mean",
    ]
    for (dataset, protocol), group in results.groupby(
        ["Dataset", "Protocol"],
        sort=False,
        dropna=False,
    ):
        frame = group.copy()
        ranks = pd.to_numeric(frame["Macro-F1 Mean"], errors="coerce").rank(
            method="min",
            ascending=False,
        )
        rank_values = ranks.astype("Int64")
        insert_at = frame.columns.get_loc("Runs") + 1 if "Runs" in frame else 0
        frame.insert(insert_at, "Dataset Rank", rank_values)
        sheet_name = _dataset_sheet_name(str(dataset), used_names)
        used_names.add(sheet_name)
        header_fill = _dataset_header_fill(str(dataset))
        sheets.append(
            _sheet_payload(
                sheet_name,
                frame,
                group_columns=["Family"],
                f1_column="Macro-F1 Mean",
                higher_is_better=[
                    column for column in metric_columns if column in frame
                ],
                top_three_group_columns=["Dataset", "Protocol"],
                rank_column="Dataset Rank",
                header_fill=header_fill,
            )
        )
    return sheets


def _dataset_sheet_name(dataset: str, used_names: set[str]) -> str:
    lowered = dataset.lower()
    if "sipakmed" in lowered:
        label = "SIPaKMeD"
    elif "herlev" in lowered:
        label = "Herlev"
    elif "cric" in lowered:
        label = "CRIC Cervix"
    elif "tct" in lowered:
        label = "Large TCT"
    elif "riva" in lowered:
        label = "RIVA Cell"
    else:
        label = dataset[:21].strip() or "Dataset"
    base = f"Dataset - {label}"[:31]
    candidate = base
    suffix = 2
    while candidate in used_names:
        marker = f" {suffix}"
        candidate = f"{base[:31 - len(marker)]}{marker}"
        suffix += 1
    return candidate


def _dataset_header_fill(dataset: str) -> str:
    lowered = dataset.lower()
    for keyword, color in DATASET_HEADER_FILLS.items():
        if keyword in lowered:
            return color
    return "#485B6B"


def _json_cell(value: object) -> object:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _external_path(value: str | Path) -> str:
    path = Path(value).resolve()
    if os.name == "nt":
        return str(path)
    completed = subprocess.run(
        ["wslpath", "-w", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


if __name__ == "__main__":
    main()
