from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    PrecisionRecallDisplay,
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from scipy.stats import binomtest


def save_table(
    frame: pd.DataFrame,
    output_path: str | Path,
    index: bool = False,
    index_label: str | None = None,
    csv_compat: bool = False,
) -> None:
    """Save a result dataframe directly as Excel.

    CSV can be kept only when explicitly requested for backwards compatibility.
    Benchmark performance metrics use Excel as the primary on-disk table format.
    """
    output_path = Path(output_path)
    xlsx_path = output_path if output_path.suffix.lower() == ".xlsx" else output_path.with_suffix(".xlsx")
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_excel(xlsx_path, index=index, index_label=index_label)
    except Exception as exc:
        raise RuntimeError(f"Excel export failed for {xlsx_path}: {exc}") from exc
    if csv_compat:
        csv_path = output_path if output_path.suffix.lower() == ".csv" else output_path.with_suffix(".csv")
        frame.to_csv(csv_path, index=index, index_label=index_label)


def read_table(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read an Excel-primary benchmark table, with CSV fallback for older runs."""
    path = Path(path)
    candidates = [path]
    if path.suffix.lower() == ".csv":
        candidates.insert(0, path.with_suffix(".xlsx"))
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        candidates.append(path.with_suffix(".csv"))
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(candidate, **kwargs)
        return pd.read_csv(candidate, **kwargs)
    raise FileNotFoundError(f"Table not found: {path}")


def plot_history(history: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0, 0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0, 0].set(title="Loss", xlabel="Epoch")
    axes[0, 0].legend()
    axes[0, 1].plot(history["epoch"], history["train_accuracy"], label="train accuracy")
    axes[0, 1].plot(history["epoch"], history["val_accuracy"], label="validation accuracy")
    axes[0, 1].set(title="Accuracy", xlabel="Epoch", ylim=(0, 1))
    axes[0, 1].legend()
    axes[1, 0].plot(history["epoch"], history["val_f1_macro"], label="validation macro-F1")
    axes[1, 0].set(title="Validation macro-F1", xlabel="Epoch", ylim=(0, 1))
    axes[1, 0].legend()
    axes[1, 1].plot(history["epoch"], history["learning_rate"])
    axes[1, 1].set(title="Learning rate", xlabel="Epoch")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_confusion_matrix(
    matrix: list[list[int]],
    class_names: list[str],
    output_path: Path,
    normalize: bool = False,
) -> None:
    values = np.asarray(matrix, dtype=np.float64 if normalize else np.int64)
    if normalize:
        values = np.divide(
            values,
            values.sum(axis=1, keepdims=True),
            out=np.zeros_like(values),
            where=values.sum(axis=1, keepdims=True) != 0,
        )
    figure, axis = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        values,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axis,
    )
    title = "Normalized test confusion matrix" if normalize else "Test confusion matrix"
    axis.set(xlabel="Predicted", ylabel="True", title=title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_roc_curves(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    binary = _one_vs_rest_targets(targets, len(class_names))
    figure, axis = plt.subplots(figsize=(8, 7))
    curve_rows: list[dict[str, float | str]] = []
    all_fpr = np.unique(
        np.concatenate([roc_curve(binary[:, i], probabilities[:, i])[0] for i in range(len(class_names))])
    )
    mean_tpr = np.zeros_like(all_fpr)
    for index, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(binary[:, index], probabilities[:, index])
        class_auc = auc(fpr, tpr)
        mean_tpr += np.interp(all_fpr, fpr, tpr)
        axis.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={class_auc:.3f})")
        curve_rows.extend(
            {"class": name, "fpr": float(x), "tpr": float(y)} for x, y in zip(fpr, tpr, strict=True)
        )
    mean_tpr /= len(class_names)
    macro_auc = auc(all_fpr, mean_tpr)
    axis.plot(all_fpr, mean_tpr, "k--", lw=2.5, label=f"Macro-average (AUC={macro_auc:.3f})")
    axis.plot([0, 1], [0, 1], color="grey", linestyle=":")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC curves")
    axis.legend(fontsize=8, loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    save_table(pd.DataFrame(curve_rows), output_path.with_suffix(".xlsx"), index=False)


def plot_precision_recall_curves(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    binary = _one_vs_rest_targets(targets, len(class_names))
    figure, axis = plt.subplots(figsize=(8, 7))
    rows: list[dict[str, float | str]] = []
    for index, name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(binary[:, index], probabilities[:, index])
        average_precision = average_precision_score(binary[:, index], probabilities[:, index])
        PrecisionRecallDisplay(precision=precision, recall=recall).plot(
            ax=axis, name=f"{name} (AP={average_precision:.3f})"
        )
        rows.extend(
            {"class": name, "recall": float(x), "precision": float(y)}
            for x, y in zip(recall, precision, strict=True)
        )
    axis.set_title("One-vs-rest precision-recall curves")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    save_table(pd.DataFrame(rows), output_path.with_suffix(".xlsx"), index=False)


def _one_vs_rest_targets(targets: np.ndarray, num_classes: int) -> np.ndarray:
    if num_classes == 2:
        return np.column_stack([(targets == 0).astype(int), (targets == 1).astype(int)])
    return label_binarize(targets, classes=np.arange(num_classes))


def plot_calibration_curve(
    targets: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> None:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = (predictions == targets).astype(int)
    observed, predicted = calibration_curve(correct, confidence, n_bins=10, strategy="uniform")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot([0, 1], [0, 1], "k:", label="perfect calibration")
    axes[0].plot(predicted, observed, marker="o", label="model")
    axes[0].set(xlabel="Mean confidence", ylabel="Observed accuracy", title="Reliability diagram")
    axes[0].legend()
    axes[1].hist(confidence, bins=10, range=(0, 1), color="#4C78A8", edgecolor="white")
    axes[1].set(xlabel="Prediction confidence", ylabel="Count", title="Confidence distribution")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    save_table(
        pd.DataFrame({"mean_confidence": predicted, "observed_accuracy": observed}),
        output_path.with_suffix(".xlsx"),
        index=False,
    )


def plot_direction_weights(statistics: dict[str, object], output_path: Path) -> None:
    if not statistics:
        return
    overall = statistics["overall"]
    labels = list(overall)
    values = [overall[label] for label in labels]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B", "#E45756"])
    axis.set(ylabel="Mean fusion weight", title="Learned visual scan-direction contribution", ylim=(0, 1))
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    save_table(
        pd.DataFrame(statistics["per_block"]),
        output_path.with_suffix(".xlsx"),
        index=True,
        index_label="block",
    )


def build_summary(output_dir: str | Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    result_files = sorted((output_dir / "runs").rglob("result.json"))
    rows: list[dict[str, object]] = []
    for path in result_files:
        with path.open("r", encoding="utf-8") as handle:
            row = json.load(handle)
        if row.get("status") == "ok":
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.json_normalize(rows)
    if "dataset.slug" not in frame.columns:
        frame["dataset.slug"] = "sipakmed"
    if "dataset.name" not in frame.columns:
        frame["dataset.name"] = "SIPaKMeD"
    if "dataset.num_classes" not in frame.columns:
        frame["dataset.num_classes"] = frame.get("test.confusion_matrix", pd.Series(dtype=object)).map(
            _infer_num_classes_from_confusion_matrix
        )
    else:
        inferred_num_classes = frame.get("test.confusion_matrix", pd.Series(dtype=object)).map(
            _infer_num_classes_from_confusion_matrix
        )
        frame["dataset.num_classes"] = frame["dataset.num_classes"].fillna(inferred_num_classes)
    frame = frame.sort_values("test.f1_macro", ascending=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_table(frame, output_dir / "benchmark_summary.xlsx", index=False)
    aggregate = _aggregate_runs(frame)
    save_table(aggregate, output_dir / "benchmark_aggregate.xlsx", index=False)
    _save_publication_table(aggregate, output_dir)
    _save_efficiency_table(aggregate, output_dir)
    _save_pairwise_mcnemar(output_dir)
    _plot_summary(aggregate, output_dir / "benchmark_comparison.png")
    return frame


def _infer_num_classes_from_confusion_matrix(value: object) -> float:
    if isinstance(value, list):
        return float(len(value))
    return float("nan")


def _aggregate_runs(frame: pd.DataFrame) -> pd.DataFrame:
    preferred_group_columns = [
        "dataset.slug",
        "dataset.base_slug",
        "dataset.protocol",
        "dataset.task",
        "dataset.name",
        "dataset.num_classes",
        "model_name",
        "publication_name",
        "family",
        "implementation",
        "pretrained",
        "training_config.epochs",
        "training_config.batch_size",
        "training_config.gradient_accumulation_steps",
        "training_config.effective_batch_size",
        "training_config.learning_rate",
        "training_config.weight_decay",
        "data_config.image_size",
        "data_config.augmentation_policy",
        "data_config.split_strategy",
    ]
    group_columns = [column for column in preferred_group_columns if column in frame.columns]
    metric_columns = [
        "test.accuracy",
        "test.balanced_accuracy",
        "test.f1_macro",
        "test.precision_macro",
        "test.recall_macro",
        "test.specificity_macro",
        "test.npv_macro",
        "test.false_positive_rate_macro",
        "test.false_negative_rate_macro",
        "test.precision_weighted",
        "test.recall_weighted",
        "test.f1_weighted",
        "test.specificity_weighted",
        "test.npv_weighted",
        "test.false_positive_rate_weighted",
        "test.false_negative_rate_weighted",
        "test.precision_micro",
        "test.recall_micro",
        "test.f1_micro",
        "test.jaccard_macro",
        "test.jaccard_weighted",
        "test.mcc",
        "test.cohen_kappa",
        "test.roc_auc_ovr_macro",
        "test.roc_auc_ovr_weighted",
        "test.roc_auc_ovr_micro",
        "test.average_precision_macro",
        "test.average_precision_weighted",
        "test.average_precision_micro",
        "test.log_loss",
        "test.brier_score_multiclass",
        "test.expected_calibration_error",
        "test.loss",
        "test.evaluation_seconds",
        "test.images_per_second",
        "timing.training_seconds",
        "timing.seconds_per_epoch",
        "timing.batch1_latency_ms",
        "timing.inference.latency_std_ms",
        "timing.inference.latency_p95_ms",
        "timing.inference.throughput_images_per_second",
        "timing.peak_gpu_memory_mib",
        "parameters.total",
        "complexity.fvcore_gflops",
        "complexity.module_hook_lower_bound_gflops",
    ]
    available = [column for column in metric_columns if column in frame.columns]
    aggregate = frame.groupby(group_columns, dropna=False)[available].agg(["mean", "std"])
    aggregate.columns = [f"{metric}.{stat}" for metric, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    counts = frame.groupby(group_columns, dropna=False).size().rename("runs").reset_index()
    return aggregate.merge(counts, on=group_columns, how="left")


def _save_publication_table(aggregate: pd.DataFrame, output_dir: Path) -> None:
    columns = {
        "test.accuracy": "Accuracy",
        "test.balanced_accuracy": "Balanced accuracy",
        "test.precision_macro": "Precision",
        "test.recall_macro": "Sensitivity",
        "test.specificity_macro": "Specificity",
        "test.f1_macro": "Macro-F1",
        "test.roc_auc_ovr_macro": "Macro AUC",
        "test.average_precision_macro": "Macro AUPRC/AP",
        "test.npv_macro": "NPV",
        "test.mcc": "MCC",
        "test.cohen_kappa": "Cohen kappa",
    }
    rows: list[dict[str, object]] = []
    for _, row in aggregate.sort_values("test.f1_macro.mean", ascending=False).iterrows():
        output: dict[str, object] = {
            "Dataset": row["dataset.name"],
            "Model": row["model_name"],
            "Family": row["family"],
            "Runs": int(row["runs"]),
        }
        for metric, label in columns.items():
            mean = float(row[f"{metric}.mean"])
            std = float(row[f"{metric}.std"])
            output[label] = f"{mean:.4f}" if np.isnan(std) else f"{mean:.4f} ± {std:.4f}"
        output["Training min"] = float(row["timing.training_seconds.mean"]) / 60.0
        output["Parameters (M)"] = float(row["parameters.total.mean"]) / 1e6
        rows.append(output)
    publication = pd.DataFrame(rows)
    save_table(publication, output_dir / "publication_table.xlsx", index=False)
    with (output_dir / "publication_table.tex").open("w", encoding="utf-8") as handle:
        handle.write(
            publication.to_latex(
                index=False,
                escape=True,
                caption="Cervical cytology grouped cross-validation results (mean $\\pm$ standard deviation).",
                label="tab:sipakmed_results",
                float_format="%.2f",
            )
        )


def _save_efficiency_table(aggregate: pd.DataFrame, output_dir: Path) -> None:
    mappings = {
        "parameters.total.mean": ("Parameters (M)", 1e6),
        "complexity.fvcore_gflops.mean": ("fvcore GFLOPs", 1.0),
        "complexity.module_hook_lower_bound_gflops.mean": ("Hook lower-bound GFLOPs", 1.0),
        "timing.seconds_per_epoch.mean": ("Seconds/epoch", 1.0),
        "timing.batch1_latency_ms.mean": ("Latency mean (ms)", 1.0),
        "timing.inference.latency_p95_ms.mean": ("Latency p95 (ms)", 1.0),
        "timing.inference.throughput_images_per_second.mean": ("Inference images/s", 1.0),
        "timing.peak_gpu_memory_mib.mean": ("Peak GPU memory (MiB)", 1.0),
    }
    columns = ["dataset.name", "model_name", "family", "runs"]
    efficiency = aggregate[columns].copy()
    efficiency = efficiency.rename(
        columns={
            "dataset.name": "Dataset",
            "model_name": "Model",
            "family": "Family",
            "runs": "Runs",
        }
    )
    for source, (destination, divisor) in mappings.items():
        if source in aggregate:
            efficiency[destination] = aggregate[source] / divisor
    save_table(efficiency, output_dir / "efficiency_table.xlsx", index=False)
    with (output_dir / "efficiency_table.tex").open("w", encoding="utf-8") as handle:
        handle.write(
            efficiency.to_latex(
                index=False,
                escape=True,
                caption="Computational complexity and measured efficiency.",
                label="tab:efficiency",
                float_format="%.3f",
            )
        )


def _save_pairwise_mcnemar(output_dir: Path) -> None:
    prediction_files = sorted((output_dir / "runs").rglob("test_predictions.xlsx"))
    seen_dirs = {path.parent for path in prediction_files}
    prediction_files.extend(
        path
        for path in sorted((output_dir / "runs").rglob("test_predictions.csv"))
        if path.parent not in seen_dirs
    )
    model_predictions: dict[str, list[pd.DataFrame]] = {}
    for path in prediction_files:
        result_path = path.parent / "result.json"
        if not result_path.exists():
            continue
        with result_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        frame = read_table(path)
        probability_columns = [
            column for column in frame if column.startswith("probability_")
        ]
        required = {"path", "source_group", "true_index"}
        if not probability_columns or not required.issubset(frame.columns):
            continue
        frame = frame[[*sorted(required), *probability_columns]].copy()
        frame["dataset"] = str(
            (metadata.get("dataset") or {}).get("slug", "dataset")
        )
        frame["fold"] = metadata.get("fold")
        frame["seed"] = metadata.get("training_seed", metadata.get("seed"))
        frame["sample_id"] = (
            frame["dataset"]
            + "|"
            + frame["fold"].astype(str)
            + "|"
            + frame["path"].astype(str)
        )
        model_predictions.setdefault(metadata["model_name"], []).append(frame)
    combined: dict[str, pd.Series] = {}
    grouped_sample_counts: list[int] = []
    for model, frames in model_predictions.items():
        raw = pd.concat(frames, ignore_index=True, sort=False)
        probability_columns = [
            column for column in raw if column.startswith("probability_")
        ]
        grouped = raw.groupby("sample_id", sort=True)
        probabilities = grouped[probability_columns].mean()
        targets = grouped["true_index"].first().astype(int)
        source_groups = grouped["source_group"].first().astype(str)
        predictions = probabilities.to_numpy(dtype=float).argmax(axis=1)
        combined[model] = pd.Series(
            predictions == targets.to_numpy(), index=probabilities.index
        )
        grouped_sample_counts.append(
            int(source_groups.reset_index().groupby("source_group")["sample_id"].nunique().max())
        )
    if grouped_sample_counts and max(grouped_sample_counts) > 1:
        save_table(
            pd.DataFrame(
                [
                    {
                        "status": "not_applicable",
                        "reason": (
                            "Exact McNemar was omitted because source groups contain "
                            "multiple test samples. Primary inference uses seed-averaged "
                            "five-fold metrics without treating correlated crops as "
                            "independent observations."
                        ),
                    }
                ]
            ),
            output_dir / "pairwise_mcnemar_not_applicable.xlsx",
            index=False,
        )
        return
    models = sorted(combined)
    rows: list[dict[str, object]] = []
    for left_index, left_model in enumerate(models):
        for right_model in models[left_index + 1 :]:
            shared = combined[left_model].to_frame("left").join(
                combined[right_model].to_frame("right"), how="inner"
            )
            if shared.empty:
                continue
            left = shared["left"].astype(bool)
            right = shared["right"].astype(bool)
            left_only = int((left & ~right).sum())
            right_only = int((~left & right).sum())
            discordant = left_only + right_only
            p_value = (
                float(binomtest(min(left_only, right_only), discordant, 0.5).pvalue)
                if discordant
                else 1.0
            )
            rows.append(
                {
                    "model_a": left_model,
                    "model_b": right_model,
                    "shared_predictions": len(shared),
                    "a_correct_b_wrong": left_only,
                    "a_wrong_b_correct": right_only,
                    "accuracy_difference_a_minus_b": float(left.mean() - right.mean()),
                    "p_value_exact_mcnemar": p_value,
                }
            )
    if not rows:
        return
    comparisons = pd.DataFrame(rows).sort_values("p_value_exact_mcnemar").reset_index(drop=True)
    comparisons["p_value_holm"] = _holm_adjust(comparisons["p_value_exact_mcnemar"].to_numpy())
    save_table(comparisons, output_dir / "pairwise_mcnemar.xlsx", index=False)


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    count = len(p_values)
    adjusted_sorted = np.maximum.accumulate((count - np.arange(count)) * p_values)
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    return adjusted_sorted


def _plot_summary(frame: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, max(5, len(frame) * 0.45)))
    ordered = frame.sort_values("test.f1_macro.mean", ascending=True)
    labels = ordered["model_name"]
    if ordered["dataset.slug"].nunique() > 1:
        labels = ordered["dataset.slug"].astype(str) + " / " + ordered["model_name"].astype(str)
    axes[0].barh(labels, ordered["test.f1_macro.mean"])
    axes[0].set(title="Test macro-F1", xlim=(0, 1))
    axes[1].barh(labels, ordered["timing.training_seconds.mean"] / 60)
    axes[1].set(title="Training time", xlabel="minutes")
    axes[2].barh(labels, ordered["parameters.total.mean"] / 1e6)
    axes[2].set(title="Model size", xlabel="million parameters")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
