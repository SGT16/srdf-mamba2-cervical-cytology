from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .reporting import read_table, save_table


METRICS = {
    "test.accuracy": "accuracy",
    "test.f1_macro": "macro_f1",
    "test.roc_auc_ovr_macro": "macro_auc",
    "timing.training_seconds": "training_seconds",
}


def build_augmentation_ablation(
    geometric_dir: str | Path,
    color_jitter_dir: str | Path,
    output_dir: str | Path,
) -> pd.DataFrame:
    geometric = read_table(Path(geometric_dir) / "benchmark_summary.xlsx")
    color_jitter = read_table(Path(color_jitter_dir) / "benchmark_summary.xlsx")
    keys = [column for column in ("model_name", "family", "seed", "fold") if column in geometric]
    available = [metric for metric in METRICS if metric in geometric and metric in color_jitter]
    paired = geometric[keys + available].merge(
        color_jitter[keys + available],
        on=keys,
        how="inner",
        suffixes=("_geometric", "_color_jitter"),
        validate="one_to_one",
    )
    if paired.empty:
        raise RuntimeError("No matching geometric and ColorJitter runs were found")

    for metric in available:
        short_name = METRICS[metric]
        paired[f"delta_{short_name}"] = (
            paired[f"{metric}_color_jitter"] - paired[f"{metric}_geometric"]
        )

    rows: list[dict[str, object]] = []
    for (model_name, family), group in paired.groupby(["model_name", "family"], sort=False):
        row: dict[str, object] = {
            "model_name": model_name,
            "family": family,
            "paired_runs": len(group),
        }
        for metric in available:
            short_name = METRICS[metric]
            row[f"{short_name}_geometric_mean"] = group[f"{metric}_geometric"].mean()
            row[f"{short_name}_color_jitter_mean"] = group[f"{metric}_color_jitter"].mean()
            row[f"{short_name}_delta_mean"] = group[f"delta_{short_name}"].mean()
            row[f"{short_name}_delta_std"] = group[f"delta_{short_name}"].std()
        differences = group["delta_macro_f1"].to_numpy()
        row["macro_f1_wilcoxon_p"] = _wilcoxon_p(differences)
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values("macro_f1_delta_mean", ascending=False)
    summary["macro_f1_wilcoxon_p_holm"] = _holm_adjust(summary["macro_f1_wilcoxon_p"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_table(paired, output / "augmentation_ablation_paired_runs.xlsx", index=False)
    save_table(summary, output / "augmentation_ablation_summary.xlsx", index=False)
    _save_publication_table(summary, output)
    _plot_macro_f1_delta(summary, output / "augmentation_ablation_macro_f1.png")
    return summary


def _wilcoxon_p(differences: np.ndarray) -> float:
    if np.allclose(differences, 0):
        return 1.0
    return float(wilcoxon(differences, alternative="two-sided", method="auto").pvalue)


def _holm_adjust(values: pd.Series) -> pd.Series:
    order = np.argsort(values.to_numpy())
    adjusted = np.empty(len(values), dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(values) - rank) * float(values.iloc[index]))
        adjusted[index] = min(1.0, running_max)
    return pd.Series(adjusted, index=values.index)


def _save_publication_table(summary: pd.DataFrame, output_dir: Path) -> None:
    table = pd.DataFrame(
        {
            "Model": summary["model_name"],
            "Geometric Macro-F1": summary["macro_f1_geometric_mean"],
            "Geometric + ColorJitter Macro-F1": summary["macro_f1_color_jitter_mean"],
            "Delta Macro-F1": summary["macro_f1_delta_mean"],
            "Holm-adjusted p": summary["macro_f1_wilcoxon_p_holm"],
            "Paired folds": summary["paired_runs"],
        }
    )
    save_table(table, output_dir / "augmentation_ablation_publication_table.xlsx", index=False)
    (output_dir / "augmentation_ablation_publication_table.tex").write_text(
        table.to_latex(
            index=False,
            float_format="%.4f",
            caption="Paired ColorJitter augmentation ablation on SIPaKMeD.",
            label="tab:augmentation_ablation",
        ),
        encoding="utf-8",
    )


def _plot_macro_f1_delta(summary: pd.DataFrame, output_path: Path) -> None:
    ordered = summary.sort_values("macro_f1_delta_mean")
    figure, axis = plt.subplots(figsize=(9, 8))
    colors = np.where(ordered["macro_f1_delta_mean"] >= 0, "#54A24B", "#E45756")
    axis.barh(ordered["model_name"], ordered["macro_f1_delta_mean"], color=colors)
    axis.axvline(0, color="black", linewidth=1)
    axis.set(
        xlabel="Macro-F1 difference (ColorJitter - geometric)",
        ylabel="Model",
        title="ColorJitter augmentation ablation",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build paired ColorJitter ablation outputs")
    parser.add_argument("--geometric-dir", default="outputs/publication")
    parser.add_argument(
        "--color-jitter-dir", default="outputs/augmentation_ablation/color_jitter"
    )
    parser.add_argument("--output-dir", default="outputs/augmentation_ablation")
    args = parser.parse_args()
    summary = build_augmentation_ablation(
        args.geometric_dir, args.color_jitter_dir, args.output_dir
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
