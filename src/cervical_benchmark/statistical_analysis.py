from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon


def compute_statistical_tables(
    fold_metrics: pd.DataFrame,
    metric: str = "test.f1_macro",
    *,
    expected_folds: int = 5,
    expected_seeds: int = 3,
) -> dict[str, pd.DataFrame]:
    """Compute paired tests from seed-averaged, fold-level metrics.

    ``fold_metrics`` must contain metrics recomputed after averaging the
    training-seed probabilities within each fold. Averaging seed-level F1
    scores here would not be equivalent because macro-F1 is nonlinear.
    """

    required = {
        "dataset.slug",
        "model_name",
        "fold",
        "seeds_averaged",
        metric,
    }
    if missing := sorted(required - set(fold_metrics.columns)):
        raise ValueError(f"Statistical analysis is missing columns: {missing}")
    identity = ["dataset.slug", "model_name", "fold"]
    if fold_metrics.duplicated(identity).any():
        duplicates = (
            fold_metrics.loc[fold_metrics.duplicated(identity, keep=False), identity]
            .drop_duplicates()
            .to_dict(orient="records")
        )
        raise ValueError(
            "Statistical analysis requires exactly one seed-averaged metric "
            f"row per dataset-model-fold; duplicates: {duplicates[:5]}"
        )
    rank_rows: list[dict[str, object]] = []
    friedman_rows: list[dict[str, object]] = []
    nemenyi_rows: list[dict[str, object]] = []
    wilcoxon_rows: list[dict[str, object]] = []

    for dataset, dataset_folds in fold_metrics.groupby("dataset.slug", sort=True):
        fold_counts = dataset_folds.groupby("model_name")["fold"].nunique()
        if not fold_counts.eq(expected_folds).all():
            invalid = fold_counts.loc[~fold_counts.eq(expected_folds)].to_dict()
            raise ValueError(
                f"Expected {expected_folds} folds per model in {dataset}; "
                f"found: {invalid}"
            )
        seeds = pd.to_numeric(
            dataset_folds["seeds_averaged"], errors="coerce"
        )
        if seeds.isna().any() or not seeds.eq(expected_seeds).all():
            found = sorted(dataset_folds["seeds_averaged"].dropna().unique())
            raise ValueError(
                f"Expected {expected_seeds} averaged seeds in every fold of "
                f"{dataset}; found: {found}"
            )
        # The split seed is fixed, so the five seed-averaged folds, rather than
        # seed-fold runs, are the independent blocks.
        pivot = dataset_folds.pivot(
            index="fold", columns="model_name", values=metric
        )
        if pivot.isna().any().any():
            raise ValueError(
                f"Models in {dataset} do not share the same complete folds"
            )
        if pivot.empty:
            continue
        ranks = pivot.rank(axis=1, ascending=False, method="average")
        average_ranks = ranks.mean(axis=0).sort_values()
        for model, average_rank in average_ranks.items():
            rank_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "complete_folds": len(pivot),
                    "seeds_averaged_within_fold": int(
                        dataset_folds.loc[
                            dataset_folds["model_name"] == model,
                            "seeds_averaged",
                        ].iloc[0]
                    ),
                    "average_rank": float(average_rank),
                }
            )
        if pivot.shape[1] >= 3 and len(pivot) >= 2:
            statistic, p_value = friedmanchisquare(
                *(pivot[model].to_numpy() for model in pivot.columns)
            )
            friedman_rows.append(
                {
                    "dataset": dataset,
                    "models": pivot.shape[1],
                    "complete_folds": len(pivot),
                    "analysis_unit": (
                        "fold-level metric recomputed from training-seed-"
                        "averaged probabilities"
                    ),
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                }
            )
            standard_error = np.sqrt(
                pivot.shape[1] * (pivot.shape[1] + 1) / (6.0 * len(pivot))
            )
            for model_a, model_b in combinations(pivot.columns, 2):
                q_value = abs(average_ranks[model_a] - average_ranks[model_b]) / standard_error
                p_nemenyi = studentized_range.sf(
                    q_value * np.sqrt(2.0), pivot.shape[1], np.inf
                )
                nemenyi_rows.append(
                    {
                        "dataset": dataset,
                        "model_a": model_a,
                        "model_b": model_b,
                        "rank_difference": float(
                            abs(average_ranks[model_a] - average_ranks[model_b])
                        ),
                        "p_value": float(p_nemenyi),
                    }
                )

        dataset_wilcoxon: list[dict[str, object]] = []
        for model_a, model_b in combinations(pivot.columns, 2):
            differences = pivot[model_a].to_numpy() - pivot[model_b].to_numpy()
            p_value = 1.0 if np.allclose(differences, 0) else float(
                wilcoxon(differences, alternative="two-sided", method="auto").pvalue
            )
            dataset_wilcoxon.append(
                {
                    "dataset": dataset,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_pairs": len(differences),
                    "mean_difference_a_minus_b": float(np.mean(differences)),
                    "median_difference_a_minus_b": float(np.median(differences)),
                    "matched_rank_biserial_effect": _matched_rank_biserial(differences),
                    "p_value": p_value,
                }
            )
        adjusted = _holm_adjust([row["p_value"] for row in dataset_wilcoxon])
        for row, adjusted_p in zip(dataset_wilcoxon, adjusted, strict=True):
            row["holm_scope"] = "within dataset/protocol"
            row["holm_family_size"] = len(dataset_wilcoxon)
            row["p_value_holm"] = adjusted_p
            wilcoxon_rows.append(row)

    return {
        "average_ranks": pd.DataFrame(rank_rows),
        "friedman": pd.DataFrame(friedman_rows),
        "nemenyi": pd.DataFrame(nemenyi_rows),
        "wilcoxon_holm": pd.DataFrame(wilcoxon_rows),
    }


def build_statistical_workbook(
    fold_metrics: pd.DataFrame,
    output_path: str | Path,
    metric: str = "test.f1_macro",
    *,
    expected_folds: int = 5,
    expected_seeds: int = 3,
) -> None:
    tables = compute_statistical_tables(
        fold_metrics,
        metric=metric,
        expected_folds=expected_folds,
        expected_seeds=expected_seeds,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path) as writer:
        for sheet_name, table in tables.items():
            table.to_excel(writer, sheet_name=sheet_name, index=False)


def _holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def _matched_rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[~np.isclose(differences, 0)]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    denominator = float(ranks.sum())
    return float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / denominator)
