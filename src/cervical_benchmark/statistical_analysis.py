from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon


def build_statistical_workbook(
    runs: pd.DataFrame,
    output_path: str | Path,
    metric: str = "test.f1_macro",
) -> None:
    required = {"dataset.slug", "model_name", "seed", "fold", metric}
    if missing := sorted(required - set(runs.columns)):
        raise ValueError(f"Statistical analysis is missing columns: {missing}")
    rank_rows: list[dict[str, object]] = []
    friedman_rows: list[dict[str, object]] = []
    nemenyi_rows: list[dict[str, object]] = []
    wilcoxon_rows: list[dict[str, object]] = []

    for dataset, dataset_runs in runs.groupby("dataset.slug", sort=True):
        # The split seed is fixed, so different training seeds reuse the same
        # held-out groups. Average seeds within each fold before inference; the
        # five folds, rather than seed-fold pairs, are the independent blocks.
        pivot = dataset_runs.pivot_table(
            index="fold", columns="model_name", values=metric, aggfunc="mean"
        ).dropna(axis=0, how="any")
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
                        dataset_runs.loc[
                            dataset_runs["model_name"] == model, "seed"
                        ].nunique()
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
                    "analysis_unit": "fold after averaging training seeds",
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
            row["p_value_holm"] = adjusted_p
            wilcoxon_rows.append(row)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path) as writer:
        pd.DataFrame(rank_rows).to_excel(writer, sheet_name="average_ranks", index=False)
        pd.DataFrame(friedman_rows).to_excel(writer, sheet_name="friedman", index=False)
        pd.DataFrame(nemenyi_rows).to_excel(writer, sheet_name="nemenyi", index=False)
        pd.DataFrame(wilcoxon_rows).to_excel(writer, sheet_name="wilcoxon_holm", index=False)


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
