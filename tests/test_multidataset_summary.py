import json

import pandas as pd

from cervical_benchmark.multidataset_summary import (
    _apply_seed_averaged_fold_statistics,
    _build_results_table,
    _build_dataset_sheet_payloads,
    _mean_std,
    _sort_for_live_workbook,
)


def test_live_results_are_grouped_by_family_and_sorted_by_macro_f1() -> None:
    frame = pd.DataFrame(
        {
            "dataset.slug": ["sipakmed"] * 5,
            "dataset.name": ["SIPaKMeD"] * 5,
            "dataset.protocol": ["multiclass"] * 5,
            "family": ["proposed", "cnn", "transformer", "cnn", "metaformer"],
            "model_name": ["p1", "c1", "t1", "c2", "m1"],
            "implementation": ["P1", "C1", "T1", "C2", "M1"],
            "runs": [15] * 5,
            "test.f1_macro.mean": [0.90, 0.80, 0.85, 0.88, 0.86],
            "test.f1_macro.std": [0.01] * 5,
        }
    )

    sorted_frame = _sort_for_live_workbook(
        frame,
        f1_column="test.f1_macro.mean",
    )

    assert sorted_frame["model_name"].tolist() == ["c2", "c1", "t1", "m1", "p1"]
    assert sorted_frame["Family group"].tolist() == [
        "CNN",
        "CNN",
        "Transformer",
        "MetaFormer",
        "Proposed",
    ]
    results = _build_results_table(sorted_frame)
    assert results.columns[:7].tolist() == [
        "Dataset",
        "Protocol",
        "Family",
        "Model",
        "Model ID",
        "Runs",
        "Macro-F1 Mean",
    ]


def test_mean_std_uses_publication_ready_plus_minus_symbol() -> None:
    assert _mean_std(0.8, 0.02) == "0.8000 ± 0.0200"


def test_final_fold_statistics_replace_interim_seed_fold_dispersion(tmp_path) -> None:
    aggregate = pd.DataFrame(
        {
            "dataset.slug": ["sipakmed"],
            "model_name": ["model"],
            "test.f1_macro.mean": [0.80],
            "test.f1_macro.std": [0.10],
        }
    )
    payload = {
        "fold_aggregate_rows": [
            {
                "dataset.slug": "sipakmed",
                "model_name": "model",
                "folds": 5,
                "seeds_averaged": 3,
                "uncertainty_unit": "seed-averaged fold",
                "test.f1_macro.mean": 0.82,
                "test.f1_macro.std": 0.03,
            }
        ]
    }
    (tmp_path / "oof_group_bootstrap_confidence_intervals.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    final, applied = _apply_seed_averaged_fold_statistics(aggregate, tmp_path)

    assert applied is True
    assert final.loc[0, "test.f1_macro.mean"] == 0.82
    assert final.loc[0, "test.f1_macro.std"] == 0.03
    assert final.loc[0, "folds"] == 5
    assert final.loc[0, "seeds_averaged"] == 3


def test_dataset_sheets_add_explicit_macro_f1_rank() -> None:
    results = pd.DataFrame(
        {
            "Dataset": ["Herlev (7-class original)"] * 3,
            "Protocol": ["multiclass"] * 3,
            "Family": ["CNN", "Transformer", "Proposed"],
            "Model": ["C", "T", "P"],
            "Model ID": ["c", "t", "p"],
            "Runs": [15, 15, 15],
            "Macro-F1 Mean": [0.70, 0.80, 0.90],
            "Precision Mean": [0.71, 0.81, 0.91],
        }
    )

    sheets = _build_dataset_sheet_payloads(results)

    assert len(sheets) == 1
    assert sheets[0]["name"] == "Dataset - Herlev"
    headers, *rows = sheets[0]["rows"]
    rank_column = headers.index("Dataset Rank")
    assert [row[rank_column] for row in rows] == [3, 2, 1]
    assert sheets[0]["topThreeGroupColumns"] == ["Dataset", "Protocol"]
