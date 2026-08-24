from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cervical_benchmark.artifacts import aggregate_group_predictions
from cervical_benchmark.data import make_grouped_cv_split
from cervical_benchmark.fingerprint import protocol_fingerprint
from cervical_benchmark.statistical_analysis import compute_statistical_tables
from scripts.export_oof_predictions import _average_training_seed_predictions


def test_protocol_fingerprint_changes_with_source_group(tmp_path: Path) -> None:
    image = tmp_path / "sample.bmp"
    image.write_bytes(b"image-bytes")
    config = {
        "data": {"root": str(tmp_path), "image_size": 224},
        "training": {"batch_size": 64, "gradient_accumulation_steps": 1, "epochs": 100},
        "benchmark": {"model_overrides": {}, "models": ["vgg16"], "output_dir": "ignored"},
        "artifacts": {"bootstrap_samples": 2000},
    }
    samples = pd.DataFrame(
        [{"path": str(image), "label": 0, "class_name": "A", "source_group": "patient_1"}]
    )
    first, _ = protocol_fingerprint(config, "vgg16", samples, seed=42, fold=0)
    samples.loc[0, "source_group"] = "patient_2"
    second, _ = protocol_fingerprint(config, "vgg16", samples, seed=42, fold=0)
    assert first != second


def test_statistical_tables_use_precomputed_seed_averaged_fold_metrics() -> None:
    rows = []
    for fold in (0, 1):
        for index, model in enumerate(("a", "b", "c")):
            rows.append(
                {
                    "dataset.slug": "demo",
                    "model_name": model,
                    "fold": fold,
                    "seeds_averaged": 3,
                    "test.f1_macro": 0.9 - 0.02 * index + 0.001 * fold,
                }
            )
    tables = compute_statistical_tables(
        pd.DataFrame(rows), expected_folds=2
    )
    assert set(tables) == {
        "average_ranks",
        "friedman",
        "nemenyi",
        "wilcoxon_holm",
    }
    ranks = tables["average_ranks"]
    comparisons = tables["wilcoxon_holm"]
    assert ranks["complete_folds"].eq(2).all()
    assert ranks["seeds_averaged_within_fold"].eq(3).all()
    assert comparisons["n_pairs"].eq(2).all()


def test_statistical_tables_reject_seed_level_duplicates() -> None:
    rows = [
        {
            "dataset.slug": "demo",
            "model_name": "a",
            "fold": 0,
            "seeds_averaged": 1,
            "test.f1_macro": value,
        }
        for value in (0.8, 0.9)
    ]
    with pytest.raises(ValueError, match="one seed-averaged metric row"):
        compute_statistical_tables(pd.DataFrame(rows))


def test_fixed_split_seed_keeps_assignments_identical_across_training_seeds() -> None:
    rows = []
    for label, class_name in enumerate(("normal", "abnormal")):
        for patient in range(10):
            for image in range(2):
                rows.append(
                    {
                        "path": f"/{class_name}/p{patient}_{image}.png",
                        "class_name": class_name,
                        "label": label,
                        "source_group": f"{class_name}_patient_{patient}",
                    }
                )
    samples = pd.DataFrame(rows)
    # Training seeds may differ, but both runs deliberately consume split_seed=42.
    assignments = []
    for _training_seed in (42, 123, 2025):
        split = make_grouped_cv_split(samples, seed=42, fold=0, num_folds=5)
        assignments.append(split.set_index("path")["split"].sort_index())
    pd.testing.assert_series_equal(assignments[0], assignments[1])
    pd.testing.assert_series_equal(assignments[0], assignments[2])


def test_group_probability_aggregation_and_mixed_label_guard() -> None:
    predictions = pd.DataFrame(
        [
            {
                "source_group": "patient_1",
                "true_index": 0,
                "probability_normal": 0.8,
                "probability_abnormal": 0.2,
            },
            {
                "source_group": "patient_1",
                "true_index": 0,
                "probability_normal": 0.6,
                "probability_abnormal": 0.4,
            },
            {
                "source_group": "patient_2",
                "true_index": 1,
                "probability_normal": 0.1,
                "probability_abnormal": 0.9,
            },
        ]
    )
    grouped, status = aggregate_group_predictions(predictions, ["normal", "abnormal"])
    assert status["eligible"] is True
    assert len(grouped) == 2
    assert grouped.loc[grouped["source_group"] == "patient_1", "probability_normal"].item() == 0.7

    predictions.loc[1, "true_index"] = 1
    grouped, status = aggregate_group_predictions(predictions, ["normal", "abnormal"])
    assert grouped.empty
    assert status["eligible"] is False


def test_oof_probabilities_are_averaged_within_fold_across_seeds() -> None:
    rows = []
    for seed, normal_probability in ((42, 0.9), (123, 0.7), (2025, 0.5)):
        rows.append(
            {
                "dataset": "demo",
                "model": "model_a",
                "seed": seed,
                "fold": 0,
                "path": "/sample.png",
                "source_group": "patient_1",
                "true_label": "normal",
                "true_index": 0,
                "probability_normal": normal_probability,
                "probability_abnormal": 1.0 - normal_probability,
            }
        )
    averaged = _average_training_seed_predictions(pd.DataFrame(rows))
    assert len(averaged) == 1
    assert averaged.loc[0, "training_seed_count"] == 3
    assert averaged.loc[0, "probability_normal"] == pytest.approx(0.7)
    assert averaged.loc[0, "predicted_index"] == 0
