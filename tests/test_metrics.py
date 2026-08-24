import numpy as np

from cervical_benchmark.metrics import (
    bootstrap_confidence_intervals,
    classification_metrics,
    expected_calibration_error,
)


def test_metrics_for_perfect_predictions() -> None:
    targets = np.array([0, 1, 2, 0, 1, 2])
    probabilities = np.eye(3)[targets] * 0.98 + 0.02 / 3
    metrics = classification_metrics(targets, probabilities, ["a", "b", "c"])
    assert metrics["accuracy"] == 1.0
    assert metrics["specificity_macro"] == 1.0
    assert metrics["cohen_kappa"] == 1.0
    assert expected_calibration_error(targets, probabilities) < 0.02


def test_binary_metrics_use_positive_class_auc() -> None:
    targets = np.array([0, 0, 1, 1])
    probabilities = np.array(
        [
            [0.92, 0.08],
            [0.80, 0.20],
            [0.25, 0.75],
            [0.10, 0.90],
        ]
    )
    metrics = classification_metrics(targets, probabilities, ["negative", "positive"])
    assert metrics["roc_auc_ovr_macro"] == 1.0
    assert metrics["f1_macro"] == 1.0


def test_bootstrap_intervals_are_reproducible() -> None:
    targets = np.array([0, 0, 1, 1, 2, 2])
    probabilities = np.eye(3)[targets] * 0.9 + 0.1 / 3
    first = bootstrap_confidence_intervals(targets, probabilities, 10, 0.95, seed=42)
    second = bootstrap_confidence_intervals(targets, probabilities, 10, 0.95, seed=42)
    assert first == second
    assert first["accuracy"]["lower"] == 1.0


def test_cluster_bootstrap_reports_source_group_method() -> None:
    targets = np.array([0, 0, 1, 1])
    probabilities = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]], dtype=float
    )
    groups = np.array(["source_a", "source_a", "source_b", "source_b"])
    intervals = bootstrap_confidence_intervals(
        targets, probabilities, 10, 0.95, seed=42, groups=groups
    )
    assert intervals["f1_macro"]["method"] == "source_group_cluster_bootstrap"


def test_cluster_bootstrap_keeps_mixed_label_groups_intact() -> None:
    targets = np.array([0, 1, 0, 1, 2, 2])
    probabilities = np.eye(3)[targets] * 0.9 + 0.1 / 3
    groups = np.array(["mixed_a", "mixed_a", "mixed_b", "mixed_b", "class_c", "class_c"])
    intervals = bootstrap_confidence_intervals(
        targets, probabilities, 25, 0.95, seed=42, groups=groups
    )
    assert intervals["f1_macro"]["mixed_label_source_groups"] == 2
    assert intervals["f1_macro"]["valid_bootstrap_samples"] == 25
    assert intervals["roc_auc_ovr_macro"]["invalid_bootstrap_samples"] > 0
