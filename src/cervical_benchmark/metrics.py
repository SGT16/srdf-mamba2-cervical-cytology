from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    jaccard_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    predictions = probabilities.argmax(axis=1)
    labels = np.arange(len(class_names))
    macro = precision_recall_fscore_support(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    micro = precision_recall_fscore_support(
        targets, predictions, labels=labels, average="micro", zero_division=0
    )
    per_class = precision_recall_fscore_support(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    one_hot = np.eye(len(class_names), dtype=np.float64)[targets]
    roc_auc_ovr_macro = _safe_roc_auc(targets, probabilities, labels, len(class_names), "macro")
    roc_auc_ovr_weighted = _safe_roc_auc(targets, probabilities, labels, len(class_names), "weighted")
    roc_auc_ovr_micro = _safe_roc_auc(targets, probabilities, labels, len(class_names), "micro")
    average_precision_macro = _safe_average_precision(targets, probabilities, one_hot, len(class_names), "macro")
    average_precision_weighted = _safe_average_precision(
        targets, probabilities, one_hot, len(class_names), "weighted"
    )
    average_precision_micro = _safe_average_precision(targets, probabilities, one_hot, len(class_names), "micro")
    matrix = confusion_matrix(targets, predictions, labels=labels)
    per_class_clinical: dict[str, dict[str, float | int]] = {}
    specificities: list[float] = []
    npvs: list[float] = []
    fprs: list[float] = []
    fnrs: list[float] = []
    supports: list[int] = []
    for index, name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        false_negative = int(matrix[index, :].sum() - true_positive)
        false_positive = int(matrix[:, index].sum() - true_positive)
        true_negative = int(matrix.sum() - true_positive - false_negative - false_positive)
        specificity = true_negative / max(1, true_negative + false_positive)
        npv = true_negative / max(1, true_negative + false_negative)
        false_positive_rate = false_positive / max(1, false_positive + true_negative)
        false_negative_rate = false_negative / max(1, false_negative + true_positive)
        specificities.append(specificity)
        npvs.append(npv)
        fprs.append(false_positive_rate)
        fnrs.append(false_negative_rate)
        supports.append(int(per_class[3][index]))
        per_class_clinical[name] = {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
            "precision_ppv": float(per_class[0][index]),
            "sensitivity_recall": float(per_class[1][index]),
            "specificity": specificity,
            "npv": npv,
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate,
            "f1": float(per_class[2][index]),
            "support": int(per_class[3][index]),
        }
    support_weights = np.asarray(supports, dtype=np.float64)
    if support_weights.sum() == 0:
        support_weights = np.ones_like(support_weights)
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    ece = expected_calibration_error(targets, probabilities)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "precision_micro": float(micro[0]),
        "recall_micro": float(micro[1]),
        "f1_micro": float(micro[2]),
        "jaccard_macro": float(jaccard_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "jaccard_weighted": float(
            jaccard_score(targets, predictions, labels=labels, average="weighted", zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(targets, predictions)),
        "cohen_kappa": float(cohen_kappa_score(targets, predictions)),
        "roc_auc_ovr_macro": roc_auc_ovr_macro,
        "roc_auc_ovr_weighted": roc_auc_ovr_weighted,
        "roc_auc_ovr_micro": roc_auc_ovr_micro,
        "average_precision_macro": average_precision_macro,
        "average_precision_weighted": average_precision_weighted,
        "average_precision_micro": average_precision_micro,
        "log_loss": float(log_loss(targets, probabilities, labels=labels)),
        "specificity_macro": float(np.mean(specificities)),
        "specificity_weighted": float(np.average(specificities, weights=support_weights)),
        "npv_macro": float(np.mean(npvs)),
        "npv_weighted": float(np.average(npvs, weights=support_weights)),
        "false_positive_rate_macro": float(np.mean(fprs)),
        "false_negative_rate_macro": float(np.mean(fnrs)),
        "false_positive_rate_weighted": float(np.average(fprs, weights=support_weights)),
        "false_negative_rate_weighted": float(np.average(fnrs, weights=support_weights)),
        "brier_score_multiclass": brier,
        "expected_calibration_error": ece,
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class_clinical,
    }


def _safe_roc_auc(
    targets: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    average: str,
) -> float:
    try:
        if num_classes == 2:
            return float(roc_auc_score(targets, probabilities[:, 1]))
        return float(
            roc_auc_score(
                targets,
                probabilities,
                labels=labels,
                multi_class="ovr",
                average=average,
            )
        )
    except ValueError:
        return float("nan")


def _safe_average_precision(
    targets: np.ndarray,
    probabilities: np.ndarray,
    one_hot: np.ndarray,
    num_classes: int,
    average: str,
) -> float:
    try:
        if num_classes == 2:
            return float(average_precision_score(targets, probabilities[:, 1]))
        return float(average_precision_score(one_hot, probabilities, average=average))
    except ValueError:
        return float("nan")


def expected_calibration_error(
    targets: np.ndarray, probabilities: np.ndarray, num_bins: int = 15
) -> float:
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = predictions == targets
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidences > lower) & (confidences <= upper)
        if mask.any():
            error += mask.mean() * abs(float(correct[mask].mean()) - float(confidences[mask].mean()))
    return float(error)


def bootstrap_confidence_intervals(
    targets: np.ndarray,
    probabilities: np.ndarray,
    samples: int,
    confidence_level: float,
    seed: int,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, object]]:
    """Bootstrap confidence intervals for core metrics.

    When source-group identifiers are supplied, complete source groups are sampled
    with replacement. This preserves dependence among crops from the same cell,
    slide, mini-patch, or patient instead of treating them as independent images.
    Mixed-label groups remain intact and are never assigned a dominant class.
    """
    if samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    stratified_image_units: list[list[np.ndarray]] | None = None
    cluster_units: list[np.ndarray] | None = None
    method = "stratified_image_bootstrap"
    mixed_label_groups = 0
    if groups is None:
        stratified_image_units = [
            [np.asarray([index], dtype=int) for index in np.flatnonzero(targets == label)]
            for label in np.unique(targets)
        ]
    else:
        groups = np.asarray(groups).astype(str)
        if len(groups) != len(targets):
            raise ValueError("groups must contain one source-group identifier per target")
        method = "source_group_cluster_bootstrap"
        cluster_units = [np.flatnonzero(groups == group) for group in np.unique(groups)]
        mixed_label_groups = sum(
            int(len(np.unique(targets[indices])) > 1) for indices in cluster_units
        )
    values: dict[str, list[float]] = {
        "accuracy": [],
        "balanced_accuracy": [],
        "precision_macro": [],
        "recall_macro": [],
        "f1_macro": [],
        "specificity_macro": [],
        "mcc": [],
        "roc_auc_ovr_macro": [],
        "average_precision_macro": [],
    }
    labels = np.arange(probabilities.shape[1])
    for _ in range(samples):
        if cluster_units is not None:
            sampled_units = [
                cluster_units[index]
                for index in rng.integers(
                    0, len(cluster_units), size=len(cluster_units)
                )
            ]
        else:
            assert stratified_image_units is not None
            sampled_units = [
                units[index]
                for units in stratified_image_units
                for index in rng.integers(0, len(units), size=len(units))
            ]
        indices = np.concatenate(sampled_units)
        sampled_targets = targets[indices]
        sampled_probabilities = probabilities[indices]
        sampled_predictions = sampled_probabilities.argmax(axis=1)
        values["accuracy"].append(float(accuracy_score(sampled_targets, sampled_predictions)))
        values["balanced_accuracy"].append(
            float(balanced_accuracy_score(sampled_targets, sampled_predictions))
            if len(np.unique(sampled_targets)) > 1
            else float("nan")
        )
        precision, recall, f1, _ = precision_recall_fscore_support(
            sampled_targets,
            sampled_predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        )
        values["precision_macro"].append(float(precision))
        values["recall_macro"].append(float(recall))
        values["f1_macro"].append(float(f1))
        matrix = confusion_matrix(sampled_targets, sampled_predictions, labels=labels)
        specificities = []
        for label in labels:
            true_positive = matrix[label, label]
            false_positive = matrix[:, label].sum() - true_positive
            true_negative = matrix.sum() - matrix[label, :].sum() - false_positive
            specificities.append(true_negative / max(1, true_negative + false_positive))
        values["specificity_macro"].append(float(np.mean(specificities)))
        values["mcc"].append(
            float(matthews_corrcoef(sampled_targets, sampled_predictions))
            if len(np.unique(sampled_targets)) > 1
            else float("nan")
        )
        all_classes_present = len(np.unique(sampled_targets)) == len(labels)
        if not all_classes_present:
            values["roc_auc_ovr_macro"].append(float("nan"))
            values["average_precision_macro"].append(float("nan"))
        else:
            values["roc_auc_ovr_macro"].append(
                _safe_roc_auc(
                    sampled_targets,
                    sampled_probabilities,
                    labels,
                    sampled_probabilities.shape[1],
                    "macro",
                )
            )
            one_hot = np.eye(sampled_probabilities.shape[1], dtype=np.float64)[
                sampled_targets
            ]
            values["average_precision_macro"].append(
                _safe_average_precision(
                    sampled_targets,
                    sampled_probabilities,
                    one_hot,
                    sampled_probabilities.shape[1],
                    "macro",
                )
            )
    alpha = (1.0 - confidence_level) / 2.0
    intervals: dict[str, dict[str, object]] = {}
    for metric, metric_values in values.items():
        finite = np.asarray(metric_values, dtype=float)
        finite = finite[np.isfinite(finite)]
        intervals[metric] = {
            "lower": float(np.quantile(finite, alpha)) if len(finite) else float("nan"),
            "upper": (
                float(np.quantile(finite, 1.0 - alpha))
                if len(finite)
                else float("nan")
            ),
            "confidence_level": confidence_level,
            "requested_bootstrap_samples": samples,
            "valid_bootstrap_samples": int(len(finite)),
            "invalid_bootstrap_samples": int(samples - len(finite)),
            "method": method,
            "source_groups": int(len(cluster_units)) if cluster_units is not None else None,
            "mixed_label_source_groups": mixed_label_groups if cluster_units is not None else None,
        }
    return intervals
