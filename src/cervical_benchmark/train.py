from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from .artifacts import (
    aggregate_group_predictions,
    build_predictions_frame,
    save_annotated_predictions,
    save_saliency_examples,
)
from .console import console_line
from .data import (
    build_transforms,
    build_group_leakage_audit,
    class_names_from_samples,
    dataset_slug_from_config,
    discover_samples_from_config,
    make_grouped_cv_split,
    make_grouped_split,
    make_loaders,
)
from .engine import evaluate, fit, inference_benchmark
from .fingerprint import protocol_fingerprint, resolved_training_config
from .metrics import bootstrap_confidence_intervals, classification_metrics
from .models import create_model, parameter_counts
from .profiling import profile_complexity
from .protocol import collect_hardware_info, save_evaluation_protocol
from .reporting import (
    save_table,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_history,
    plot_direction_weights,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from .utils import (
    load_yaml,
    package_versions,
    resolve_device,
    resolve_precision,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one cervical cytology benchmark model")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, help="Cross-validation fold index")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--early-stopping-min-epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--output-dir", help="Override benchmark.output_dir")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lightweight-artifacts", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    return parser.parse_args()


def _complexity_with_cache(
    model: nn.Module,
    *,
    model_name: str,
    num_classes: int,
    image_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    output_dir: Path,
    artifact_config: dict,
) -> dict[str, object]:
    if not artifact_config.get("profile_flops", True):
        return {}
    use_cache = bool(artifact_config.get("cache_profile_flops", True))
    cache_path = (
        output_dir
        / "efficiency_profiles"
        / f"{model_name}_classes-{num_classes}_image-{image_size}.json"
    )
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                return cached
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    result = profile_complexity(
        model,
        image_size,
        device=device,
        amp_dtype=amp_dtype,
    )
    if use_cache:
        save_json(result, cache_path)
    return result


def _remove_stale_heavy_artifacts(run_dir: Path) -> None:
    resolved_run_dir = run_dir.resolve()
    for name in ("test_images", "saliency_examples"):
        target = (run_dir / name).resolve()
        if resolved_run_dir not in target.parents:
            raise RuntimeError(f"Refusing to remove an unsafe artifact path: {target}")
        if target.is_dir():
            shutil.rmtree(target)


def run(args: argparse.Namespace) -> dict[str, object]:
    config = load_yaml(args.config)
    if args.num_workers is not None:
        config["data"]["num_workers"] = args.num_workers
    if args.prefetch_factor is not None:
        config["data"]["prefetch_factor"] = args.prefetch_factor
    for key, value in (
        ("learning_rate", args.learning_rate),
        ("weight_decay", args.weight_decay),
        ("early_stopping_min_epochs", args.early_stopping_min_epochs),
    ):
        if value is not None:
            config["training"][key] = value
    if args.lightweight_artifacts:
        config.setdefault("artifacts", {}).update(
            {
                "cache_profile_flops": True,
                "bootstrap_samples": 0,
                "save_annotated_test_images": False,
                "save_saliency_examples": False,
                "retain_checkpoint": False,
            }
        )
    data_config = config["data"]
    training = resolved_training_config(
        config, args.model, epochs_override=args.epochs
    )
    benchmark = config["benchmark"]
    if args.validation_only:
        benchmark["validation_only"] = True
    artifact_config = config.get("artifacts", {})
    if args.batch_size is not None:
        training["batch_size"] = args.batch_size
    if args.pretrained is not None:
        training["pretrained"] = args.pretrained
    training["effective_batch_size"] = int(training["batch_size"]) * int(
        training.get("gradient_accumulation_steps", 1)
    )

    seed_everything(args.seed)
    device = resolve_device()
    amp_dtype, precision_name = resolve_precision(training["precision"], device)
    output_dir = Path(args.output_dir or benchmark["output_dir"])
    run_dir = output_dir / "runs" / args.model / f"seed_{args.seed}"
    if args.fold is not None:
        run_dir = run_dir / f"fold_{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.lightweight_artifacts:
        _remove_stale_heavy_artifacts(run_dir)

    samples = discover_samples_from_config(data_config)
    fingerprint, fingerprint_payload = protocol_fingerprint(
        config,
        args.model,
        samples,
        seed=args.seed,
        fold=args.fold,
        epochs_override=args.epochs,
    )
    class_names = class_names_from_samples(samples)
    dataset_slug = dataset_slug_from_config(data_config)
    split_strategy = data_config.get("split_strategy", "holdout")
    split_seed = int(data_config.get("split_seed", 42))
    if split_strategy == "stratified_group_kfold":
        fold = 0 if args.fold is None else args.fold
        split_frame = make_grouped_cv_split(
            samples,
            seed=split_seed,
            fold=fold,
            num_folds=int(data_config.get("num_folds", 5)),
        )
        split_name = f"{dataset_slug}_split_seed_{split_seed}_fold_{fold}.xlsx"
    elif split_strategy == "holdout":
        fold = None
        split_frame = make_grouped_split(
            samples,
            seed=split_seed,
            val_fraction=float(data_config["val_fraction"]),
            test_fraction=float(data_config["test_fraction"]),
        )
        split_name = f"{dataset_slug}_split_seed_{split_seed}.xlsx"
    else:
        raise ValueError(f"Unknown split_strategy: {split_strategy}")

    dataset_name = str(
        data_config.get("name")
        or data_config.get("base_slug")
        or data_config.get("dataset")
        or dataset_slug
    )
    protocol_name = str(
        data_config.get("protocol")
        or ("binary" if len(class_names) == 2 else "multiclass")
    )
    if fold is None:
        fold_text = "holdout"
    else:
        fold_text = f"{fold + 1}/{int(data_config.get('num_folds', 5))} (index={fold})"
    console_line(
        f"dataset={dataset_name} | protocol={protocol_name} | model={args.model} | "
        f"fold={fold_text} | training_seed={args.seed} | split_seed={split_seed}",
        leading_blank=True,
    )

    split_path = output_dir / "splits" / split_name
    split_path.parent.mkdir(parents=True, exist_ok=True)
    save_table(split_frame, split_path, index=False)
    group_leakage_audit = build_group_leakage_audit(split_frame)
    save_json(group_leakage_audit, run_dir / "group_leakage_audit.json")
    loaders = make_loaders(
        split_frame,
        image_size=int(data_config["image_size"]),
        batch_size=int(training["batch_size"]),
        num_workers=int(data_config["num_workers"]),
        seed=args.seed,
        augmentation_policy=str(data_config.get("augmentation_policy", "geometric")),
        prefetch_factor=int(data_config.get("prefetch_factor", 4)),
    )

    model, model_metadata = create_model(
        args.model,
        num_classes=len(class_names),
        image_size=int(data_config["image_size"]),
        pretrained=bool(training["pretrained"]),
    )
    total_parameters, trainable_parameters = parameter_counts(model)
    model = model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    checkpoint_path = run_dir / "best.pt"
    history, timing = fit(
        model=model,
        train_loader=loaders.train,
        val_loader=loaders.val,
        device=device,
        amp_dtype=amp_dtype,
        epochs=int(training["epochs"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        warmup_epochs=int(training["warmup_epochs"]),
        label_smoothing=float(training["label_smoothing"]),
        grad_clip=float(training["grad_clip"]),
        early_stopping_patience=int(training["early_stopping_patience"]),
        early_stopping_min_epochs=int(training.get("early_stopping_min_epochs", 1)),
        checkpoint_path=checkpoint_path,
        gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", 1)),
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    if args.validation_only:
        history_frame = pd.DataFrame(history)
        save_table(history_frame, run_dir / "history.xlsx", index=False)
        plot_history(history_frame, run_dir / "history.png")
        split_counts = (
            split_frame.groupby(["split", "class_name"])
            .size()
            .unstack(fill_value=0)
            .to_dict("index")
        )
        result = {
            "status": "validation_probe",
            "protocol_fingerprint": fingerprint,
            "protocol_fingerprint_payload": fingerprint_payload,
            **model_metadata,
            "seed": args.seed,
            "training_seed": args.seed,
            "split_seed": split_seed,
            "fold": fold,
            "precision": precision_name,
            "dataset": {
                "slug": dataset_slug,
                "base_slug": data_config.get("base_slug", dataset_slug),
                "protocol": data_config.get("protocol"),
                "name": dataset_name,
                "class_names": class_names,
                "num_classes": len(class_names),
                "num_samples": int(len(samples)),
                "num_source_groups": int(samples["source_group"].nunique()),
                "group_level": data_config.get("group_level", "source_group"),
            },
            "validation": {
                "best_f1_macro": timing["best_val_f1_macro"],
                "best_epoch": timing["best_epoch"],
            },
            "parameters": {"total": total_parameters, "trainable": trainable_parameters},
            "timing": timing,
            "split_counts": split_counts,
            "group_leakage_audit": group_leakage_audit,
            "training_config": training,
            "data_config": data_config,
            "hardware": collect_hardware_info(device),
            "versions": package_versions(),
        }
        save_json(result, run_dir / "result.json")
        console_line(
            f"completed validation probe model={args.model} seed={args.seed} "
            f"best_val_f1={timing['best_val_f1_macro']:.4f}"
        )
        return result
    criterion = nn.CrossEntropyLoss()
    if hasattr(model, "reset_direction_statistics"):
        model.reset_direction_statistics()
    test_basic, targets, probabilities = evaluate(
        model, loaders.test, criterion, device, amp_dtype
    )
    direction_statistics = (
        model.direction_statistics() if hasattr(model, "direction_statistics") else {}
    )
    test_metrics = classification_metrics(targets, probabilities, class_names)
    test_manifest = loaders.test.dataset.frame
    confidence_intervals = bootstrap_confidence_intervals(
        targets,
        probabilities,
        samples=int(artifact_config.get("bootstrap_samples", 0)),
        confidence_level=float(artifact_config.get("confidence_level", 0.95)),
        seed=args.seed + (0 if fold is None else fold * 1000),
        groups=test_manifest["source_group"].to_numpy(),
    )
    test_metrics["loss"] = test_basic["loss"]
    test_metrics["evaluation_seconds"] = test_basic["seconds"]
    test_metrics["images_per_second"] = test_basic["images_per_second"]
    inference = inference_benchmark(
        model, int(data_config["image_size"]), device, amp_dtype, batch_size=1
    )
    timing["batch1_latency_ms"] = inference["latency_mean_ms"]
    timing["inference"] = inference
    timing["peak_gpu_memory_mib"] = torch.cuda.max_memory_allocated(device) / (1024**2)
    complexity = _complexity_with_cache(
        model,
        model_name=args.model,
        num_classes=len(class_names),
        image_size=int(data_config["image_size"]),
        device=device,
        amp_dtype=amp_dtype,
        output_dir=output_dir,
        artifact_config=artifact_config,
    )

    history_frame = pd.DataFrame(history)
    save_table(history_frame, run_dir / "history.xlsx", index=False)
    plot_history(history_frame, run_dir / "history.png")
    plot_confusion_matrix(
        test_metrics["confusion_matrix"], class_names, run_dir / "confusion_matrix.png"
    )
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        class_names,
        run_dir / "confusion_matrix_normalized.png",
        normalize=True,
    )
    plot_roc_curves(targets, probabilities, class_names, run_dir / "roc_curves.png")
    plot_precision_recall_curves(
        targets, probabilities, class_names, run_dir / "precision_recall_curves.png"
    )
    plot_calibration_curve(targets, probabilities, run_dir / "calibration_curve.png")
    plot_direction_weights(direction_statistics, run_dir / "direction_weights.png")
    per_class_frame = pd.DataFrame(test_metrics["per_class"]).T
    save_table(
        per_class_frame,
        run_dir / "classification_report.xlsx",
        index=True,
        index_label="class",
    )
    predictions_frame = build_predictions_frame(
        test_manifest, targets, probabilities, class_names
    )
    save_table(predictions_frame, run_dir / "test_predictions.xlsx", index=False)
    group_level_evaluation: dict[str, object] = {
        "requested": bool(data_config.get("report_group_level_metrics", False)),
        "group_level": data_config.get("group_level", "source_group"),
    }
    if group_level_evaluation["requested"]:
        group_predictions, group_status = aggregate_group_predictions(
            predictions_frame, class_names
        )
        group_level_evaluation.update(group_status)
        if group_status["eligible"]:
            probability_columns = group_status["probability_columns"]
            group_targets = group_predictions["true_index"].to_numpy(dtype=int)
            group_probabilities = group_predictions[probability_columns].to_numpy(
                dtype=float
            )
            group_metrics = classification_metrics(
                group_targets,
                group_probabilities,
                class_names,
            )
            group_level_evaluation["metrics"] = group_metrics
            save_table(
                group_predictions, run_dir / "group_level_predictions.xlsx", index=False
            )
            save_table(
                pd.DataFrame(group_metrics["per_class"]).T,
                run_dir / "group_level_classification_report.xlsx",
                index=True,
                index_label="class",
            )
            plot_confusion_matrix(
                group_metrics["confusion_matrix"],
                class_names,
                run_dir / "group_level_confusion_matrix.png",
            )
            plot_confusion_matrix(
                group_metrics["confusion_matrix"],
                class_names,
                run_dir / "group_level_confusion_matrix_normalized.png",
                normalize=True,
            )
            plot_roc_curves(
                group_targets,
                group_probabilities,
                class_names,
                run_dir / "group_level_roc_curves.png",
            )
            plot_precision_recall_curves(
                group_targets,
                group_probabilities,
                class_names,
                run_dir / "group_level_precision_recall_curves.png",
            )
    split_counts = (
        split_frame.groupby(["split", "class_name"]).size().unstack(fill_value=0).to_dict("index")
    )
    result: dict[str, object] = {
        "status": "ok",
        "protocol_fingerprint": fingerprint,
        "protocol_fingerprint_payload": fingerprint_payload,
        **model_metadata,
        "seed": args.seed,
        "training_seed": args.seed,
        "split_seed": split_seed,
        "fold": fold,
        "precision": precision_name,
        "dataset": {
            "slug": dataset_slug,
            "base_slug": data_config.get("base_slug", dataset_slug),
            "protocol": data_config.get(
                "protocol",
                "binary" if len(class_names) == 2 else "multiclass",
            ),
            "task": data_config.get(
                "task",
                f"{len(class_names)}-class classification",
            ),
            "name": data_config.get("name") or data_config.get("dataset") or dataset_slug,
            "class_names": class_names,
            "num_classes": len(class_names),
            "num_samples": int(len(samples)),
            "num_source_groups": int(samples["source_group"].nunique()),
            "group_level": data_config.get("group_level", "source_group"),
            "class_counts": samples.groupby("class_name").size().to_dict(),
        },
        "parameters": {"total": total_parameters, "trainable": trainable_parameters},
        "complexity": complexity,
        "timing": timing,
        "test": test_metrics,
        "group_level_test": group_level_evaluation,
        "confidence_intervals": confidence_intervals,
        "direction_statistics": direction_statistics,
        "split_counts": split_counts,
        "group_leakage_audit": group_leakage_audit,
        "training_config": training,
        "data_config": data_config,
        "hardware": collect_hardware_info(device),
        "versions": package_versions(),
    }
    save_evaluation_protocol(result, split_frame, data_config["root"], run_dir)
    if artifact_config.get("save_annotated_test_images", True):
        save_annotated_predictions(
            predictions_frame,
            run_dir / "test_images",
            examples_per_group=int(artifact_config.get("paper_examples_per_group", 12)),
        )
    if artifact_config.get("save_saliency_examples", True):
        _, eval_transform = build_transforms(
            int(data_config["image_size"]),
            str(data_config.get("augmentation_policy", "geometric")),
        )
        save_saliency_examples(
            model,
            predictions_frame,
            eval_transform,
            device,
            amp_dtype,
            run_dir / "saliency_examples",
            examples_per_group=int(artifact_config.get("saliency_examples_per_group", 4)),
        )
    # result.json is written after all requested publication artifacts. Optional
    # checkpoint cleanup is housekeeping and does not invalidate completed metrics.
    save_json(result, run_dir / "result.json")
    if not artifact_config.get("retain_checkpoint", True):
        try:
            checkpoint_path.unlink(missing_ok=True)
        except OSError as exc:
            console_line(f"Checkpoint cleanup warning: {exc}")
    console_line(
        f"completed model={args.model} seed={args.seed} "
        f"test_f1={test_metrics['f1_macro']:.4f} result={run_dir / 'result.json'}"
    )
    return result


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
