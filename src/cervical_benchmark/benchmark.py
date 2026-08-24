from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .console import console_line
from .data import discover_samples_from_config
from .fingerprint import protocol_fingerprint, resolved_training_config
from .models import MODEL_REGISTRY
from .reporting import build_summary
from .utils import load_yaml, save_json


def _desired_batch_settings(
    config: dict, model_name: str, epochs_override: int | None = None
) -> tuple[int, int]:
    training = resolved_training_config(
        config, model_name, epochs_override=epochs_override
    )
    return int(training["batch_size"]), int(training.get("gradient_accumulation_steps", 1))


def _completed_result_matches_config(result_path: Path, expected_fingerprint: str) -> bool:
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        return (
            result.get("status") in {"ok", "validation_probe"}
            and result.get("protocol_fingerprint") == expected_fingerprint
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _archive_superseded_result(result_path: Path) -> None:
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        fingerprint = str(result.get("protocol_fingerprint") or "legacy")[:12]
        archive_path = result_path.with_name(f"result.superseded_{fingerprint}.json")
        if not archive_path.exists():
            shutil.copy2(result_path, archive_path)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return


def _refresh_completed_metrics_workbook(config: dict) -> None:
    if not config["benchmark"].get("refresh_completed_metrics_workbook", False):
        return
    if "/pilots/" in str(config["benchmark"].get("output_dir", "")).replace("\\", "/"):
        return
    project_root = Path(__file__).resolve().parents[2]
    try:
        command = [
            sys.executable,
            "-m",
            "cervical_benchmark.multidataset_summary",
            "--outputs",
            "outputs/v2/standalone/core/*",
            "outputs/v2/standalone/progressive/*",
            "outputs/v2/standalone/ablation/*",
            "--destination",
            "outputs/v2/live_results",
            "--live-fast",
        ]
        completed = subprocess.run(
            command,
            check=False,
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if completed.returncode == 0:
            console_line(
                "Excel workbook refreshed after the model: "
                "outputs/v2/live_results/combined_cervical_benchmark_results.xlsx"
            )
        else:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            suffix = f" ({detail[-1]})" if detail else ""
            console_line(f"Excel refresh warning: exit code {completed.returncode}{suffix}")
    except (OSError, subprocess.SubprocessError) as exc:
        console_line(f"Excel refresh warning: {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a configured cervical cytology benchmark")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--models", nargs="*", help="Override config model list")
    parser.add_argument(
        "--families",
        nargs="*",
        choices=["cnn", "transformer", "metaformer", "mamba_baseline", "proposed", "mamba2"],
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Run a validation-only hyperparameter probe without evaluating the test split",
    )
    parser.add_argument("--seeds", nargs="*", type=int, help="Override config seed list")
    parser.add_argument("--folds", nargs="*", type=int, help="Override cross-validation folds")
    parser.add_argument("--epochs", type=int, help="Override epochs (useful for smoke tests)")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--early-stopping-min-epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--output-dir", help="Override benchmark.output_dir")
    parser.add_argument(
        "--lightweight-artifacts",
        action="store_true",
        help="Disable bootstrap, saliency, annotated images, and FLOP profiling for pilots",
    )
    parser.add_argument("--force", action="store_true", help="Rerun completed model/seed/fold jobs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    data = config["data"]
    benchmark = config["benchmark"]
    if args.output_dir:
        benchmark["output_dir"] = args.output_dir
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
    if args.validation_only:
        benchmark["validation_only"] = True
    samples = discover_samples_from_config(data)
    dataset_name = str(
        data.get("name") or data.get("base_slug") or data.get("dataset") or "dataset"
    )
    protocol_name = str(data.get("protocol") or "classification")
    models = args.models or benchmark["models"]
    if args.families:
        models = [name for name in models if MODEL_REGISTRY[name].family in args.families]
    seeds = args.seeds or benchmark["seeds"]
    if config["data"].get("split_strategy", "holdout") == "stratified_group_kfold":
        folds: list[int | None] = args.folds or benchmark.get(
            "folds", list(range(int(config["data"].get("num_folds", 5))))
        )
    else:
        folds = [None]
    unknown = sorted(set(models) - set(MODEL_REGISTRY))
    if unknown:
        raise KeyError(f"Unknown models: {unknown}")
    output_dir = Path(benchmark["output_dir"])

    for model_name in models:
        model_changed = False
        for seed in seeds:
            for fold in folds:
                run_dir = output_dir / "runs" / model_name / f"seed_{seed}"
                if fold is not None:
                    run_dir = run_dir / f"fold_{fold}"
                result_path = run_dir / "result.json"
                expected_fingerprint, _ = protocol_fingerprint(
                    config,
                    model_name,
                    samples,
                    seed=int(seed),
                    fold=fold,
                    epochs_override=args.epochs,
                )
                if result_path.exists() and not args.force:
                    if _completed_result_matches_config(result_path, expected_fingerprint):
                        console_line(
                            f"=== skip completed: {dataset_name} / {protocol_name} / "
                            f"{model_name} / seed {seed}"
                            f"{'' if fold is None else f' / fold {fold}'} ===",
                            leading_blank=True,
                        )
                        continue
                    _archive_superseded_result(result_path)
                    desired_batch, desired_accum = _desired_batch_settings(
                        config, model_name, args.epochs
                    )
                    console_line(
                        f"=== rerun configuration mismatch: {model_name} / "
                        f"batch {desired_batch} / accum {desired_accum} / "
                        f"fingerprint {expected_fingerprint[:12]} ===",
                        leading_blank=True,
                    )
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "cervical_benchmark.train",
                    "--config",
                    args.config,
                    "--model",
                    model_name,
                    "--seed",
                    str(seed),
                ]
                if fold is not None:
                    command.extend(["--fold", str(fold)])
                if args.epochs is not None:
                    command.extend(["--epochs", str(args.epochs)])
                if args.learning_rate is not None:
                    command.extend(["--learning-rate", str(args.learning_rate)])
                if args.weight_decay is not None:
                    command.extend(["--weight-decay", str(args.weight_decay)])
                if args.early_stopping_min_epochs is not None:
                    command.extend(
                        ["--early-stopping-min-epochs", str(args.early_stopping_min_epochs)]
                    )
                if args.num_workers is not None:
                    command.extend(["--num-workers", str(args.num_workers)])
                if args.prefetch_factor is not None:
                    command.extend(["--prefetch-factor", str(args.prefetch_factor)])
                if args.output_dir:
                    command.extend(["--output-dir", args.output_dir])
                if args.lightweight_artifacts:
                    command.append("--lightweight-artifacts")
                if args.validation_only:
                    command.append("--validation-only")
                fold_text = "" if fold is None else f" / fold {fold}"
                console_line(
                    f"=== {dataset_name} / {protocol_name} / "
                    f"{model_name} / seed {seed}{fold_text} ===",
                    leading_blank=True,
                )
                completed = subprocess.run(command, check=False)
                if completed.returncode != 0:
                    error = {
                        "status": "failed",
                        "model_name": model_name,
                        "seed": seed,
                        "return_code": completed.returncode,
                        "command": command,
                    }
                    save_json(error, run_dir / "error.json")
                    if not benchmark.get("continue_on_error", True):
                        raise SystemExit(completed.returncode)
                else:
                    (run_dir / "error.json").unlink(missing_ok=True)
                    model_changed = True
                build_summary(output_dir)
        if model_changed and not args.validation_only:
            _refresh_completed_metrics_workbook(config)

    summary = build_summary(output_dir)
    if summary.empty:
        if args.validation_only:
            console_line("Validation-only probes completed; the test split was not evaluated.")
        else:
            console_line("No successful runs were found.")
    else:
        columns = ["model_name", "family", "test.f1_macro", "test.accuracy", "timing.training_seconds"]
        console_line(summary[columns].to_string(index=False), leading_blank=True)
        console_line(f"Summary: {output_dir / 'benchmark_summary.xlsx'}", leading_blank=True)


if __name__ == "__main__":
    main()
