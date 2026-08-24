from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILE_FILE = PROJECT_ROOT / "configs" / "profiles.yaml"
CONFIGS = {
    "sipakmed": "configs/protocols/sipakmed_multiclass.yaml",
    "herlev": "configs/protocols/herlev_multiclass.yaml",
    "cric_cervix": "configs/protocols/cric_cervix_multiclass.yaml",
    "cric_cervix_three_class": "configs/protocols/cric_cervix_three_class.yaml",
    "large_annotated_tct": "configs/protocols/large_annotated_tct_multiclass.yaml",
    "riva_cell": "configs/protocols/riva_cell_binary.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a reproducible SRDF-Mamba2 study profile")
    parser.add_argument("--profile", default="standalone_core")
    parser.add_argument("--datasets", nargs="*", choices=sorted(CONFIGS))
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--folds", nargs="*", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--output-namespace")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profiles = yaml.safe_load(PROFILE_FILE.read_text(encoding="utf-8"))["profiles"]
    if args.profile not in profiles:
        raise KeyError(f"Unknown profile {args.profile!r}. Choices: {sorted(profiles)}")
    profile = profiles[args.profile]
    datasets = args.datasets or profile["datasets"]
    unknown = sorted(set(datasets) - set(CONFIGS))
    if unknown:
        raise KeyError(f"Unknown datasets: {unknown}")
    seeds = args.seeds or profile.get("seeds", [42])
    folds = args.folds or profile.get("folds", [0, 1, 2, 3, 4])
    epochs = args.epochs if args.epochs is not None else profile.get("epochs")
    print(f"profile={args.profile} | {profile['description']}", flush=True)

    training_grid = profile.get("training_grid") or [{}]
    for dataset in datasets:
        models = args.models
        if not models:
            models = profile.get("models_by_dataset", {}).get(dataset) or profile.get("models")
        for setting in training_grid:
            command = [
                sys.executable,
                "-u",
                "-m",
                "cervical_benchmark.benchmark",
                "--config",
                CONFIGS[dataset],
                "--seeds",
                *map(str, seeds),
                "--folds",
                *map(str, folds),
            ]
            if models:
                command.extend(["--models", *models])
            if epochs is not None:
                command.extend(["--epochs", str(epochs)])
            if args.num_workers is not None:
                command.extend(["--num-workers", str(args.num_workers)])
            if args.prefetch_factor is not None:
                command.extend(["--prefetch-factor", str(args.prefetch_factor)])
            for key, flag in (
                ("learning_rate", "--learning-rate"),
                ("weight_decay", "--weight-decay"),
                ("early_stopping_min_epochs", "--early-stopping-min-epochs"),
            ):
                if key in setting:
                    command.extend([flag, str(setting[key])])
            if profile.get("lightweight_artifacts"):
                command.append("--lightweight-artifacts")
            if profile.get("validation_only"):
                command.append("--validation-only")
            namespace = args.output_namespace or profile.get("output_namespace")
            if namespace:
                suffix = ""
                if setting:
                    suffix = "/" + "_".join(
                        f"{key}-{str(value).replace('.', 'p')}"
                        for key, value in sorted(setting.items())
                    )
                command.extend(["--output-dir", f"outputs/v2/{namespace}/{dataset}{suffix}"])
            if args.force:
                command.append("--force")
            print("command=" + " ".join(command), flush=True)
            if args.dry_run:
                continue
            completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            if completed.returncode:
                raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
