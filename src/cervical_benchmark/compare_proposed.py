from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .reporting import read_table, save_table


MODEL_PAIRS = {
    "Mamba2": ("srdf_mamba2_a5_hier", "srdf_mamba2_a7_fast"),
}
MAMBA_CATEGORIES = {
    "medmamba_s": "Published visual Mamba baseline",
    "mambavision_tiny": "Published visual Mamba baseline",
    "vmamba_tiny": "Published visual Mamba baseline",
    "vision_mamba2_tiny": "Default Mamba SISO baseline",
    "vision_mamba2_small": "Default Mamba SISO baseline",
    "srdf_mamba2_a5_hier": "Full-width hierarchical proposed model",
    "srdf_mamba2_a7_fast": "Compact fast proposed model",
}


def build_comparison(
    baseline_dir: str | Path = "outputs/publication",
    optimized_dir: str | Path = "outputs/proposed_v2",
    default_dir: str | Path = "outputs/default_mamba",
) -> pd.DataFrame:
    baseline = read_table(Path(baseline_dir) / "benchmark_aggregate.xlsx").set_index("model_name")
    optimized = read_table(Path(optimized_dir) / "benchmark_aggregate.xlsx").set_index("model_name")
    rows: list[dict[str, object]] = []
    for version, (baseline_name, optimized_name) in MODEL_PAIRS.items():
        old = baseline.loc[baseline_name]
        new = optimized.loc[optimized_name]
        rows.append(
            {
                "version": version,
                "baseline_model": baseline_name,
                "optimized_model": optimized_name,
                "baseline_macro_f1": old["test.f1_macro.mean"],
                "optimized_macro_f1": new["test.f1_macro.mean"],
                "macro_f1_delta": new["test.f1_macro.mean"] - old["test.f1_macro.mean"],
                "baseline_seconds_per_epoch": old["timing.seconds_per_epoch.mean"],
                "optimized_seconds_per_epoch": new["timing.seconds_per_epoch.mean"],
                "epoch_speedup": (
                    old["timing.seconds_per_epoch.mean"]
                    / new["timing.seconds_per_epoch.mean"]
                ),
                "baseline_latency_ms": old["timing.batch1_latency_ms.mean"],
                "optimized_latency_ms": new["timing.batch1_latency_ms.mean"],
                "baseline_peak_gpu_memory_mib": old["timing.peak_gpu_memory_mib.mean"],
                "optimized_peak_gpu_memory_mib": new["timing.peak_gpu_memory_mib.mean"],
                "baseline_parameters": old["parameters.total.mean"],
                "optimized_parameters": new["parameters.total.mean"],
            }
        )
    comparison = pd.DataFrame(rows)
    output_dir = Path(optimized_dir)
    save_table(comparison, output_dir / "baseline_vs_v2.xlsx", index=False)
    (output_dir / "baseline_vs_v2.tex").write_text(
        comparison.to_latex(
            index=False,
            float_format="%.4f",
            caption="Original and optimized multi-directional Mamba comparison.",
            label="tab:proposed_v2_comparison",
        ),
        encoding="utf-8",
    )
    build_mamba_family_table(baseline_dir, optimized_dir, default_dir)
    return comparison


def build_mamba_family_table(
    baseline_dir: str | Path = "outputs/publication",
    optimized_dir: str | Path = "outputs/proposed_v2",
    default_dir: str | Path = "outputs/default_mamba",
) -> pd.DataFrame:
    baseline_runs = read_table(Path(baseline_dir) / "benchmark_summary.xlsx")
    optimized_runs = read_table(Path(optimized_dir) / "benchmark_summary.xlsx")
    run_frames = [baseline_runs, optimized_runs]
    default_summary = Path(default_dir) / "benchmark_summary.xlsx"
    if default_summary.exists() or default_summary.with_suffix(".csv").exists():
        run_frames.append(read_table(default_summary))
    runs = pd.concat(run_frames, ignore_index=True)
    runs = runs[runs["model_name"].isin(MAMBA_CATEGORIES)].copy()
    rows: list[dict[str, object]] = []
    for model_name, group in runs.groupby("model_name", sort=False):
        rows.append(
            {
                "model": model_name,
                "category": MAMBA_CATEGORIES[model_name],
                "pretrained": bool(group["pretrained"].iloc[0]),
                "batch_size": int(group["training_config.batch_size"].iloc[0]),
                "runs": len(group),
                "macro_f1_mean": group["test.f1_macro"].mean(),
                "macro_f1_std": group["test.f1_macro"].std(),
                "accuracy_mean": group["test.accuracy"].mean(),
                "macro_auc_mean": group["test.roc_auc_ovr_macro"].mean(),
                "seconds_per_epoch_mean": group["timing.seconds_per_epoch"].mean(),
                "batch1_latency_ms_mean": group["timing.batch1_latency_ms"].mean(),
                "inference_images_per_second_mean": group[
                    "timing.inference.throughput_images_per_second"
                ].mean(),
                "parameters_millions": group["parameters.total"].mean() / 1e6,
                "peak_gpu_memory_mib_mean": group["timing.peak_gpu_memory_mib"].mean(),
            }
        )
    table = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False)
    output_dir = Path(optimized_dir)
    save_table(table, output_dir / "mamba_family_comparison.xlsx", index=False)
    (output_dir / "mamba_family_comparison.tex").write_text(
        table.to_latex(
            index=False,
            float_format="%.4f",
            caption="Published Mamba baselines and proposed SIPaKMeD variants.",
            label="tab:mamba_family_comparison",
        ),
        encoding="utf-8",
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare original and optimized proposed models")
    parser.add_argument("--baseline-dir", default="outputs/publication")
    parser.add_argument("--optimized-dir", default="outputs/proposed_v2")
    parser.add_argument("--default-dir", default="outputs/default_mamba")
    args = parser.parse_args()
    print(
        build_comparison(args.baseline_dir, args.optimized_dir, args.default_dir).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
