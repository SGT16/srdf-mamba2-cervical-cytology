from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .reporting import read_table, save_table


MODEL_PAIRS = {
    "Mamba2": ("srdf_mamba2_a5_hier", "srdf_mamba2_a7_fast"),
}


def build_speed_comparison(
    output_dir: str | Path = "outputs/proposed_speed_comparison",
) -> pd.DataFrame:
    reference = read_table("outputs/proposed_v2/benchmark_summary.xlsx")
    fast = read_table("outputs/proposed_fast/benchmark_summary.xlsx")
    reference = reference[reference["fold"] == 0].set_index("model_name")
    fast = fast[fast["fold"] == 0].set_index("model_name")
    rows: list[dict[str, object]] = []
    for version, (reference_name, fast_name) in MODEL_PAIRS.items():
        standard = reference.loc[reference_name]
        accelerated = fast.loc[fast_name]
        rows.append(
            {
                "version": version,
                "batch_size": int(standard["training_config.batch_size"]),
                "reference_model": reference_name,
                "fast_model": fast_name,
                "reference_test_macro_f1": standard["test.f1_macro"],
                "fast_test_macro_f1": accelerated["test.f1_macro"],
                "macro_f1_delta": (
                    accelerated["test.f1_macro"] - standard["test.f1_macro"]
                ),
                "reference_seconds_per_epoch": standard["timing.seconds_per_epoch"],
                "fast_seconds_per_epoch": accelerated["timing.seconds_per_epoch"],
                "epoch_speedup": (
                    standard["timing.seconds_per_epoch"]
                    / accelerated["timing.seconds_per_epoch"]
                ),
                "reference_peak_gpu_memory_mib": standard["timing.peak_gpu_memory_mib"],
                "fast_peak_gpu_memory_mib": accelerated["timing.peak_gpu_memory_mib"],
                "reference_parameters": standard["parameters.total"],
                "fast_parameters": accelerated["parameters.total"],
            }
        )
    table = pd.DataFrame(rows)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_table(table, output / "proposed_training_speed_pilot.xlsx", index=False)
    (output / "proposed_training_speed_pilot.tex").write_text(
        table.to_latex(
            index=False,
            float_format="%.4f",
            caption="Batch-matched architectural training-speed pilot on fold 0.",
            label="tab:proposed_speed_pilot",
        ),
        encoding="utf-8",
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare batch-matched proposed speed pilots")
    parser.add_argument("--output-dir", default="outputs/proposed_speed_comparison")
    args = parser.parse_args()
    print(build_speed_comparison(args.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()
