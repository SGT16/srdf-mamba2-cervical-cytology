import pandas as pd
import pytest

from cervical_benchmark.ablation import build_augmentation_ablation


def test_build_augmentation_ablation_pairs_matching_runs(tmp_path) -> None:
    geometric_dir = tmp_path / "geometric"
    color_jitter_dir = tmp_path / "color_jitter"
    output_dir = tmp_path / "ablation"
    geometric_dir.mkdir()
    color_jitter_dir.mkdir()
    base = {
        "model_name": ["resnet50", "resnet50"],
        "family": ["cnn", "cnn"],
        "seed": [42, 42],
        "fold": [0, 1],
        "test.accuracy": [0.80, 0.82],
        "test.f1_macro": [0.78, 0.81],
        "test.roc_auc_ovr_macro": [0.90, 0.91],
        "timing.training_seconds": [10.0, 11.0],
    }
    pd.DataFrame(base).to_csv(geometric_dir / "benchmark_summary.csv", index=False)
    jitter = pd.DataFrame(base)
    jitter["test.f1_macro"] += 0.02
    jitter.to_csv(color_jitter_dir / "benchmark_summary.csv", index=False)

    summary = build_augmentation_ablation(geometric_dir, color_jitter_dir, output_dir)

    assert summary.loc[0, "paired_runs"] == 2
    assert summary.loc[0, "macro_f1_delta_mean"] == pytest.approx(0.02)
    assert (output_dir / "augmentation_ablation_paired_runs.xlsx").exists()
    assert (output_dir / "augmentation_ablation_publication_table.tex").exists()
    assert (output_dir / "augmentation_ablation_macro_f1.png").exists()
