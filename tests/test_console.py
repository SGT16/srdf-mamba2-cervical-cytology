from __future__ import annotations

import sys

from cervical_benchmark import console


def test_epoch_console_includes_context_progress_and_running_best(
    tmp_path, monkeypatch
) -> None:
    output_dir = tmp_path / "outputs" / "v2" / "standalone" / "core" / "sipakmed"
    (output_dir.parent / "dataset" / "runs" / "model" / "seed" / "fold").mkdir(
        parents=True
    )
    (output_dir.parent / "dataset" / "runs" / "model" / "seed" / "fold" / "result.json").write_text(
        "{}", encoding="utf-8"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--output-dir", str(output_dir)],
    )

    console._capture_run_context(
        "dataset=SIPaKMeD (5-class original) | protocol=multiclass | "
        "model=medmamba_s | fold=1/5 (index=0) | training_seed=42 | split_seed=42"
    )
    first = console._format_epoch_message(
        "epoch=001/100 train_loss=1.0000 val_loss=0.9000 "
        "val_f1=0.7000 time=7.1s epochs_since_best=0"
    )
    second = console._format_epoch_message(
        "epoch=002/100 train_loss=0.8000 val_loss=0.8500 "
        "val_f1=0.6500 time=7.0s epochs_since_best=1"
    )

    assert first.startswith(
        "epoch=001/100 dataset=sipakmed model=medmamba_s seed=42 fold=1/5 run=2/1170"
    )
    assert "val_f1=0.7000 best_f1=0.7000" in first
    assert "val_f1=0.6500 best_f1=0.7000" in second
