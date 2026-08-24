from pathlib import Path

import torch
from torch import nn

from cervical_benchmark import train as train_module


def test_flop_profile_is_reused_from_dataset_model_cache(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = 0

    def fake_profile(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return {"fvcore_gflops": 1.25}

    monkeypatch.setattr(train_module, "profile_complexity", fake_profile)
    arguments = {
        "model_name": "test_model",
        "num_classes": 5,
        "image_size": 224,
        "device": torch.device("cpu"),
        "amp_dtype": None,
        "output_dir": tmp_path,
        "artifact_config": {
            "profile_flops": True,
            "cache_profile_flops": True,
        },
    }

    first = train_module._complexity_with_cache(nn.Identity(), **arguments)
    second = train_module._complexity_with_cache(nn.Identity(), **arguments)

    assert first == second == {"fvcore_gflops": 1.25}
    assert calls == 1


def test_lightweight_cleanup_only_removes_heavy_artifact_directories(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "model" / "seed_42" / "fold_0"
    test_images = run_dir / "test_images"
    saliency = run_dir / "saliency_examples"
    test_images.mkdir(parents=True)
    saliency.mkdir()
    (test_images / "example.jpg").write_bytes(b"image")
    (saliency / "example.jpg").write_bytes(b"image")
    result = run_dir / "result.json"
    result.write_text("{}", encoding="utf-8")

    train_module._remove_stale_heavy_artifacts(run_dir)

    assert not test_images.exists()
    assert not saliency.exists()
    assert result.exists()
