from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import pandas as pd
import torch


TOKENIZATION = {
    "vgg16": "convolutional stem; no explicit token patches",
    "resnet50": "7x7 stride-2 convolutional stem; no explicit token patches",
    "densenet121": "7x7 stride-2 convolutional stem; no explicit token patches",
    "efficientnet_b0": "3x3 stride-2 convolutional stem; no explicit token patches",
    "convnext_tiny": "4x4 stride-4 convolutional patchify stem",
    "vit_base_patch16_224": "non-overlapping 16x16 patches (14x14 = 196 tokens)",
    "deit_small_patch16_224": "non-overlapping 16x16 patches (14x14 = 196 tokens)",
    "swin_tiny_patch4_window7_224": "non-overlapping 4x4 patches with 7x7 shifted windows",
    "pvt_v2_b2": "overlapping 7x7 stride-4 patch embedding followed by pyramid stages",
    "maxvit_tiny_tf_224": "convolutional stem followed by multi-axis attention blocks",
    "poolformer_s24": "7x7 stride-4 patch embedding followed by hierarchical pooling mixers",
    "convformer_s18": "hierarchical convolutional patch embedding/token mixers",
    "caformer_s18": "hierarchical convolution-attention patch embedding/token mixers",
    "medmamba_s": "official 4x4 MedMamba patch embedding and SS-Conv-SSM stages",
    "mambavision_tiny": "official convolutional downsampling stem and hybrid stages",
    "vmamba_tiny": "official 4x4 VMamba patch embedding and 2-D selective-scan stages",
    "vision_mamba2_tiny": "non-overlapping 16x16 patches; alternating forward/reverse SISO scans",
    "vision_mamba2_small": "non-overlapping 16x16 patches; alternating forward/reverse SISO scans",
    "srdf_mamba2_a0_routes": "LR/RL/TB/BT route control without an SSM mixer; inverse alignment and mean aggregation",
    "srdf_mamba2_a1_mean": "VMamba-inspired LR/RL/TB/BT routes; shared Mamba2 SISO; mean fusion",
    "srdf_mamba2_a2_diremb": "A1 plus learned direction embeddings; Mamba2 SISO",
    "srdf_mamba2_a3_gate": "A2 plus token-wise direction gate; Mamba2 SISO",
    "srdf_mamba2_a4_local": "A3 plus depthwise 3x3 local mixer; Mamba2 SISO",
    "srdf_mamba2_a5_hier": "A4 plus 28x28-to-14x14 full-width hierarchy; Mamba2 SISO",
    "srdf_mamba2_a6_compact": "A5 plus quarter-width routes; Mamba2 SISO",
    "srdf_mamba2_a7_fast": "A6 with stage depths reduced to 1+6; Mamba2 SISO",
    "srdf_mamba2_b1_single_route": "fixed A5 hierarchy; LR route only; shared Mamba2 SISO",
    "srdf_mamba2_b2_independent_mixers": "fixed A5 hierarchy; four routes with four independent Mamba2 SISO mixers",
    "srdf_mamba2_b3_mean_fusion": "fixed A5 hierarchy; four shared routes with arithmetic-mean fusion",
    "srdf_mamba2_b4_no_local_mixer": "fixed A5 hierarchy; four shared gated routes without the depthwise 3x3 local mixer",
    "srdf_mamba2_b5_no_direction_embeddings": "fixed A5 hierarchy; four shared gated routes without learned route embeddings; route-specific fusion bias retained",
}


def collect_hardware_info(device: torch.device) -> dict[str, object]:
    properties = torch.cuda.get_device_properties(device)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unavailable"
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError):
        total_ram = 0
    return {
        "gpu": properties.name,
        "gpu_compute_capability": f"{properties.major}.{properties.minor}",
        "gpu_total_memory_mib": properties.total_memory / (1024**2),
        "nvidia_driver": driver,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "system_ram_gib": total_ram / (1024**3) if total_ram else None,
        "platform": platform.platform(),
    }


def save_evaluation_protocol(
    result: dict[str, object],
    split_frame: pd.DataFrame,
    data_root: str | Path,
    run_dir: str | Path,
) -> None:
    run_dir = Path(run_dir)
    class_counts = (
        split_frame.groupby(["split", "class_name"]).size().unstack(fill_value=0)
    )
    group_counts = split_frame.groupby("split")["source_group"].nunique()
    image_size = int(result["data_config"]["image_size"])
    dataset_metadata = result.get("dataset", {})
    dataset_name = str(
        dataset_metadata.get("name")
        or result["data_config"].get("name")
        or result["data_config"].get("dataset")
        or "cervical cytology dataset"
    )
    num_classes = int(dataset_metadata.get("num_classes") or split_frame["label"].nunique())
    augmentation_policy = str(result["data_config"].get("augmentation_policy", "geometric"))
    training_preprocessing = [
        f"RandomResizedCrop({image_size}, scale=(0.80, 1.00), bicubic)",
        "RandomHorizontalFlip(p=0.5)",
        "RandomVerticalFlip(p=0.5)",
        "RandomRotation(180 degrees, bilinear)",
    ]
    if augmentation_policy == "geometric_color_jitter":
        training_preprocessing.append(
            "ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)"
        )
    else:
        training_preprocessing.append("No color/intensity augmentation is applied")
    training_preprocessing.append(
        "ImageNet normalization mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)"
    )
    protocol = {
        "dataset": {
            "name": dataset_name,
            "task": f"{num_classes}-class cervical cytology image classification",
            "input_modality": "RGB bright-field Pap-smear microscopy",
            "spectral_bands_removed": "not applicable; dataset is RGB and no channel is removed",
            "dataset_level_cell_extraction": (
                result["data_config"].get(
                    "cell_extraction_note",
                    "dataset-provided labelled image files are used as model inputs; no spectral "
                    "channel is removed by this benchmark pipeline",
                )
            ),
            "total_labelled_cells": int(len(split_frame)),
            "total_source_clusters": int(split_frame["source_group"].nunique()),
            "number_of_classes": num_classes,
            "class_names": dataset_metadata.get(
                "class_names",
                split_frame[["label", "class_name"]]
                .drop_duplicates()
                .sort_values("label")["class_name"]
                .tolist(),
            ),
            "manifest_sha256": _manifest_fingerprint(split_frame, data_root),
            "manifest_hash_scope": "relative path and file size; not a byte-level content hash",
        },
        "preprocessing": {
            "decode": "Pillow BMP decode followed by RGB conversion",
            "augmentation_policy": augmentation_policy,
            "train": training_preprocessing,
            "validation_test": [
                f"Resize({int(image_size / 0.875)}, bicubic)",
                f"CenterCrop({image_size})",
                "ImageNet normalization mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)",
            ],
            "model_tokenization": TOKENIZATION.get(
                str(result["model_name"]), "architecture-defined; see model implementation"
            ),
        },
        "split_and_validation": {
            "strategy": result["data_config"].get("split_strategy", "holdout"),
            "group_level": result["data_config"].get("group_level", "source_group"),
            "group_key": result["data_config"].get(
                "group_description",
                result["data_config"].get("group_strategy", "image/path-based source group"),
            ),
            "leakage_control": "a source cluster is restricted to exactly one split per run",
            "training_seed": result.get("training_seed", result["seed"]),
            "split_seed": result.get("split_seed", result["seed"]),
            "fold": result.get("fold"),
            "number_of_folds": result["data_config"].get("num_folds"),
            "validation_model_selection": "checkpoint with highest validation macro-F1",
            "test_policy": "held-out test evaluated only after model selection",
            "labelled_samples_per_class_and_split": class_counts.to_dict("index"),
            "source_clusters_per_split": {key: int(value) for key, value in group_counts.items()},
            "group_leakage_audit": result.get("group_leakage_audit", {}),
        },
        "training": result["training_config"],
        "model": {
            "name": result["model_name"],
            "family": result["family"],
            "implementation": result["implementation"],
            "pretrained": result["pretrained"],
            "parameters": result["parameters"],
        },
        "efficiency": {
            "complexity": result["complexity"],
            "timing": result["timing"],
        },
        "hardware": result["hardware"],
        "software": result["versions"],
    }
    with (run_dir / "evaluation_protocol.json").open("w", encoding="utf-8") as handle:
        json.dump(protocol, handle, indent=2, ensure_ascii=False)
    (run_dir / "evaluation_protocol.md").write_text(
        _protocol_markdown(protocol, class_counts, group_counts), encoding="utf-8"
    )


def _manifest_fingerprint(frame: pd.DataFrame, data_root: str | Path) -> str:
    root = Path(data_root).resolve()
    digest = hashlib.sha256()
    for path_text in sorted(frame["path"].astype(str)):
        path = Path(path_text)
        try:
            relative = path.resolve().relative_to(root)
        except ValueError:
            relative = path.name
        digest.update(f"{relative.as_posix()}|{path.stat().st_size}\n".encode())
    return digest.hexdigest()


def _protocol_markdown(
    protocol: dict[str, object], class_counts: pd.DataFrame, group_counts: pd.Series
) -> str:
    dataset = protocol["dataset"]
    split = protocol["split_and_validation"]
    model = protocol["model"]
    efficiency = protocol["efficiency"]
    complexity = efficiency["complexity"]
    timing = efficiency["timing"]
    hardware = protocol["hardware"]
    training_lines = "\n".join(
        f"- `{key}`: {value}" for key, value in protocol["training"].items()
    )
    unsupported = complexity.get("fvcore_unsupported_ops") or {}
    unsupported_text = ", ".join(f"{key}×{value}" for key, value in unsupported.items()) or "none"
    input_shape = complexity.get("input_shape", "not measured in lightweight pilot")
    fma_convention = complexity.get("fma_convention", "not measured in lightweight pilot")
    flop_note = complexity.get(
        "reporting_note", "FLOP profiling was disabled for this lightweight pilot run."
    )
    return f"""# Evaluation protocol — {model['name']}

## Dataset and preprocessing

- Dataset: {dataset['name']} ({dataset['total_labelled_cells']} labelled images,
  {dataset['total_source_clusters']} source groups, {dataset['number_of_classes']} classes).
- Modality: {dataset['input_modality']}.
- Removed spectral bands: **{dataset['spectral_bands_removed']}**.
- Cell/patch extraction: {dataset['dataset_level_cell_extraction']}.
- Model tokenization: {protocol['preprocessing']['model_tokenization']}.
- Training preprocessing: {'; '.join(protocol['preprocessing']['train'])}.
- Validation/test preprocessing: {'; '.join(protocol['preprocessing']['validation_test'])}.
- Dataset manifest SHA-256: `{dataset['manifest_sha256']}` ({dataset['manifest_hash_scope']}).

## Split construction and labelled samples

- Strategy: `{split['strategy']}`; split seed={split['split_seed']};
  training seed={split['training_seed']}; fold={split['fold']}.
- Grouping: {split['group_key']}.
- Grouping level: `{split['group_level']}`.
- Leakage control: {split['leakage_control']}.
- Model selection: {split['validation_model_selection']}.
- Test policy: {split['test_policy']}.

{class_counts.to_markdown()}

Source clusters per split: {', '.join(f'{key}={int(value)}' for key, value in group_counts.items())}.

## Hyperparameters

{training_lines}

## Hardware and software

- GPU: {hardware['gpu']} ({hardware['gpu_total_memory_mib']:.0f} MiB,
  compute capability {hardware['gpu_compute_capability']}).
- Driver/CUDA/cuDNN: {hardware['nvidia_driver']} / {hardware['cuda_runtime']} /
  {hardware['cudnn_version']}.
- CPU/RAM: {hardware['cpu']}, {hardware['logical_cpu_count']} logical CPUs,
  {hardware['system_ram_gib']:.1f} GiB RAM.
- Platform: {hardware['platform']}.

## Complexity and measured efficiency

- Parameters: {model['parameters']['total']:,} total;
  {model['parameters']['trainable']:,} trainable.
- fvcore FLOPs: {complexity.get('fvcore_gflops')} GFLOPs for input
  {input_shape}; complete={complexity.get('fvcore_complete')}.
- Unsupported FLOP operators: {unsupported_text}.
- Module-hook lower bound: {complexity.get('module_hook_lower_bound_gflops')} GFLOPs.
- FLOP convention: {fma_convention}.
- Training: {timing['training_seconds']:.3f} s total,
  {timing['seconds_per_epoch']:.3f} s/epoch.
- Batch-1 inference latency: {timing['inference']['latency_mean_ms']:.3f} ±
  {timing['inference']['latency_std_ms']:.3f} ms; median
  {timing['inference']['latency_median_ms']:.3f} ms; p95
  {timing['inference']['latency_p95_ms']:.3f} ms.
- Batch-1 throughput: {timing['inference']['throughput_images_per_second']:.3f} images/s.
- Peak allocated GPU memory during training/evaluation: {timing['peak_gpu_memory_mib']:.1f} MiB.

**FLOP caveat:** {flop_note}
"""
