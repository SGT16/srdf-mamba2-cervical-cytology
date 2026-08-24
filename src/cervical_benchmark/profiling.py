from __future__ import annotations

from contextlib import nullcontext

import torch
from fvcore.nn import FlopCountAnalysis
from torch import nn


def profile_complexity(
    model: nn.Module,
    image_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, object]:
    """Report reproducible FLOP counts and explicitly expose unsupported operations."""
    model.eval()
    sample = torch.zeros(1, 3, image_size, image_size, device=device)
    output: dict[str, object] = {
        "input_shape": [1, 3, image_size, image_size],
        "fma_convention": "one fused multiply-add is counted as one FLOP",
        "fvcore_flops": None,
        "fvcore_gflops": None,
        "fvcore_complete": False,
        "fvcore_unsupported_ops": {},
        "fvcore_error": None,
    }
    try:
        analysis = FlopCountAnalysis(model, sample)
        analysis.unsupported_ops_warnings(False)
        analysis.uncalled_modules_warnings(False)
        analysis.tracer_warnings("none")
        total = int(analysis.total())
        unsupported = {str(name): int(count) for name, count in analysis.unsupported_ops().items()}
        output.update(
            {
                "fvcore_flops": total,
                "fvcore_gflops": total / 1e9,
                "fvcore_complete": not unsupported,
                "fvcore_unsupported_ops": unsupported,
            }
        )
    except Exception as exc:  # custom CUDA autograd functions may not be traceable
        output["fvcore_error"] = f"{type(exc).__name__}: {exc}"

    lower_bound = _module_hook_lower_bound(model, sample, device, amp_dtype)
    output["module_hook_lower_bound_flops"] = lower_bound
    output["module_hook_lower_bound_gflops"] = lower_bound / 1e9
    output["reporting_note"] = (
        "For models with unsupported custom SSM/CUDA operators, the module-hook value is a "
        "lower bound and must not be presented as exact total FLOPs. Latency, throughput, "
        "parameters, and peak VRAM remain directly measured."
    )
    return output


def _module_hook_lower_bound(
    model: nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> int:
    counted = 0

    def linear_hook(module: nn.Linear, _inputs, output: torch.Tensor) -> None:
        nonlocal counted
        counted += output.numel() * module.in_features

    def convolution_hook(module: nn.modules.conv._ConvNd, _inputs, output: torch.Tensor) -> None:
        nonlocal counted
        kernel = 1
        for value in module.kernel_size:
            kernel *= value
        counted += output.numel() * kernel * (module.in_channels // module.groups)

    handles = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, nn.modules.conv._ConvNd):
            handles.append(module.register_forward_hook(convolution_hook))
    context = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )
    try:
        with torch.inference_mode(), context:
            model(sample)
    finally:
        for handle in handles:
            handle.remove()
    return int(counted)
