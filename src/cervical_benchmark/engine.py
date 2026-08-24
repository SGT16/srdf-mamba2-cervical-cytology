from __future__ import annotations

import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .console import console_line
from .metrics import classification_metrics


def _autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def optimizer_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        special = bool(getattr(parameter, "_no_weight_decay", False))
        if parameter.ndim < 2 or name.endswith("bias") or special:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def make_cosine_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler | None,
    grad_clip: float,
    gradient_accumulation_steps: int = 1,
) -> dict[str, float]:
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least one")
    model.train()
    loss_sum = 0.0
    correct = 0
    sample_count = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    number_of_batches = len(loader)
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        group_start = ((batch_index - 1) // gradient_accumulation_steps) * gradient_accumulation_steps
        group_size = min(gradient_accumulation_steps, number_of_batches - group_start)
        with _autocast_context(device, amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
            backward_loss = loss / group_size
        if scaler is not None:
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()
        update_due = (
            batch_index % gradient_accumulation_steps == 0 or batch_index == number_of_batches
        )
        if update_due:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        batch_size = targets.size(0)
        sample_count += batch_size
        loss_sum += float(loss.detach()) * batch_size
        correct += int((logits.argmax(dim=1) == targets).sum())
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return {
        "loss": loss_sum / sample_count,
        "accuracy": correct / sample_count,
        "seconds": seconds,
        "images_per_second": sample_count / seconds,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    targets_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with _autocast_context(device, amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
        probabilities = logits.float().softmax(dim=1)
        batch_size = targets.size(0)
        sample_count += batch_size
        loss_sum += float(loss) * batch_size
        targets_all.append(targets.cpu().numpy())
        probabilities_all.append(probabilities.cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    targets_np = np.concatenate(targets_all)
    probabilities_np = np.concatenate(probabilities_all)
    basic = {
        "loss": loss_sum / sample_count,
        "accuracy": float((probabilities_np.argmax(1) == targets_np).mean()),
        "seconds": seconds,
        "images_per_second": sample_count / seconds,
    }
    return basic, targets_np, probabilities_np


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_epochs: int,
    label_smoothing: float,
    grad_clip: float,
    early_stopping_patience: int,
    early_stopping_min_epochs: int,
    checkpoint_path: Path,
    gradient_accumulation_steps: int = 1,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, weight_decay), lr=learning_rate, betas=(0.9, 0.999)
    )
    scheduler = make_cosine_scheduler(optimizer, epochs, warmup_epochs)
    scaler = (
        torch.amp.GradScaler("cuda")
        if device.type == "cuda" and amp_dtype == torch.float16
        else None
    )
    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    total_started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_values = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            amp_dtype,
            scaler,
            grad_clip,
            gradient_accumulation_steps,
        )
        val_basic, targets, probabilities = evaluate(
            model, val_loader, criterion, device, amp_dtype
        )
        val_metrics = classification_metrics(
            targets,
            probabilities,
            [str(index) for index in range(probabilities.shape[1])],
        )
        row = {
            "epoch": float(epoch),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{f"train_{key}": value for key, value in train_values.items()},
            "val_loss": val_basic["loss"],
            "val_accuracy": val_basic["accuracy"],
            "val_f1_macro": float(val_metrics["f1_macro"]),
            "val_seconds": val_basic["seconds"],
        }
        current_f1 = float(val_metrics["f1_macro"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_epoch = epoch
            stale_epochs = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stale_epochs += 1
        row["epochs_since_best"] = float(stale_epochs)
        history.append(row)
        scheduler.step()
        console_line(
            f"epoch={epoch:03d}/{epochs} train_loss={train_values['loss']:.4f} "
            f"val_loss={val_basic['loss']:.4f} val_f1={current_f1:.4f} "
            f"time={train_values['seconds']:.1f}s epochs_since_best={stale_epochs}"
        )
        if (
            early_stopping_patience > 0
            and epoch >= early_stopping_min_epochs
            and stale_epochs >= early_stopping_patience
        ):
            break

    total_seconds = time.perf_counter() - total_started
    return history, {
        "best_epoch": float(best_epoch),
        "best_val_f1_macro": best_f1,
        "epochs_completed": float(len(history)),
        "training_seconds": total_seconds,
        "seconds_per_epoch": total_seconds / len(history),
    }


@torch.inference_mode()
def inference_benchmark(
    model: nn.Module,
    image_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int = 1,
    warmup: int = 10,
    iterations: int = 50,
) -> dict[str, float]:
    model.eval()
    images = torch.randn(batch_size, 3, image_size, image_size, device=device)
    for _ in range(warmup):
        with _autocast_context(device, amp_dtype):
            model(images)
    timings: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with _autocast_context(device, amp_dtype):
            model(images)
        end.record()
        end.synchronize()
        timings.append(float(start.elapsed_time(end)))
    torch.cuda.synchronize()
    values = np.asarray(timings)
    mean = float(values.mean())
    return {
        "batch_size": float(batch_size),
        "iterations": float(iterations),
        "warmup_iterations": float(warmup),
        "latency_mean_ms": mean,
        "latency_std_ms": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "latency_median_ms": float(np.median(values)),
        "latency_p95_ms": float(np.quantile(values, 0.95)),
        "throughput_images_per_second": batch_size * 1000.0 / mean,
    }


def inference_latency_ms(*args, **kwargs) -> float:
    """Backward-compatible shorthand for mean latency."""
    return inference_benchmark(*args, **kwargs)["latency_mean_ms"]
