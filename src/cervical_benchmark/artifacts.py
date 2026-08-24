from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont, ImageOps


def build_predictions_frame(
    test_frame: pd.DataFrame,
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    if len(test_frame) != len(targets):
        raise ValueError("Test manifest and prediction lengths differ")
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    result = test_frame.reset_index(drop=True)[
        ["path", "source_group", "class_name", "label"]
    ].copy()
    result = result.rename(columns={"class_name": "true_label", "label": "true_index"})
    result["predicted_index"] = predictions
    result["predicted_label"] = [class_names[index] for index in predictions]
    result["confidence"] = confidences
    result["correct"] = predictions == targets
    for index, name in enumerate(class_names):
        result[f"probability_{_safe_name(name)}"] = probabilities[:, index]
    return result


def aggregate_group_predictions(
    predictions: pd.DataFrame,
    class_names: list[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Average image probabilities within a patient/source group when one label is valid."""
    label_counts = predictions.groupby("source_group")["true_index"].nunique()
    conflicting = label_counts[label_counts > 1]
    if not conflicting.empty:
        return pd.DataFrame(), {
            "eligible": False,
            "reason": (
                "Group-level classification was not computed because at least one group "
                "contains images with different reference labels."
            ),
            "groups_with_conflicting_labels": int(len(conflicting)),
            "example_conflicting_groups": conflicting.index.astype(str).tolist()[:10],
        }
    probability_columns = [
        column for column in predictions.columns if column.startswith("probability_")
    ]
    if len(probability_columns) != len(class_names):
        raise ValueError("Prediction probability columns do not match the class names")
    grouped = predictions.groupby("source_group", sort=True)
    frame = grouped[probability_columns].mean().reset_index()
    frame["image_count"] = grouped.size().to_numpy()
    frame["true_index"] = grouped["true_index"].first().to_numpy(dtype=int)
    frame["true_label"] = [class_names[index] for index in frame["true_index"]]
    probabilities = frame[probability_columns].to_numpy(dtype=float)
    frame["predicted_index"] = probabilities.argmax(axis=1)
    frame["predicted_label"] = [
        class_names[index] for index in frame["predicted_index"]
    ]
    frame["confidence"] = probabilities.max(axis=1)
    frame["correct"] = frame["true_index"] == frame["predicted_index"]
    return frame, {
        "eligible": True,
        "aggregation": "arithmetic mean of image-level class probabilities",
        "number_of_groups": int(len(frame)),
        "probability_columns": probability_columns,
    }


def save_annotated_predictions(
    predictions: pd.DataFrame,
    output_dir: str | Path,
    examples_per_group: int = 12,
) -> None:
    output_dir = Path(output_dir)
    correct_dir = output_dir / "correct"
    incorrect_dir = output_dir / "incorrect"
    correct_dir.mkdir(parents=True, exist_ok=True)
    incorrect_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[int, Path] = {}

    for correct, name in ((True, "correct"), (False, "incorrect")):
        subset = predictions[predictions["correct"] == correct].sort_values(
            "confidence", ascending=False
        )
        selected = subset.head(examples_per_group)
        for index, row in selected.iterrows():
            filename = (
                f"{index:04d}_{_safe_name(row['true_label'])}_"
                f"{Path(row['path']).stem}.jpg"
            )
            destination = (correct_dir if correct else incorrect_dir) / filename
            _annotate_image(row, destination)
            generated[index] = destination
        paths = [generated[index] for index in selected.index]
        _save_contact_sheet(paths, output_dir / f"paper_examples_{name}.jpg")


def save_saliency_examples(
    model: torch.nn.Module,
    predictions: pd.DataFrame,
    eval_transform,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    output_dir: str | Path,
    examples_per_group: int = 4,
) -> None:
    """Save model-agnostic input-gradient maps for selected correct/incorrect cases."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = pd.concat(
        [
            predictions[predictions["correct"] == state]
            .sort_values("confidence", ascending=False)
            .head(examples_per_group)
            for state in (True, False)
        ]
    )
    requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    try:
        for index, row in selected.iterrows():
            with Image.open(row["path"]) as image:
                tensor = eval_transform(image.convert("RGB")).unsqueeze(0).to(device)
            tensor.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            with torch.enable_grad(), torch.autocast(
                device_type=device.type,
                dtype=amp_dtype or torch.float32,
                enabled=amp_dtype is not None,
            ):
                logits = model(tensor)
                score = logits[0, int(row["predicted_index"])]
            score.backward()
            saliency = tensor.grad.detach().abs().amax(dim=1)[0].float().cpu().numpy()
            saliency -= saliency.min()
            saliency /= max(float(saliency.max()), 1e-8)
            base = (tensor.detach().float().cpu()[0] * std + mean).clamp(0, 1)
            base_np = base.permute(1, 2, 0).numpy()
            heatmap = colormaps["jet"](saliency)[..., :3]
            overlay = np.clip(0.55 * base_np + 0.45 * heatmap, 0, 1)
            side_by_side = np.concatenate([base_np, overlay], axis=1)
            image = Image.fromarray((side_by_side * 255).astype(np.uint8))
            canvas = Image.new("RGB", (image.width, image.height + 34), "white")
            canvas.paste(image, (0, 34))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (8, 8),
                f"True: {row['true_label']} | Pred: {row['predicted_label']} | p={row['confidence']:.3f}",
                fill=(20, 20, 20),
                font=ImageFont.load_default(size=16),
            )
            state = "correct" if bool(row["correct"]) else "incorrect"
            canvas.save(output_dir / f"{state}_{index:04d}.jpg", quality=94, subsampling=0)
    finally:
        for parameter, original in zip(model.parameters(), requires_grad, strict=True):
            parameter.requires_grad_(original)


def _annotate_image(row: pd.Series, destination: Path) -> None:
    border_color = (32, 160, 72) if bool(row["correct"]) else (210, 45, 45)
    with Image.open(row["path"]) as source:
        source = source.convert("RGB")
        source = ImageOps.contain(source, (360, 320), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (400, 420), "white")
    x = (400 - source.width) // 2
    y = 75 + (320 - source.height) // 2
    canvas.paste(source, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((2, 2, 397, 417), outline=border_color, width=8)
    font = ImageFont.load_default(size=18)
    draw.text((16, 12), f"True: {row['true_label']}", fill=(20, 20, 20), font=font)
    draw.text(
        (16, 38),
        f"Pred: {row['predicted_label']}  p={float(row['confidence']):.3f}",
        fill=border_color,
        font=font,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=92, subsampling=0)


def _save_contact_sheet(paths: list[Path], destination: Path, columns: int = 4) -> None:
    if not paths:
        return
    tile_size = (240, 252)
    rows = (len(paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_size[0], rows * tile_size[1]), "white")
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGB"), tile_size, Image.Resampling.LANCZOS)
        x = (index % columns) * tile_size[0] + (tile_size[0] - tile.width) // 2
        y = (index // columns) * tile_size[1] + (tile_size[1] - tile.height) // 2
        sheet.paste(tile, (x, y))
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, quality=94, subsampling=0)


def _safe_name(value: object) -> str:
    return str(value).lower().replace("-", "_").replace(" ", "_").replace("/", "_")
