from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from sklearn.model_selection import StratifiedGroupKFold


CLASS_DIRS = {
    "im_Dyskeratotic": "Dyskeratotic",
    "im_Koilocytotic": "Koilocytotic",
    "im_Metaplastic": "Metaplastic",
    "im_Parabasal": "Parabasal",
    "im_Superficial-Intermediate": "Superficial-Intermediate",
}
CLASS_NAMES = list(CLASS_DIRS.values())
EXPECTED_CROPPED_COUNTS = {
    "Dyskeratotic": 813,
    "Koilocytotic": 825,
    "Metaplastic": 793,
    "Parabasal": 787,
    "Superficial-Intermediate": 831,
}
AUGMENTATION_POLICIES = {"geometric", "geometric_color_jitter"}
IMAGE_EXTENSIONS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
SPLIT_DIR_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}


def source_group_from_name(path: Path) -> str:
    """Map e.g. 001_04.bmp to its source cluster (class/001)."""
    match = re.match(r"^(\d+)_\d+$", path.stem)
    if not match:
        raise ValueError(f"Unexpected SIPaKMeD cropped-cell filename: {path.name}")
    return f"{path.parent.parent.name}/{match.group(1)}"


def discover_samples(
    data_root: str | Path,
    require_complete: bool = True,
    dataset: str = "sipakmed",
    manifest: str | dict[str, object] | None = None,
    class_map: dict[str, str] | None = None,
    class_order: list[str] | None = None,
    image_extensions: list[str] | tuple[str, ...] | None = None,
    group_strategy: str = "image",
    group_regex: str | None = None,
    ignore_dirs: list[str] | tuple[str, ...] | None = None,
    expected_counts: dict[str, int] | None = None,
    allow_missing_files: bool = False,
) -> pd.DataFrame:
    dataset_key = dataset.lower().replace("-", "_").replace(" ", "_")
    if dataset_key == "sipakmed" and manifest is None:
        frame = discover_sipakmed_samples(data_root, require_complete=require_complete)
        if class_map or class_order:
            frame = _remap_sample_classes(frame, class_map=class_map, class_order=class_order)
        return frame
    if manifest is not None:
        frame = _discover_manifest_samples(
            data_root,
            manifest=manifest,
            class_map=class_map,
            class_order=class_order,
            group_strategy=group_strategy,
            group_regex=group_regex,
            allow_missing_files=allow_missing_files,
        )
    else:
        frame = _discover_image_folder_samples(
            data_root,
            class_map=class_map,
            class_order=class_order,
            image_extensions=image_extensions or IMAGE_EXTENSIONS,
            group_strategy=group_strategy,
            group_regex=group_regex,
            ignore_dirs=ignore_dirs,
        )
    return _finalize_and_validate_samples(
        frame,
        require_complete=require_complete,
        expected_counts=expected_counts,
        data_root=data_root,
    )


def discover_samples_from_config(
    data_config: dict[str, object],
    require_complete: bool | None = None,
) -> pd.DataFrame:
    if data_config.get("require_verified_grouping") and not data_config.get(
        "grouping_verified", False
    ):
        raise RuntimeError(
            "This dataset is blocked because patient/source grouping has not been verified. "
            "Create a manifest with the official patient/source identifier, set its "
            "group_column, document the mapping, and then set data.grouping_verified=true."
        )
    dataset = str(data_config.get("dataset", "sipakmed"))
    if require_complete is None:
        require_complete = bool(data_config.get("require_complete", dataset == "sipakmed"))
    frame = discover_samples(
        data_config["root"],
        require_complete=require_complete,
        dataset=dataset,
        manifest=data_config.get("manifest"),
        class_map=data_config.get("class_map"),
        class_order=data_config.get("class_order"),
        image_extensions=data_config.get("image_extensions"),
        group_strategy=str(data_config.get("group_strategy", "image")),
        group_regex=data_config.get("group_regex"),
        ignore_dirs=data_config.get("ignore_dirs"),
        expected_counts=data_config.get("expected_counts"),
        allow_missing_files=bool(data_config.get("allow_missing_files", False)),
    )
    for key, actual in (
        ("expected_num_samples", len(frame)),
        ("expected_num_groups", frame["source_group"].nunique()),
    ):
        expected = data_config.get(key)
        if expected is not None and int(expected) != int(actual):
            raise RuntimeError(
                f"Dataset completeness check failed for {key}: "
                f"expected {int(expected)}, found {int(actual)}."
            )
    return frame


def discover_sipakmed_samples(data_root: str | Path, require_complete: bool = True) -> pd.DataFrame:
    data_root = Path(data_root).resolve()
    rows: list[dict[str, object]] = []
    for label, (directory, class_name) in enumerate(CLASS_DIRS.items()):
        cropped = data_root / directory / "CROPPED"
        if not cropped.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cropped}")
        paths = sorted(cropped.glob("*.bmp"))
        for path in paths:
            rows.append(
                {
                    "path": str(path),
                    "class_name": class_name,
                    "label": label,
                    "source_group": source_group_from_name(path),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No cropped .bmp files found under {data_root}")
    return _finalize_and_validate_samples(
        frame,
        require_complete=require_complete,
        expected_counts=EXPECTED_CROPPED_COUNTS,
        data_root=data_root,
    )


def _discover_image_folder_samples(
    data_root: str | Path,
    class_map: dict[str, str] | None,
    class_order: list[str] | None,
    image_extensions: list[str] | tuple[str, ...],
    group_strategy: str,
    group_regex: str | None,
    ignore_dirs: list[str] | tuple[str, ...] | None,
) -> pd.DataFrame:
    data_root = Path(data_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: {data_root}. Put the dataset there or update data.root."
        )
    extensions = tuple(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in image_extensions)
    ignored = {name.lower() for name in (ignore_dirs or [])} | {"__macosx"}
    class_roots = _find_class_roots(data_root, extensions, ignored)
    if not class_roots:
        raise RuntimeError(
            f"No class folders with images were found under {data_root}. "
            "Use an image-folder layout (root/class_name/images) or configure data.manifest."
        )
    raw_class_names = sorted({raw for raw, _ in class_roots})
    mapped_names = [_map_class_name(name, class_map) for name in raw_class_names]
    class_names = _ordered_class_names(mapped_names, class_order)
    label_by_class = {name: index for index, name in enumerate(class_names)}
    rows: list[dict[str, object]] = []
    seen_paths: set[Path] = set()
    for raw_class_name, class_root in class_roots:
        class_name = _map_class_name(raw_class_name, class_map)
        if class_name not in label_by_class:
            continue
        for path in _iter_images(class_root, extensions, ignored):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            rows.append(
                {
                    "path": str(resolved),
                    "class_name": class_name,
                    "label": label_by_class[class_name],
                    "source_group": _source_group(
                        resolved,
                        data_root,
                        class_name,
                        group_strategy=group_strategy,
                        group_regex=group_regex,
                    ),
                }
            )
    return pd.DataFrame(rows)


def _discover_manifest_samples(
    data_root: str | Path,
    manifest: str | dict[str, object],
    class_map: dict[str, str] | None,
    class_order: list[str] | None,
    group_strategy: str,
    group_regex: str | None,
    allow_missing_files: bool,
) -> pd.DataFrame:
    data_root = Path(data_root).resolve()
    options = {"file": manifest} if isinstance(manifest, str) else dict(manifest)
    manifest_file = Path(str(options.get("file", "")))
    if not manifest_file.is_absolute():
        manifest_file = data_root / manifest_file
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")
    if manifest_file.suffix.lower() in {".xlsx", ".xls"}:
        manifest_frame = pd.read_excel(manifest_file)
    else:
        manifest_frame = pd.read_csv(manifest_file)
    path_column = str(options.get("path_column") or _first_existing_column(
        manifest_frame, ["path", "image_path", "filepath", "file_path", "filename", "file", "image"]
    ))
    class_column = str(options.get("class_column") or _first_existing_column(
        manifest_frame, ["class_name", "class", "label", "category", "diagnosis", "cell_type"]
    ))
    for role, column in (("path", path_column), ("class", class_column)):
        if column not in manifest_frame:
            raise ValueError(
                f"Configured manifest {role} column {column!r} is missing; "
                f"available columns: {list(manifest_frame.columns)}"
            )
    group_column = options.get("group_column")
    if group_column:
        group_column = str(group_column)
        if group_column not in manifest_frame:
            raise ValueError(
                f"Configured manifest group column {group_column!r} is missing; "
                "group-aware datasets never fall back to image-level grouping."
            )
        group_text = manifest_frame[group_column].astype("string").str.strip()
        invalid_group = manifest_frame[group_column].isna() | group_text.str.lower().isin(
            {"", "nan", "none", "null", "na", "n/a"}
        )
        if invalid_group.any():
            examples = manifest_frame.index[invalid_group].tolist()[:10]
            raise ValueError(
                f"Manifest group column {group_column!r} contains "
                f"{int(invalid_group.sum())} blank/invalid values; row indices: {examples}"
            )
        path_keys = (
            manifest_frame[path_column]
            .astype("string")
            .str.strip()
            .str.replace("\\", "/", regex=False)
            .str.lower()
        )
        group_counts = pd.DataFrame(
            {"path_key": path_keys, "source_group": group_text}
        ).groupby("path_key")["source_group"].nunique()
        conflicting = group_counts[group_counts > 1]
        if not conflicting.empty:
            raise ValueError(
                "The same manifest image is assigned to multiple source groups: "
                f"{conflicting.index.tolist()[:10]}"
            )
    raw_class_names = [_map_class_name(str(value), class_map) for value in manifest_frame[class_column].dropna().unique()]
    class_names = _ordered_class_names(raw_class_names, class_order)
    label_by_class = {name: index for index, name in enumerate(class_names)}
    filename_cache: dict[str, Path | None] = {}
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for _, row in manifest_frame.iterrows():
        if pd.isna(row[path_column]) or pd.isna(row[class_column]):
            continue
        path = _resolve_manifest_path(str(row[path_column]), data_root, filename_cache)
        if path is None:
            missing.append(str(row[path_column]))
            if allow_missing_files:
                continue
            continue
        class_name = _map_class_name(str(row[class_column]), class_map)
        if class_name not in label_by_class:
            continue
        source_group = None
        if group_column:
            # A manifest group denotes a source image or patient and must remain
            # independent of any derived/remapped class label.
            source_group = str(row[group_column]).strip()
        if source_group is None:
            source_group = _source_group(
                path,
                data_root,
                class_name,
                group_strategy=group_strategy,
                group_regex=group_regex,
            )
        rows.append(
            {
                "path": str(path),
                "class_name": class_name,
                "label": label_by_class[class_name],
                "source_group": str(source_group),
            }
        )
    if missing and not allow_missing_files:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} manifest image files were not found under {data_root}. "
            f"First missing entries: {preview}"
        )
    return pd.DataFrame(rows)


def _find_class_roots(
    data_root: Path,
    extensions: tuple[str, ...],
    ignored: set[str],
) -> list[tuple[str, Path]]:
    direct_dirs = [path for path in sorted(data_root.iterdir()) if path.is_dir() and path.name.lower() not in ignored]
    split_dirs = [path for path in direct_dirs if path.name.lower() in SPLIT_DIR_NAMES]
    class_roots: list[tuple[str, Path]] = []
    if split_dirs:
        for split_dir in split_dirs:
            for class_dir in sorted(split_dir.iterdir()):
                if class_dir.is_dir() and class_dir.name.lower() not in ignored and any(_iter_images(class_dir, extensions, ignored)):
                    class_roots.append((class_dir.name, class_dir))
    if class_roots:
        return class_roots
    for class_dir in direct_dirs:
        if any(_iter_images(class_dir, extensions, ignored)):
            class_roots.append((class_dir.name, class_dir))
    return class_roots


def _iter_images(root: Path, extensions: tuple[str, ...], ignored: set[str]):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part.lower() in ignored or part.startswith(".") for part in path.parts):
            continue
        if path.suffix.lower() in extensions:
            yield path


def _map_class_name(raw_name: str, class_map: dict[str, str] | None) -> str:
    cleaned = raw_name.strip()
    if class_map and cleaned in class_map:
        return str(class_map[cleaned])
    return cleaned


def _remap_sample_classes(
    frame: pd.DataFrame,
    class_map: dict[str, str] | None,
    class_order: list[str] | None,
) -> pd.DataFrame:
    frame = frame.copy()
    raw_classes = [_map_class_name(str(value), class_map) for value in frame["class_name"]]
    class_names = _ordered_class_names(raw_classes, class_order)
    label_by_class = {name: index for index, name in enumerate(class_names)}
    frame["class_name"] = raw_classes
    frame = frame[frame["class_name"].isin(label_by_class)].copy()
    frame["label"] = frame["class_name"].map(label_by_class).astype(int)
    return frame.reset_index(drop=True)


def _ordered_class_names(
    class_names: list[str],
    class_order: list[str] | None,
) -> list[str]:
    unique = sorted({str(name) for name in class_names})
    if class_order:
        missing = sorted(set(unique) - set(class_order))
        ordered = [name for name in class_order if name in unique] + missing
        return ordered
    return unique


def _first_existing_column(frame: pd.DataFrame, candidates: list[str]) -> str:
    lowered = {column.lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    raise ValueError(
        f"Could not infer a required manifest column. Available columns: {list(frame.columns)}"
    )


def _resolve_manifest_path(
    value: str,
    data_root: Path,
    filename_cache: dict[str, Path | None],
) -> Path | None:
    raw = Path(value)
    candidates = [raw] if raw.is_absolute() else [data_root / raw, data_root / raw.name]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    filename = raw.name
    if filename not in filename_cache:
        matches = sorted(data_root.rglob(filename))
        filename_cache[filename] = matches[0].resolve() if len(matches) == 1 else None
    return filename_cache[filename]


def _source_group(
    path: Path,
    data_root: Path,
    class_name: str,
    group_strategy: str,
    group_regex: str | None,
) -> str:
    try:
        relative = path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        relative = path.name
    if group_regex:
        match = re.search(group_regex, relative)
        if not match:
            raise ValueError(f"group_regex={group_regex!r} did not match {relative}")
        if match.groupdict():
            return f"{class_name}/" + "/".join(f"{key}={value}" for key, value in match.groupdict().items())
        groups = [value for value in match.groups() if value is not None]
        return f"{class_name}/" + ("/".join(groups) if groups else match.group(0))
    strategy = group_strategy.lower()
    if strategy in {"image", "path", "none"}:
        return relative
    if strategy == "parent":
        return f"{class_name}/{path.parent.name}"
    if strategy == "stem":
        return f"{class_name}/{path.stem}"
    if strategy == "filename_prefix":
        prefix = re.split(r"[_\-\s]+", path.stem)[0]
        return f"{class_name}/{prefix}"
    raise ValueError(
        "Unknown group_strategy. Use one of: image, path, none, parent, stem, filename_prefix."
    )


def _finalize_and_validate_samples(
    frame: pd.DataFrame,
    require_complete: bool,
    expected_counts: dict[str, int] | None,
    data_root: str | Path,
) -> pd.DataFrame:
    if frame.empty:
        raise RuntimeError(f"No labelled image samples found under {Path(data_root).resolve()}")
    frame = frame.copy()
    frame["class_name"] = frame["class_name"].astype(str)
    frame["label"] = frame["label"].astype(int)
    frame["source_group"] = frame["source_group"].astype(str)
    _validate_label_encoding(frame)
    _validate_minimum_classes(frame)
    if require_complete and expected_counts:
        actual = frame.groupby("class_name").size().to_dict()
        if actual != expected_counts:
            raise RuntimeError(
                "Dataset appears incomplete or modified. "
                f"Expected {expected_counts}, found {actual}."
            )
    return frame.sort_values(["class_name", "path"]).reset_index(drop=True)


def _validate_label_encoding(frame: pd.DataFrame) -> None:
    labels = frame[["label", "class_name"]].drop_duplicates().sort_values("label")
    if labels["label"].tolist() != list(range(len(labels))):
        raise ValueError(f"Labels must be contiguous from zero; found {labels['label'].tolist()}")
    if labels["label"].duplicated().any() or labels["class_name"].duplicated().any():
        raise ValueError("Each class_name must map to exactly one integer label")


def _validate_minimum_classes(frame: pd.DataFrame) -> None:
    labels = frame[["label", "class_name"]].drop_duplicates()
    if len(labels) < 2:
        names = labels["class_name"].astype(str).tolist()
        raise RuntimeError(
            "At least two classes are required for classification. "
            f"Found {len(labels)} class(es): {names}."
        )


def class_names_from_samples(samples: pd.DataFrame) -> list[str]:
    labels = samples[["label", "class_name"]].drop_duplicates().sort_values("label")
    _validate_label_encoding(samples)
    return labels["class_name"].astype(str).tolist()


def dataset_slug_from_config(data_config: dict[str, object]) -> str:
    value = str(data_config.get("slug") or data_config.get("dataset") or data_config.get("name") or "dataset")
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value.lower()).strip("_")
    return value or "dataset"


def make_grouped_split(
    samples: pd.DataFrame,
    seed: int,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> pd.DataFrame:
    """Stratified-by-class group split; no source cluster crosses a boundary."""
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be positive and sum to < 1")
    result = samples.copy()
    result["split"] = ""
    generator = torch.Generator().manual_seed(seed)

    for class_name in class_names_from_samples(result):
        class_rows = result[result["class_name"] == class_name]
        groups = sorted(class_rows["source_group"].unique().tolist())
        order = torch.randperm(len(groups), generator=generator).tolist()
        groups = [groups[index] for index in order]
        n_test = max(1, round(len(groups) * test_fraction))
        n_val = max(1, round(len(groups) * val_fraction))
        test_groups = set(groups[:n_test])
        val_groups = set(groups[n_test : n_test + n_val])
        train_groups = set(groups[n_test + n_val :])
        result.loc[result["source_group"].isin(test_groups), "split"] = "test"
        result.loc[result["source_group"].isin(val_groups), "split"] = "val"
        result.loc[result["source_group"].isin(train_groups), "split"] = "train"

    if (result["split"] == "").any():
        raise AssertionError("Some samples were not assigned to a split")
    _assert_no_group_leakage(result)
    return result.sort_values(["split", "class_name", "path"]).reset_index(drop=True)


def make_grouped_cv_split(
    samples: pd.DataFrame,
    seed: int,
    fold: int,
    num_folds: int = 5,
) -> pd.DataFrame:
    """Use one group-stratified fold for test and the following fold for validation."""
    if num_folds < 3:
        raise ValueError("num_folds must be at least 3 to keep train, validation, and test separate")
    if fold < 0 or fold >= num_folds:
        raise ValueError(f"fold must be in [0, {num_folds - 1}], got {fold}")
    result = samples.copy().reset_index(drop=True)
    class_group_counts = result.groupby("class_name")["source_group"].nunique()
    too_small = class_group_counts[class_group_counts < num_folds]
    if not too_small.empty:
        raise RuntimeError(
            f"Each class needs at least {num_folds} source groups for grouped {num_folds}-fold CV. "
            f"Insufficient classes: {too_small.to_dict()}."
        )
    result["cv_fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    dummy = torch.zeros(len(result)).numpy()
    for fold_index, (_, held_out) in enumerate(
        splitter.split(dummy, result["label"].to_numpy(), result["source_group"].to_numpy())
    ):
        result.loc[held_out, "cv_fold"] = fold_index
    if (result["cv_fold"] < 0).any():
        raise AssertionError("Some samples were not assigned to a cross-validation fold")
    validation_fold = (fold + 1) % num_folds
    result["split"] = "train"
    result.loc[result["cv_fold"] == validation_fold, "split"] = "val"
    result.loc[result["cv_fold"] == fold, "split"] = "test"
    _assert_no_group_leakage(result)
    return result.sort_values(["split", "class_name", "path"]).reset_index(drop=True)


def _assert_no_group_leakage(frame: pd.DataFrame) -> None:
    audit = build_group_leakage_audit(frame)
    if not audit["passed"]:
        raise AssertionError(
            f"Source-group leakage detected: {audit['leaking_groups'][:5]}"
        )


def build_group_leakage_audit(frame: pd.DataFrame) -> dict[str, object]:
    """Return an explicit train/validation/test source-group disjointness audit."""
    required = {"source_group", "split"}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"Group leakage audit is missing columns: {missing}")
    split_groups = {
        split: set(rows["source_group"].astype(str))
        for split, rows in frame.groupby("split", sort=True)
    }
    expected = ("train", "val", "test")
    intersections: dict[str, int] = {}
    for left_index, left in enumerate(expected):
        for right in expected[left_index + 1 :]:
            intersections[f"{left}_intersection_{right}"] = len(
                split_groups.get(left, set()) & split_groups.get(right, set())
            )
    counts = frame.groupby("source_group")["split"].nunique()
    leaking = counts[counts > 1].index.astype(str).tolist()
    return {
        "passed": not leaking and all(value == 0 for value in intersections.values()),
        "group_counts": {
            split: len(split_groups.get(split, set())) for split in expected
        },
        "pairwise_intersection_counts": intersections,
        "leaking_groups": leaking,
    }


def build_transforms(
    image_size: int, augmentation_policy: str = "geometric"
) -> tuple[Callable, Callable]:
    if augmentation_policy not in AUGMENTATION_POLICIES:
        raise ValueError(
            f"Unknown augmentation_policy={augmentation_policy!r}; "
            f"choose one of {sorted(AUGMENTATION_POLICIES)}"
        )
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_steps: list[Callable] = [
        transforms.RandomResizedCrop(
            image_size, scale=(0.80, 1.0), interpolation=InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(180, interpolation=InterpolationMode.BILINEAR),
    ]
    if augmentation_policy == "geometric_color_jitter":
        train_steps.append(
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)
        )
    train_steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_transform = transforms.Compose(train_steps)
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size / 0.875), interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_transform, eval_transform


class SipakmedDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: Callable) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, int(row["label"])


@dataclass
class LoaderBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    split_frame: pd.DataFrame


def make_loaders(
    split_frame: pd.DataFrame,
    image_size: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    augmentation_policy: str = "geometric",
    prefetch_factor: int = 4,
) -> LoaderBundle:
    train_transform, eval_transform = build_transforms(image_size, augmentation_policy)
    datasets = {
        split: SipakmedDataset(
            split_frame[split_frame["split"] == split],
            train_transform if split == "train" else eval_transform,
        )
        for split in ("train", "val", "test")
    }
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        common["prefetch_factor"] = max(1, int(prefetch_factor))
    train_generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(
            datasets["train"], shuffle=True, generator=train_generator, drop_last=True, **common
        ),
        "val": DataLoader(datasets["val"], shuffle=False, **common),
        "test": DataLoader(datasets["test"], shuffle=False, **common),
    }
    return LoaderBundle(split_frame=split_frame, **loaders)
