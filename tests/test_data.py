from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from torchvision import transforms

from cervical_benchmark.data import (
    build_transforms,
    build_group_leakage_audit,
    class_names_from_samples,
    discover_samples,
    make_grouped_cv_split,
    make_grouped_split,
    source_group_from_name,
)


def test_source_group_from_name() -> None:
    path = Path("data/im_Dyskeratotic/CROPPED/001_04.bmp")
    assert source_group_from_name(path) == "im_Dyskeratotic/001"


def test_color_jitter_is_only_enabled_for_its_ablation_policy() -> None:
    geometric, _ = build_transforms(224, "geometric")
    color_jitter, _ = build_transforms(224, "geometric_color_jitter")
    assert not any(isinstance(step, transforms.ColorJitter) for step in geometric.transforms)
    assert sum(isinstance(step, transforms.ColorJitter) for step in color_jitter.transforms) == 1


def test_grouped_split_has_no_leakage_and_is_reproducible() -> None:
    rows = []
    for class_index, class_name in enumerate(
        [
            "Dyskeratotic",
            "Koilocytotic",
            "Metaplastic",
            "Parabasal",
            "Superficial-Intermediate",
        ]
    ):
        for group_index in range(20):
            for cell_index in range(2):
                rows.append(
                    {
                        "path": f"/{class_index}/{group_index}_{cell_index}.bmp",
                        "class_name": class_name,
                        "label": class_index,
                        "source_group": f"class_{class_index}/{group_index}",
                    }
                )
    samples = pd.DataFrame(rows)
    first = make_grouped_split(samples, seed=42)
    second = make_grouped_split(samples, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert first.groupby("source_group")["split"].nunique().max() == 1
    assert set(first["split"]) == {"train", "val", "test"}


def test_grouped_cross_validation_covers_every_sample_once() -> None:
    rows = []
    for label, class_name in enumerate(
        ["Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal", "Superficial-Intermediate"]
    ):
        for group in range(10):
            rows.append(
                {
                    "path": f"/{label}/{group}_0.bmp",
                    "class_name": class_name,
                    "label": label,
                    "source_group": f"{label}/{group}",
                }
            )
    samples = pd.DataFrame(rows)
    test_paths: list[str] = []
    for fold in range(5):
        split = make_grouped_cv_split(samples, seed=42, fold=fold, num_folds=5)
        assert split.groupby("source_group")["split"].nunique().max() == 1
        test_paths.extend(split.loc[split["split"] == "test", "path"].tolist())
    assert sorted(test_paths) == sorted(samples["path"].tolist())


def test_group_leakage_audit_detects_an_overlapping_patient() -> None:
    frame = pd.DataFrame(
        [
            {"source_group": "patient_1", "split": "train"},
            {"source_group": "patient_1", "split": "test"},
            {"source_group": "patient_2", "split": "val"},
        ]
    )
    audit = build_group_leakage_audit(frame)
    assert audit["passed"] is False
    assert audit["pairwise_intersection_counts"]["train_intersection_test"] == 1
    assert audit["leaking_groups"] == ["patient_1"]


def test_generic_image_folder_discovers_dynamic_classes(tmp_path: Path) -> None:
    for class_name in ("normal", "hsil", "lsil"):
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for index in range(2):
            Image.new("RGB", (12, 12), color=(index * 20, 10, 30)).save(
                class_dir / f"patient_{index}_cell.jpg"
            )

    samples = discover_samples(
        tmp_path,
        dataset="image_folder",
        class_map={"normal": "Normal", "hsil": "HSIL", "lsil": "LSIL"},
        class_order=["Normal", "LSIL", "HSIL"],
        group_strategy="filename_prefix",
        require_complete=False,
    )

    assert class_names_from_samples(samples) == ["Normal", "LSIL", "HSIL"]
    assert samples.groupby("class_name").size().to_dict() == {
        "Normal": 2,
        "LSIL": 2,
        "HSIL": 2,
    }
    assert samples["source_group"].str.contains("patient").all()


def test_manifest_group_is_independent_of_class_label(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    first = images / "normal.png"
    second = images / "abnormal.png"
    Image.new("RGB", (12, 12), color=(20, 30, 40)).save(first)
    Image.new("RGB", (12, 12), color=(50, 60, 70)).save(second)
    pd.DataFrame(
        [
            {"image_path": "images/normal.png", "label": "Normal", "source_image_id": "slide_001"},
            {"image_path": "images/abnormal.png", "label": "Abnormal", "source_image_id": "slide_001"},
        ]
    ).to_csv(tmp_path / "manifest.csv", index=False)

    samples = discover_samples(
        tmp_path,
        dataset="image_folder",
        manifest={
            "file": "manifest.csv",
            "path_column": "image_path",
            "class_column": "label",
            "group_column": "source_image_id",
        },
        class_order=["Normal", "Abnormal"],
        require_complete=False,
    )

    assert samples["source_group"].tolist() == ["slide_001", "slide_001"]


def test_configured_manifest_group_column_never_falls_back_to_images(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (12, 12)).save(images / "sample.png")
    pd.DataFrame(
        [{"image_path": "images/sample.png", "label": "Normal"}]
    ).to_csv(tmp_path / "manifest.csv", index=False)
    with pytest.raises(ValueError, match="group column 'patient_id' is missing"):
        discover_samples(
            tmp_path,
            dataset="image_folder",
            manifest={
                "file": "manifest.csv",
                "path_column": "image_path",
                "class_column": "label",
                "group_column": "patient_id",
            },
            require_complete=False,
        )


def test_configured_manifest_rejects_blank_group_values(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (12, 12)).save(images / "sample.png")
    pd.DataFrame(
        [
            {
                "image_path": "images/sample.png",
                "label": "Normal",
                "patient_id": " ",
            }
        ]
    ).to_csv(tmp_path / "manifest.csv", index=False)
    with pytest.raises(ValueError, match="blank/invalid values"):
        discover_samples(
            tmp_path,
            dataset="image_folder",
            manifest={
                "file": "manifest.csv",
                "path_column": "image_path",
                "class_column": "label",
                "group_column": "patient_id",
            },
            require_complete=False,
        )
