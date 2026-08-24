from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pandas as pd
from PIL import Image, ImageOps

from .data import IMAGE_EXTENSIONS


HERLEV_URL = "https://mde-lab.aegean.gr/images/stories/docs/smear2005.zip"

CRIC_ARTICLE_ID = "12233156"
CRIC_API_URL = f"https://api.figshare.com/v2/articles/{CRIC_ARTICLE_ID}"

LARGE_TCT_ARTICLE_ID = "27901206"
LARGE_TCT_API_URL = f"https://api.figshare.com/v2/articles/{LARGE_TCT_ARTICLE_ID}"

RIVA_RECORD_ID = "17288879"
RIVA_API_URL = f"https://zenodo.org/api/records/{RIVA_RECORD_ID}"

DATASET_ALIASES = {
    "all": ["herlev", "cric_cervix", "large_annotated_tct", "riva"],
    "herlev": ["herlev"],
    "cric": ["cric_cervix"],
    "cric_cervix": ["cric_cervix"],
    "large_tct": ["large_annotated_tct"],
    "large_annotated_tct": ["large_annotated_tct"],
    "tct": ["large_annotated_tct"],
    "riva": ["riva"],
    "riva_binary": ["riva"],
    "riva_cell_binary": ["riva"],
}

GENERIC_DIR_NAMES = {
    "annotation",
    "annotations",
    "data",
    "dataset",
    "datasets",
    "extracted",
    "image",
    "images",
    "img",
    "jpegimages",
    "jpg",
    "png",
    "raw",
    "test",
    "train",
    "training",
    "valid",
    "validation",
}


@dataclass
class DatasetDownloadResult:
    slug: str
    prepared_root: Path
    ready: bool
    message: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare public cervical cytology datasets for the benchmark."
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["all"],
        help="Datasets to download: all, herlev, cric_cervix, large_annotated_tct, riva.",
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--force", action="store_true", help="Redownload archives/files.")
    parser.add_argument("--download-only", action="store_true", help="Download raw files but skip preparation.")
    parser.add_argument("--no-extract", action="store_true", help="Do not extract downloaded archives.")
    parser.add_argument("--skip-large-tct", action="store_true", help="Skip the 38.2 GB Large TCT dataset.")
    parser.add_argument(
        "--minimum-free-gb-for-large-tct",
        type=float,
        default=100.0,
        help="Skip Large TCT if the data drive has less free space than this value.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel downloads for CRIC images.")
    parser.add_argument("--cric-patch-size", type=int, default=224)
    parser.add_argument("--large-tct-padding", type=float, default=0.15)
    parser.add_argument("--riva-cell-crop-size", type=int, default=224)
    parser.add_argument(
        "--riva-cell-cluster-radius",
        type=float,
        default=20.0,
        help=(
            "Pixel radius for merging RIVA cell keypoints from independent annotators. "
            "The default is calibrated to the reported unique-cell scale."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    selected = resolve_datasets(args.datasets)
    if args.skip_large_tct and "large_annotated_tct" in selected:
        selected.remove("large_annotated_tct")
    results: list[DatasetDownloadResult] = []
    for slug in selected:
        print(f"\n=== Dataset: {slug} ===", flush=True)
        if slug == "herlev":
            results.append(download_herlev(data_root, args))
        elif slug == "cric_cervix":
            results.append(download_cric_cervix(data_root, args))
        elif slug == "large_annotated_tct":
            results.append(download_large_annotated_tct(data_root, args))
        elif slug == "riva":
            results.append(download_riva(data_root, args))
        else:
            raise ValueError(f"Unknown dataset: {slug}")

    print("\n=== Download/preparation summary ===", flush=True)
    for result in results:
        state = "READY" if result.ready else "NOT READY"
        print(f"{state}: {result.slug} -> {result.prepared_root} ({result.message})", flush=True)


def resolve_datasets(values: list[str]) -> list[str]:
    selected: list[str] = []
    for value in values:
        key = value.lower().strip().replace("-", "_")
        if key not in DATASET_ALIASES:
            raise ValueError(f"Unknown dataset selector: {value}")
        for slug in DATASET_ALIASES[key]:
            if slug not in selected:
                selected.append(slug)
    return selected


def download_herlev(data_root: Path, args: argparse.Namespace) -> DatasetDownloadResult:
    base = data_root / "herlev"
    raw = base / "raw"
    extracted = raw / "extracted"
    prepared = base / "prepared"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "smear2005.zip"
    download_file(HERLEV_URL, archive, force=args.force)
    if args.download_only or args.no_extract:
        return DatasetDownloadResult("herlev", prepared, prepared.exists(), "downloaded only")
    extract_zip(archive, extracted)
    copied = prepare_herlev_images(extracted, prepared)
    return DatasetDownloadResult(
        "herlev",
        prepared,
        ready=copied > 0,
        message=f"{copied} images mirrored from extracted class folders",
    )


def prepare_herlev_images(extracted: Path, prepared: Path) -> int:
    """Prepare Herlev's 917 cell images while excluding paired *-d.bmp masks."""
    if prepared.exists():
        shutil.rmtree(prepared)
    prepared.mkdir(parents=True, exist_ok=True)
    copied = 0
    manifest_rows: list[dict[str, object]] = []
    for directory in find_leaf_image_dirs(extracted):
        class_name = infer_class_name(directory)
        class_dir = prepared / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for image_path in iter_direct_images(directory):
            if image_path.stem.lower().endswith("-d"):
                continue
            dest = class_dir / safe_filename(image_path.name)
            copy_or_link(image_path, dest)
            copied += 1
            manifest_rows.append(
                {
                    "image_path": dest.relative_to(prepared).as_posix(),
                    "label": class_name,
                    "source_image_id": image_path.stem,
                }
            )
    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(prepared / "manifest.csv", index=False)
    return copied


def download_cric_cervix(data_root: Path, args: argparse.Namespace) -> DatasetDownloadResult:
    base = data_root / "cric_cervix"
    raw = base / "raw"
    image_dir = raw / "images"
    prepared = base / "prepared"
    raw.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    article = get_json(CRIC_API_URL)
    files = article.get("files", [])
    for filename in ("classifications.csv", "classifications.json", "README.md"):
        file_info = find_named_file(files, filename)
        if file_info:
            download_file(
                file_info["download_url"],
                raw / filename,
                expected_size=int(file_info.get("size") or 0) or None,
                force=args.force,
            )
    csv_path = raw / "classifications.csv"
    if not csv_path.exists():
        return DatasetDownloadResult("cric_cervix", prepared, False, "classifications.csv missing")
    annotations = pd.read_csv(csv_path)
    unique_images = annotations[["image_doi", "image_filename"]].drop_duplicates()
    print(f"CRIC unique microscope images: {len(unique_images)}", flush=True)
    download_cric_images(unique_images, image_dir, workers=args.workers, force=args.force)
    if args.download_only:
        return DatasetDownloadResult("cric_cervix", prepared, prepared.exists(), "downloaded only")
    rows = crop_cric_cells(annotations, image_dir, prepared, patch_size=args.cric_patch_size)
    return DatasetDownloadResult(
        "cric_cervix",
        prepared,
        ready=rows > 0,
        message=f"{rows} cell patches prepared with image-level grouping",
    )


def download_large_annotated_tct(
    data_root: Path, args: argparse.Namespace
) -> DatasetDownloadResult:
    base = data_root / "large_annotated_tct"
    raw = base / "raw"
    prepared = base / "prepared"
    raw.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(data_root.resolve()).free / (1024**3)
    if free_gb < args.minimum_free_gb_for_large_tct:
        return DatasetDownloadResult(
            "large_annotated_tct",
            prepared,
            False,
            f"skipped: free disk {free_gb:.1f} GB < {args.minimum_free_gb_for_large_tct:.1f} GB",
        )

    article = get_json(LARGE_TCT_API_URL)
    files = sorted(article.get("files", []), key=lambda item: item["name"])
    for file_info in files:
        download_file(
            file_info["download_url"],
            raw / safe_filename(file_info["name"]),
            expected_size=int(file_info.get("size") or 0) or None,
            force=args.force,
        )
    if args.download_only or args.no_extract:
        return DatasetDownloadResult("large_annotated_tct", prepared, prepared.exists(), "downloaded only")

    annotations_zip = raw / "Annotations.zip"
    annotations_dir = raw / "Annotations"
    if annotations_zip.exists():
        extract_zip(annotations_zip, annotations_dir)

    images_dir = raw / "JPEGImages"
    if not any(images_dir.rglob("*")):
        extracted = extract_split_zip(raw / "JPEGImages.zip", images_dir)
        if not extracted:
            return DatasetDownloadResult(
                "large_annotated_tct",
                prepared,
                False,
                "downloaded, but JPEGImages split archive could not be extracted; install 7-Zip/p7zip",
            )

    rows = crop_large_tct_objects(
        annotations_dir=annotations_dir,
        images_dir=images_dir,
        prepared=prepared,
        padding=args.large_tct_padding,
    )
    return DatasetDownloadResult(
        "large_annotated_tct",
        prepared,
        ready=rows > 0,
        message=f"{rows} annotated object patches prepared with source-image grouping",
    )


def download_riva(data_root: Path, args: argparse.Namespace) -> DatasetDownloadResult:
    base = data_root / "riva"
    raw = base / "raw"
    extracted = raw / "extracted"
    prepared = base / "cell_binary_prepared"
    raw.mkdir(parents=True, exist_ok=True)
    record = get_json(RIVA_API_URL)
    files = record.get("files", [])
    zip_info = next((item for item in files if item.get("key", "").lower().endswith(".zip")), None)
    if not zip_info:
        return DatasetDownloadResult("riva", prepared, False, "no ZIP file found in Zenodo record")
    url = (
        (zip_info.get("links") or {}).get("self")
        or (zip_info.get("links") or {}).get("download")
        or (zip_info.get("links") or {}).get("content")
    )
    if not url:
        return DatasetDownloadResult("riva", prepared, False, "ZIP download URL missing")
    archive = raw / safe_filename(zip_info["key"])
    download_file(url, archive, expected_size=int(zip_info.get("size") or 0) or None, force=args.force)
    if args.download_only or args.no_extract:
        return DatasetDownloadResult("riva", prepared, prepared.exists(), "downloaded only")
    extract_zip(archive, extracted)
    copied = prepare_riva_cell_binary_from_annotations(
        extracted,
        prepared,
        crop_size=args.riva_cell_crop_size,
        cluster_radius=args.riva_cell_cluster_radius,
    )
    return DatasetDownloadResult(
        "riva_cell_binary",
        prepared,
        ready=copied > 0,
        message=(
            f"{copied} lesion/non-lesion cell crops prepared from expert keypoint "
            "annotations; ambiguous binary consensus cells excluded"
        ),
    )


def get_json(url: str, headers: dict[str, str] | None = None) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, 7):
        try:
            request = urllib.request.Request(url, headers=default_headers(headers))
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if not should_retry(exc, attempt):
                break
            sleep_before_retry(url, attempt)
    raise RuntimeError(f"JSON request failed after retries: {url}") from last_error


def download_file(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    headers: dict[str, str] | None = None,
    force: bool = False,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if expected_size is None or dest.stat().st_size == expected_size:
            print(f"skip existing: {dest}", flush=True)
            return
    temp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 7):
        if temp.exists():
            temp.unlink()
        request = urllib.request.Request(url, headers=default_headers(headers))
        print(f"download: {dest.name}" + (f" (attempt {attempt})" if attempt > 1 else ""), flush=True)
        try:
            with urllib.request.urlopen(request, timeout=180) as response, temp.open("wb") as handle:
                size = expected_size or int(response.headers.get("Content-Length") or 0) or None
                copied = 0
                last_report = time.time()
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    copied += len(chunk)
                    now = time.time()
                    if size and now - last_report > 10:
                        print(f"  {dest.name}: {copied / size * 100:.1f}%", flush=True)
                        last_report = now
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if temp.exists():
                temp.unlink()
            if not should_retry(exc, attempt):
                raise RuntimeError(f"Download failed for {url}: {exc}") from exc
            sleep_before_retry(url, attempt)
    else:
        raise RuntimeError(f"Download failed after retries for {url}") from last_error
    if expected_size and temp.stat().st_size != expected_size:
        actual = temp.stat().st_size
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Incomplete download for {dest}: expected {expected_size}, got {actual}")
    temp.replace(dest)


def should_retry(exc: Exception, attempt: int) -> bool:
    if attempt >= 6:
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {408, 429, 500, 502, 503, 504}
    return True


def sleep_before_retry(url: str, attempt: int) -> None:
    delay = min(90, 2**attempt)
    print(f"retry in {delay}s: {url}", flush=True)
    time.sleep(delay)


def default_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": "cervical-benchmark-downloader/0.1"}
    if extra:
        headers.update(extra)
    return headers


def extract_zip(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".extracted"
    if marker.exists():
        print(f"skip extracted: {archive.name}", flush=True)
        return
    print(f"extract: {archive} -> {dest}", flush=True)
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(dest)
    marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")


def extract_split_zip(zip_path: Path, output_dir: Path) -> bool:
    if not zip_path.exists():
        print(f"split ZIP main file not found: {zip_path}", flush=True)
        return False
    seven_zip = find_seven_zip()
    if not seven_zip:
        print("7z/7za not found; cannot extract split ZIP archive.", flush=True)
        return False
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"extract split archive with {seven_zip}: {zip_path}", flush=True)
    completed = subprocess.run(
        [seven_zip, "x", "-y", str(zip_path), f"-o{output_dir}"],
        check=False,
    )
    return completed.returncode == 0


def find_seven_zip() -> str | None:
    for candidate in (
        shutil.which("7z"),
        shutil.which("7za"),
        shutil.which("7z.exe"),
        "/mnt/c/Program Files/7-Zip/7z.exe",
        "/mnt/c/Program Files (x86)/7-Zip/7z.exe",
    ):
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def download_cric_images(
    unique_images: pd.DataFrame,
    image_dir: Path,
    workers: int,
    force: bool,
) -> None:
    failures: list[tuple[str, str, str]] = []
    if force:
        pending_images = unique_images
    else:
        pending_mask = unique_images["image_filename"].map(
            lambda filename: not existing_nonempty_file(image_dir / safe_filename(str(filename)))
        )
        pending_images = unique_images[pending_mask]
        skipped = len(unique_images) - len(pending_images)
        if skipped:
            print(f"CRIC existing images skipped before API calls: {skipped}/{len(unique_images)}", flush=True)
    if pending_images.empty:
        print(f"CRIC images downloaded/checked: {len(unique_images)}/{len(unique_images)}", flush=True)
        return
    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        for row in pending_images.itertuples(index=False):
            tasks.append(
                executor.submit(
                    download_single_cric_image,
                    str(row.image_doi),
                    str(row.image_filename),
                    image_dir,
                    force,
                )
            )
        for index, future in enumerate(as_completed(tasks), start=1):
            try:
                future.result()
            except Exception as exc:
                failures.append(("", "", str(exc)))
            checked = len(unique_images) - len(pending_images) + index
            if index % 25 == 0 or index == len(tasks):
                print(f"CRIC images downloaded/checked: {checked}/{len(unique_images)}", flush=True)
    if failures:
        print(f"CRIC parallel download failures: {len(failures)}; retrying sequentially.", flush=True)
        failures = []
        for row in pending_images.itertuples(index=False):
            try:
                download_single_cric_image(
                    str(row.image_doi),
                    str(row.image_filename),
                    image_dir,
                    force,
                )
            except Exception as exc:
                failures.append((str(row.image_doi), str(row.image_filename), str(exc)))
        if failures:
            preview = "; ".join(f"{name}: {message}" for _, name, message in failures[:5])
            raise RuntimeError(
                f"CRIC download still has {len(failures)} failed images after retries. {preview}"
            )


def download_single_cric_image(image_doi: str, image_filename: str, image_dir: Path, force: bool) -> None:
    dest = image_dir / safe_filename(image_filename)
    if not force and existing_nonempty_file(dest):
        return
    article_id = figshare_article_id_from_doi(image_doi)
    article = get_json(f"https://api.figshare.com/v2/articles/{article_id}")
    file_info = find_named_file(article.get("files", []), image_filename)
    if not file_info:
        image_files = [
            item
            for item in article.get("files", [])
            if Path(item.get("name", "")).suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not image_files:
            raise RuntimeError(f"No image file found for CRIC DOI {image_doi}")
        file_info = image_files[0]
    download_file(
        file_info["download_url"],
        dest,
        expected_size=int(file_info.get("size") or 0) or None,
        force=force,
    )


def crop_cric_cells(
    annotations: pd.DataFrame,
    image_dir: Path,
    prepared: Path,
    patch_size: int,
) -> int:
    prepared.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    image_cache: dict[str, Image.Image] = {}
    try:
        for row in annotations.itertuples(index=False):
            filename = safe_filename(str(row.image_filename))
            image_path = image_dir / filename
            if not image_path.exists():
                continue
            class_name = sanitize_class_name(str(row.bethesda_system))
            class_dir = prepared / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            cell_id = str(row.cell_id)
            dest = class_dir / f"{row.image_id}_cell_{cell_id}.png"
            if not dest.exists():
                image = image_cache.get(filename)
                if image is None:
                    image = Image.open(image_path).convert("RGB")
                    image_cache[filename] = image
                crop = crop_centered(image, int(row.nucleus_x), int(row.nucleus_y), patch_size)
                crop.save(dest)
            manifest_rows.append(
                {
                    "image_path": dest.relative_to(prepared).as_posix(),
                    "label": class_name,
                    "source_image_id": str(row.image_id),
                    "cell_id": cell_id,
                    "source_filename": filename,
                }
            )
    finally:
        for image in image_cache.values():
            image.close()
    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(prepared / "manifest.csv", index=False)
    return len(manifest_rows)


def crop_large_tct_objects(
    annotations_dir: Path,
    images_dir: Path,
    prepared: Path,
    padding: float,
) -> int:
    if not annotations_dir.exists() or not images_dir.exists():
        return 0
    prepared.mkdir(parents=True, exist_ok=True)
    image_lookup = build_large_tct_image_lookup(images_dir)
    manifest_rows: list[dict[str, object]] = []
    skipped_invalid_boxes = 0
    xml_files = sorted(annotations_dir.rglob("*.xml"))
    print(f"Large TCT XML annotations: {len(xml_files)}", flush=True)
    for xml_index, xml_path in enumerate(xml_files, start=1):
        try:
            tree = ElementTree.parse(xml_path)
        except ElementTree.ParseError:
            continue
        root = tree.getroot()
        image_reference = root.findtext("filename") or root.findtext("path") or xml_path.stem
        image_path = resolve_large_tct_image(image_reference, image_lookup)
        if not image_path:
            continue
        stem = image_path.stem
        source_id = image_path.with_suffix("").as_posix()
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            for object_index, obj in enumerate(iter_large_tct_annotation_items(root)):
                class_name = normalize_large_tct_label(obj.findtext("name") or "abnormal_cell")
                bbox = obj.find("bndbox")
                if bbox is None:
                    continue
                coords = {
                    key: int(float(bbox.findtext(key) or 0))
                    for key in ("xmin", "ymin", "xmax", "ymax")
                }
                crop = crop_bbox(image, coords, padding=padding)
                if crop is None:
                    skipped_invalid_boxes += 1
                    continue
                class_dir = prepared / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                dest = class_dir / f"{stem}_obj_{object_index:04d}.png"
                if not existing_nonempty_file(dest):
                    save_image_atomic(crop, dest)
                manifest_rows.append(
                    {
                        "image_path": dest.relative_to(prepared).as_posix(),
                        "label": class_name,
                        "source_image_id": source_id,
                        "object_id": object_index,
                        "source_filename": image_path.name,
                    }
                )
        if xml_index % 250 == 0:
            print(f"Large TCT annotations processed: {xml_index}/{len(xml_files)}", flush=True)
    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(prepared / "manifest.csv", index=False)
    if skipped_invalid_boxes:
        print(f"Large TCT invalid/zero-area boxes skipped: {skipped_invalid_boxes}", flush=True)
    return len(manifest_rows)


def build_large_tct_image_lookup(images_dir: Path) -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    for image_path in iter_images(images_dir):
        rel = normalize_archive_path(image_path.relative_to(images_dir).as_posix())
        keys = {
            rel,
            image_path.name.lower(),
            image_path.stem.lower(),
            f"{image_path.parent.name}_{image_path.stem}".lower(),
        }
        parts = rel.split("/")
        if parts and parts[0].lower() == "jpegimages":
            keys.add("/".join(parts[1:]).lower())
        for key in keys:
            lookup.setdefault(key, image_path)
    return lookup


def resolve_large_tct_image(reference: str, image_lookup: dict[str, Path]) -> Path | None:
    normalized = normalize_archive_path(reference)
    candidates = [normalized, Path(normalized).name.lower(), Path(normalized).stem.lower()]
    parts = normalized.split("/")
    if len(parts) >= 2:
        candidates.append(f"{parts[-2]}_{Path(parts[-1]).stem}".lower())
    for candidate in candidates:
        image_path = image_lookup.get(candidate)
        if image_path:
            return image_path
    return None


def normalize_archive_path(value: str) -> str:
    return value.replace("\\", "/").strip().lstrip("./").lower()


def iter_large_tct_annotation_items(root: ElementTree.Element):
    for elem in root.findall(".//*"):
        if elem.find("bndbox") is not None:
            yield elem


def normalize_large_tct_label(value: str) -> str:
    compact = re.sub(r"\s+", "", value.strip())
    label_map = {
        "异常": "abnormal",
        "滴虫": "trichomonas",
        "菌群失调": "flora_imbalance",
        "放线菌": "actinomyces",
        "异常，菌群失调": "abnormal_flora_imbalance",
        "异常,菌群失调": "abnormal_flora_imbalance",
    }
    if compact in label_map:
        return label_map[compact]
    return sanitize_class_name(value)


def prepare_from_manifest_guess(extracted: Path, prepared: Path) -> int:
    candidates = sorted(
        list(extracted.rglob("*.csv")) + list(extracted.rglob("*.xlsx")) + list(extracted.rglob("*.xls"))
    )
    for manifest_path in candidates:
        try:
            frame = pd.read_excel(manifest_path) if manifest_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(manifest_path)
        except Exception:
            continue
        path_column = first_existing_column(
            frame,
            ["image_path", "path", "filepath", "file_path", "filename", "file", "image", "patch"],
        )
        label_column = first_existing_column(
            frame,
            ["label", "class", "class_name", "category", "diagnosis", "bethesda", "bethesda_system"],
        )
        if not path_column or not label_column:
            continue
        group_column = first_existing_column(
            frame,
            ["patient_id", "patient", "sample_id", "slide_id", "case_id", "case", "subject_id"],
        )
        rows = copy_from_manifest(frame, extracted, prepared, path_column, label_column, group_column)
        if rows:
            print(f"prepared from manifest: {manifest_path}", flush=True)
            return rows
    return 0


def prepare_riva_from_filenames(extracted: Path, prepared: Path) -> int:
    images_dir = extracted / "images"
    if not images_dir.exists():
        return 0
    if prepared.exists():
        shutil.rmtree(prepared)
    prepared.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    for source in iter_images(images_dir):
        label, sample_id = parse_riva_filename(source.name)
        if not label:
            continue
        class_dir = prepared / label
        class_dir.mkdir(parents=True, exist_ok=True)
        dest = class_dir / safe_filename(source.name)
        copy_or_link(source, dest)
        manifest_rows.append(
            {
                "image_path": dest.relative_to(prepared).as_posix(),
                "label": label,
                "source_image_id": sample_id,
            }
        )
    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(prepared / "manifest.csv", index=False)
    return len(manifest_rows)


def parse_riva_filename(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    match = re.match(r"^(?P<label>HSIL_LSIL|ASCH|ASCUS|HSIL|LSIL|NILM|SCC)_(?P<sample>\d+)_\d+$", stem)
    if not match:
        return "", stem
    raw_label = match.group("label")
    label = "HSIL" if raw_label == "HSIL_LSIL" else raw_label
    return label, f"{label}_{match.group('sample')}"


RIVA_LESION_CELL_LABELS = {"ASCUS", "LSIL", "ASCH", "HSIL", "SCC"}
RIVA_NON_LESION_CELL_LABELS = {"NILM", "ENDO", "INF"}
RIVA_CELL_LABELS = RIVA_LESION_CELL_LABELS | RIVA_NON_LESION_CELL_LABELS


def prepare_riva_cell_binary_from_annotations(
    extracted: Path,
    prepared: Path,
    crop_size: int,
    cluster_radius: float,
    min_annotation_votes: int = 1,
) -> int:
    images_dir = extracted / "images"
    annotation_file = extracted / "annotations" / "annotations.json"
    if not images_dir.exists() or not annotation_file.exists():
        return 0
    reset_prepared_directory(prepared)
    annotations = json.loads(annotation_file.read_text(encoding="utf-8"))
    manifest_rows: list[dict[str, object]] = []
    skipped_ambiguous = 0
    skipped_insufficient_votes = 0
    vote_count_distribution: dict[int, int] = {}
    total_clusters = 0
    source_images = 0
    total_images = len(annotations)
    print(
        f"RIVA cell-binary preparation: {total_images} annotated mini-patches, "
        f"crop_size={crop_size}, cluster_radius={cluster_radius}px, "
        f"min_annotation_votes={min_annotation_votes}",
        flush=True,
    )
    for image_index, (image_id, annotator_points) in enumerate(sorted(annotations.items()), start=1):
        image_path = resolve_riva_image(images_dir, str(image_id))
        if image_path is None:
            continue
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            points = collect_riva_annotation_points(annotator_points, image.width, image.height)
            clusters = cluster_riva_points(points, cluster_radius)
            if clusters:
                source_images += 1
            total_clusters += len(clusters)
            for cell_index, cluster in enumerate(clusters):
                annotation_votes = len(cluster["labels"])
                vote_count_distribution[annotation_votes] = (
                    vote_count_distribution.get(annotation_votes, 0) + 1
                )
                if annotation_votes < min_annotation_votes:
                    skipped_insufficient_votes += 1
                    continue
                binary_label = riva_binary_consensus_label(cluster["labels"])
                if binary_label is None:
                    skipped_ambiguous += 1
                    continue
                raw_label = riva_raw_consensus_label(cluster["labels"])
                class_dir = prepared / binary_label
                class_dir.mkdir(parents=True, exist_ok=True)
                dest = class_dir / f"{safe_filename(str(image_id))}_cell_{cell_index:04d}.png"
                if not existing_nonempty_file(dest):
                    crop = crop_centered(
                        image,
                        int(round(float(cluster["x"]))),
                        int(round(float(cluster["y"]))),
                        crop_size,
                    )
                    save_image_atomic(crop, dest)
                manifest_rows.append(
                    {
                        "image_path": dest.relative_to(prepared).as_posix(),
                        "label": binary_label,
                        "raw_cell_label": raw_label,
                        "source_image_id": str(image_id),
                        "cell_id": f"{image_id}_cell_{cell_index:04d}",
                        "x": round(float(cluster["x"]), 3),
                        "y": round(float(cluster["y"]), 3),
                        "annotation_votes": annotation_votes,
                    }
                )
        if image_index == 1 or image_index % 50 == 0 or image_index == total_images:
            print(
                "RIVA cell-binary progress: "
                f"mini_patch={image_index}/{total_images} "
                f"prepared={len(manifest_rows)} "
                f"ambiguous_skipped={skipped_ambiguous}",
                flush=True,
            )
    if manifest_rows:
        frame = pd.DataFrame(manifest_rows)
        frame.to_csv(prepared / "manifest.csv", index=False)
        summary = {
            "source": str(annotation_file.relative_to(extracted)),
            "source_images_with_cells": source_images,
            "crop_size": crop_size,
            "cluster_radius_px": cluster_radius,
            "minimum_annotation_votes": min_annotation_votes,
            "annotation_vote_count_distribution_all_clusters": vote_count_distribution,
            "total_annotation_clusters": total_clusters,
            "prepared_cell_crops": len(manifest_rows),
            "skipped_ambiguous_binary_consensus": skipped_ambiguous,
            "skipped_below_minimum_votes": skipped_insufficient_votes,
            "binary_counts": frame.groupby("label").size().to_dict(),
            "raw_cell_counts": frame.groupby("raw_cell_label").size().to_dict(),
            "grouping": "source_image_id; all cell crops from the same RIVA mini-patch stay in one fold",
            "label_rule": (
                "ASCUS, LSIL, ASCH, HSIL and SCC are Lesion; "
                "NILM, ENDO and INF/INFL are Non_lesion; binary ties are excluded"
            ),
        }
        (prepared / "preparation_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return len(manifest_rows)


def reset_prepared_directory(prepared: Path) -> None:
    if not prepared.exists():
        prepared.mkdir(parents=True, exist_ok=True)
        return
    stale = unique_stale_directory(prepared)
    try:
        prepared.rename(stale)
    except OSError:
        for attempt in range(1, 6):
            try:
                shutil.rmtree(prepared)
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(0.5 * attempt)
    else:
        try:
            shutil.rmtree(stale)
        except OSError as exc:
            print(
                f"warning: could not delete previous prepared directory; kept as {stale}: {exc}",
                flush=True,
            )
    prepared.mkdir(parents=True, exist_ok=True)


def unique_stale_directory(directory: Path) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = directory.with_name(f"{directory.name}.stale_{timestamp}")
    index = 1
    while candidate.exists():
        candidate = directory.with_name(f"{directory.name}.stale_{timestamp}_{index}")
        index += 1
    return candidate


def resolve_riva_image(images_dir: Path, image_id: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{image_id}{extension}"
        if candidate.exists():
            return candidate
    matches = sorted(images_dir.glob(f"{image_id}.*"))
    return matches[0] if matches else None


def collect_riva_annotation_points(
    annotator_points: dict[str, list[dict[str, object]]],
    image_width: int,
    image_height: int,
) -> list[dict[str, object]]:
    points: list[dict[str, object]] = []
    for annotator, items in annotator_points.items():
        for item in items:
            label = normalize_riva_cell_label(item.get("keypointlabels"))
            if label not in RIVA_CELL_LABELS:
                continue
            try:
                raw_x = float(item["x"])
                raw_y = float(item["y"])
            except (KeyError, TypeError, ValueError):
                continue
            x = raw_x / 100.0 * image_width if 0 <= raw_x <= 100 else raw_x
            y = raw_y / 100.0 * image_height if 0 <= raw_y <= 100 else raw_y
            if x < 0 or y < 0 or x > image_width or y > image_height:
                continue
            points.append({"x": x, "y": y, "label": label, "annotator": str(annotator)})
    return points


def normalize_riva_cell_label(value: object) -> str:
    label = str(value or "").strip().upper().replace("-", "")
    return "INF" if label in {"INFL", "INFLAMMATORY"} else label


def cluster_riva_points(
    points: list[dict[str, object]],
    cluster_radius: float,
) -> list[dict[str, object]]:
    radius_squared = cluster_radius * cluster_radius
    clusters: list[dict[str, object]] = []
    for point in points:
        point_x = float(point["x"])
        point_y = float(point["y"])
        annotator = str(point["annotator"])
        best_index: int | None = None
        best_distance: float | None = None
        for index, cluster in enumerate(clusters):
            if annotator in cluster["annotators"]:
                continue
            distance = (point_x - float(cluster["x"])) ** 2 + (point_y - float(cluster["y"])) ** 2
            if distance <= radius_squared and (best_distance is None or distance < best_distance):
                best_index = index
                best_distance = distance
        if best_index is None:
            clusters.append(
                {
                    "x": point_x,
                    "y": point_y,
                    "labels": [str(point["label"])],
                    "annotators": {annotator},
                }
            )
            continue
        cluster = clusters[best_index]
        votes = len(cluster["labels"])
        cluster["x"] = (float(cluster["x"]) * votes + point_x) / (votes + 1)
        cluster["y"] = (float(cluster["y"]) * votes + point_y) / (votes + 1)
        cluster["labels"].append(str(point["label"]))
        cluster["annotators"].add(annotator)
    return clusters


def riva_binary_consensus_label(labels: list[str]) -> str | None:
    counts = {
        "Lesion": sum(1 for label in labels if label in RIVA_LESION_CELL_LABELS),
        "Non_lesion": sum(1 for label in labels if label in RIVA_NON_LESION_CELL_LABELS),
    }
    if counts["Lesion"] == counts["Non_lesion"]:
        return None
    return "Lesion" if counts["Lesion"] > counts["Non_lesion"] else "Non_lesion"


def riva_raw_consensus_label(labels: list[str]) -> str:
    counts = {label: labels.count(label) for label in set(labels)}
    return sorted(counts, key=lambda label: (-counts[label], label))[0]


def copy_from_manifest(
    frame: pd.DataFrame,
    extracted: Path,
    prepared: Path,
    path_column: str,
    label_column: str,
    group_column: str | None,
) -> int:
    prepared.mkdir(parents=True, exist_ok=True)
    filename_cache: dict[str, list[Path]] = {}
    manifest_rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        raw_path = str(row[path_column])
        raw_label = str(row[label_column])
        if not raw_path or not raw_label or raw_path.lower() == "nan" or raw_label.lower() == "nan":
            continue
        source = resolve_image(raw_path, extracted, filename_cache)
        if source is None:
            continue
        class_name = sanitize_class_name(raw_label)
        class_dir = prepared / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        dest = class_dir / safe_filename(source.name)
        copy_or_link(source, dest)
        group = Path(source.name).stem
        if group_column:
            value = row[group_column]
            if pd.notna(value):
                group = str(value)
        manifest_rows.append(
            {
                "image_path": dest.relative_to(prepared).as_posix(),
                "label": class_name,
                "source_image_id": group,
            }
        )
    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(prepared / "manifest.csv", index=False)
    return len(manifest_rows)


def mirror_class_image_dirs(root: Path, prepared: Path, write_manifest: bool = False) -> int:
    prepared.mkdir(parents=True, exist_ok=True)
    image_dirs = find_leaf_image_dirs(root)
    if not image_dirs:
        return 0
    copied = 0
    manifest_rows: list[dict[str, object]] = []
    for directory in image_dirs:
        class_name = infer_class_name(directory)
        class_dir = prepared / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for image_path in iter_direct_images(directory):
            dest = class_dir / safe_filename(image_path.name)
            copy_or_link(image_path, dest)
            copied += 1
            manifest_rows.append(
                {
                    "image_path": dest.relative_to(prepared).as_posix(),
                    "label": class_name,
                    "source_image_id": image_path.stem,
                }
            )
    if write_manifest and manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(prepared / "manifest.csv", index=False)
    return copied


def find_leaf_image_dirs(root: Path) -> list[Path]:
    directories: list[Path] = []
    for directory in sorted(path for path in root.rglob("*") if path.is_dir()):
        if any(part.lower() in {"__macosx", "prepared"} for part in directory.parts):
            continue
        if list(iter_direct_images(directory)):
            directories.append(directory)
    if len(directories) <= 1:
        return directories
    filtered = [directory for directory in directories if directory.name.lower() not in GENERIC_DIR_NAMES]
    return filtered or directories


def infer_class_name(directory: Path) -> str:
    current = directory
    while current.name.lower() in GENERIC_DIR_NAMES and current.parent != current:
        current = current.parent
    return sanitize_class_name(current.name)


def iter_images(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def iter_direct_images(root: Path):
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def crop_centered(image: Image.Image, x: int, y: int, size: int) -> Image.Image:
    half = size // 2
    left, top = x - half, y - half
    right, bottom = left + size, top + size
    return crop_with_padding(image, left, top, right, bottom)


def crop_bbox(image: Image.Image, coords: dict[str, int], padding: float) -> Image.Image | None:
    left = min(coords["xmin"], coords["xmax"])
    right = max(coords["xmin"], coords["xmax"])
    top = min(coords["ymin"], coords["ymax"])
    bottom = max(coords["ymin"], coords["ymax"])
    width = right - left
    height = bottom - top
    if width < 1 or height < 1:
        return None
    pad_x = int(width * padding)
    pad_y = int(height * padding)
    return crop_with_padding(image, left - pad_x, top - pad_y, right + pad_x, bottom + pad_y)


def crop_with_padding(image: Image.Image, left: int, top: int, right: int, bottom: int) -> Image.Image:
    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, right - image.width)
    pad_bottom = max(0, bottom - image.height)
    if any((pad_left, pad_top, pad_right, pad_bottom)):
        image = ImageOps.expand(
            image,
            border=(pad_left, pad_top, pad_right, pad_bottom),
            fill=(255, 255, 255),
        )
        left += pad_left
        right += pad_left
        top += pad_top
        bottom += pad_top
    return image.crop((left, top, right, bottom))


def save_image_atomic(image: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    temp.unlink(missing_ok=True)
    image.save(temp, format="PNG")
    temp.replace(dest)


def find_named_file(files: list[dict[str, Any]], filename: str) -> dict[str, Any] | None:
    filename_lower = filename.lower()
    for item in files:
        if str(item.get("name", "")).lower() == filename_lower:
            return item
        if str(item.get("key", "")).lower() == filename_lower:
            return item
    return None


def figshare_article_id_from_doi(doi: str) -> str:
    match = re.search(r"figshare\.(\d+)", doi)
    if match:
        return match.group(1)
    match = re.search(r"(\d+)$", doi)
    if match:
        return match.group(1)
    raise ValueError(f"Could not parse Figshare article id from DOI: {doi}")


def resolve_image(value: str, root: Path, filename_cache: dict[str, list[Path]]) -> Path | None:
    raw = Path(value)
    candidates = [raw] if raw.is_absolute() else [root / raw, root / raw.name]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    name = raw.name
    if name not in filename_cache:
        filename_cache[name] = [path.resolve() for path in root.rglob(name) if path.is_file()]
    matches = filename_cache[name]
    return matches[0] if len(matches) == 1 else None


def first_existing_column(frame: pd.DataFrame, names: list[str]) -> str | None:
    lowered = {str(column).lower(): str(column) for column in frame.columns}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def sanitize_class_name(value: str) -> str:
    cleaned = value.strip().replace("/", "_").replace("\\", "_")
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9_.+-]+", "_", cleaned)
    return cleaned.strip("_") or "unknown"


def safe_filename(value: str) -> str:
    cleaned = value.replace("/", "_").replace("\\", "_").strip()
    cleaned = re.sub(r"[\x00-\x1f]+", "_", cleaned)
    return cleaned or "file"


def existing_nonempty_file(path: Path) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size > 0


def copy_or_link(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == source.stat().st_size:
        return
    dest.unlink(missing_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


if __name__ == "__main__":
    main()
