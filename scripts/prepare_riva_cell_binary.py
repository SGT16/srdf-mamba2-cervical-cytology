from __future__ import annotations

import argparse
import os
from pathlib import Path

from cervical_benchmark.download_datasets import prepare_riva_cell_binary_from_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare RIVA lesion/non-lesion cell crops from local expert keypoint annotations. "
            "This does not contact Zenodo and does not start training."
        )
    )
    parser.add_argument("--extracted", default="data/riva/raw/extracted")
    parser.add_argument("--output", default="data/riva/cell_binary_prepared")
    parser.add_argument("--crop-size", type=int, default=224)
    parser.add_argument("--cluster-radius", type=float, default=20.0)
    parser.add_argument("--min-annotation-votes", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    lock_path = output.with_name(f"{output.name}.lock")
    lock_fd: int | None = None
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(lock_fd, str(os.getpid()).encode("utf-8"))
    except FileExistsError as exc:
        raise SystemExit(
            f"RIVA preparation is already running or a stale lock exists: {lock_path}. "
            "If no prepare_riva_cell_binary.py process is running, delete this .lock file and retry."
        ) from exc
    try:
        print(
            f"Preparing RIVA cell-binary dataset -> {output} "
            f"(crop_size={args.crop_size}, cluster_radius={args.cluster_radius})",
            flush=True,
        )
        rows = prepare_riva_cell_binary_from_annotations(
            extracted=Path(args.extracted),
            prepared=output,
            crop_size=args.crop_size,
            cluster_radius=args.cluster_radius,
            min_annotation_votes=args.min_annotation_votes,
        )
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        lock_path.unlink(missing_ok=True)
    if rows <= 0:
        raise SystemExit(
            "RIVA cell-binary preparation produced 0 rows. "
            "Check data/riva/raw/extracted/images and annotations/annotations.json."
        )
    print(f"READY: {args.output} ({rows} RIVA lesion/non-lesion cell crops prepared)")


if __name__ == "__main__":
    main()
