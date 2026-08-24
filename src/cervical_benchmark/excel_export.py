from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


EXCEL_MAX_DATA_ROWS = 1_048_575


@dataclass
class ConversionResult:
    csv_path: Path
    xlsx_path: Path
    status: str
    rows: int | None = None
    columns: int | None = None
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert benchmark CSV outputs to matching Excel workbooks."
    )
    parser.add_argument("--root", default="outputs", help="Directory to scan recursively.")
    parser.add_argument(
        "--index-workbook",
        default="outputs/excel_exports/csv_to_excel_index.xlsx",
        help="Workbook listing all converted/skipped CSV files.",
    )
    parser.add_argument("--force", action="store_true", help="Recreate existing XLSX files.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return a non-zero exit code if any CSV cannot be converted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"CSV root does not exist: {root.resolve()}")
    results = convert_csv_tree(root, force=args.force)
    index_path = Path(args.index_workbook)
    write_index_workbook(results, index_path)
    converted = sum(result.status == "converted" for result in results)
    skipped = sum(result.status == "skipped_existing" for result in results)
    failed = sum(result.status == "failed" for result in results)
    print(
        f"CSV->Excel complete: converted={converted}, skipped_existing={skipped}, "
        f"failed={failed}, index={index_path}"
    )
    if failed and args.strict:
        raise SystemExit(1)


def convert_csv_tree(root: Path, force: bool = False) -> list[ConversionResult]:
    csv_files = sorted(path for path in root.rglob("*.csv") if path.is_file())
    results: list[ConversionResult] = []
    for csv_path in csv_files:
        xlsx_path = csv_path.with_suffix(".xlsx")
        if not force and _is_up_to_date(csv_path, xlsx_path):
            results.append(
                ConversionResult(
                    csv_path=csv_path,
                    xlsx_path=xlsx_path,
                    status="skipped_existing",
                )
            )
            continue
        try:
            rows, columns = convert_csv_file(csv_path, xlsx_path)
        except Exception as exc:
            results.append(
                ConversionResult(
                    csv_path=csv_path,
                    xlsx_path=xlsx_path,
                    status="failed",
                    message=str(exc),
                )
            )
        else:
            results.append(
                ConversionResult(
                    csv_path=csv_path,
                    xlsx_path=xlsx_path,
                    status="converted",
                    rows=rows,
                    columns=columns,
                )
            )
    return results


def convert_csv_file(csv_path: Path, xlsx_path: Path) -> tuple[int, int]:
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    encoding = _detect_encoding(csv_path)
    first_chunk = True
    total_rows = 0
    columns = 0
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for chunk_index, chunk in enumerate(
            pd.read_csv(csv_path, chunksize=EXCEL_MAX_DATA_ROWS, encoding=encoding)
        ):
            sheet_name = "data" if first_chunk else f"data_{chunk_index + 1}"
            chunk.to_excel(writer, sheet_name=sheet_name, index=False)
            total_rows += len(chunk)
            columns = len(chunk.columns)
            first_chunk = False
        if first_chunk:
            empty = pd.read_csv(csv_path, nrows=0, encoding=encoding)
            empty.to_excel(writer, sheet_name="data", index=False)
            columns = len(empty.columns)
    return total_rows, columns


def write_index_workbook(results: list[ConversionResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "csv_path": str(result.csv_path),
            "xlsx_path": str(result.xlsx_path),
            "status": result.status,
            "rows": result.rows,
            "columns": result.columns,
            "message": result.message,
        }
        for result in results
    ]
    frame = pd.DataFrame(rows)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="conversion_index", index=False)
        summary = (
            frame.groupby("status", dropna=False)
            .size()
            .rename("count")
            .reset_index()
            if not frame.empty
            else pd.DataFrame(columns=["status", "count"])
        )
        summary.to_excel(writer, sheet_name="summary", index=False)


def _detect_encoding(csv_path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1254", "latin1"):
        try:
            with csv_path.open("r", encoding=encoding) as handle:
                handle.read(4096)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin1"


def _is_up_to_date(csv_path: Path, xlsx_path: Path) -> bool:
    return xlsx_path.exists() and xlsx_path.stat().st_mtime >= csv_path.stat().st_mtime


if __name__ == "__main__":
    main()
