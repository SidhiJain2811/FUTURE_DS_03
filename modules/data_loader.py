"""File ingestion helpers for CSV, XLSX, and XLS marketing datasets."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd


SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")
CSV_ENCODINGS = ("utf-8-sig", "utf-8", "latin-1", "cp1252")


class DataLoadError(Exception):
    """Raised when an uploaded dataset cannot be read safely."""


def _get_extension(filename: str) -> str:
    return Path(filename).suffix.lower().strip()


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    if not raw_bytes or not raw_bytes.strip():
        raise DataLoadError("The CSV file is empty.")

    last_error: Exception | None = None
    for encoding in CSV_ENCODINGS:
        try:
            text_stream = io.BytesIO(raw_bytes)
            df = pd.read_csv(text_stream, encoding=encoding, skipinitialspace=True)
            # Detect files that only had a header or whitespace rows
            if df.columns.empty:
                raise DataLoadError("No column headers were found in the CSV file.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError("The CSV file does not contain any readable columns or rows.") from exc
        except pd.errors.ParserError as exc:
            raise DataLoadError(f"Could not parse CSV layout: {exc}") from exc

    raise DataLoadError(
        f"Unable to decode the CSV file using standard encodings ({', '.join(CSV_ENCODINGS)}). "
        f"Last error: {last_error}"
    )


def _read_excel_bytes(raw_bytes: bytes, ext: str, sheet_name: str | int = 0) -> pd.DataFrame:
    if not raw_bytes:
        raise DataLoadError("The Excel file is empty.")

    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=sheet_name, engine=engine)
    except ImportError as exc:
        raise DataLoadError(
            f"Reading {ext} files requires the '{engine}' package. "
            f"Install it with `pip install {engine}`."
        ) from exc
    except Exception as exc:
        raise DataLoadError(f"Could not read the Excel workbook ({ext}): {exc}") from exc

    if df.columns.empty:
        raise DataLoadError("The selected Excel worksheet has no column headers.")
    return df


def list_excel_sheets(source: Union[bytes, BinaryIO, str, Path], filename: str) -> list[str]:
    """Return worksheet names for an XLSX/XLS file, or an empty list for CSV."""
    ext = _get_extension(filename)
    if ext not in (".xlsx", ".xls"):
        return []

    raw_bytes = _to_bytes(source)
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        with pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine) as workbook:
            return list(workbook.sheet_names)
    except Exception as exc:
        raise DataLoadError(f"Unable to inspect sheets in '{filename}': {exc}") from exc


def _to_bytes(source: Union[bytes, BinaryIO, str, Path]) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataLoadError(f"File not found: {path}")
        return path.read_bytes()
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if isinstance(data, str):
        return data.encode("utf-8")
    return data


def _clean_column_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Trim stray whitespace around column names without mutating underlying data."""
    out = df.copy()
    cleaned_cols: list[str] = []
    seen: dict[str, int] = {}

    for idx, col in enumerate(out.columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{idx + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned_cols.append(name)

    out.columns = cleaned_cols
    return out


def load_dataset(
    source: Union[bytes, BinaryIO, str, Path],
    filename: str | None = None,
    sheet_name: str | int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Load a CSV, XLSX, or XLS dataset and return (dataframe, file_metadata).

    Raises DataLoadError for unsupported formats, unreadable files, or empty datasets.
    """
    if filename is None:
        if isinstance(source, (str, Path)):
            filename = Path(source).name
        elif hasattr(source, "name"):
            filename = str(source.name)
        else:
            raise DataLoadError("Filename is required to determine the file format.")

    ext = _get_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(e.upper().lstrip(".") for e in SUPPORTED_EXTENSIONS)
        raise DataLoadError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload one of: {allowed}."
        )

    raw_bytes = _to_bytes(source)
    if not raw_bytes:
        raise DataLoadError(f"'{filename}' is empty (0 bytes).")

    if ext == ".csv":
        df = _read_csv_bytes(raw_bytes)
    else:
        df = _read_excel_bytes(raw_bytes, ext=ext, sheet_name=sheet_name)

    df = _clean_column_headers(df)

    # Guard against header-only datasets
    if df.empty:
        raise DataLoadError(
            f"'{filename}' loaded {len(df.columns)} column(s) but contains 0 data rows."
        )

    # Drop completely empty trailing rows only? Wait: per requirements, never silently
    # delete records from the original uploaded dataset. Validation will flag them.
    metadata = {
        "filename": Path(filename).name,
        "format": ext.upper().lstrip("."),
        "size_bytes": len(raw_bytes),
        "file_hash": hashlib.sha256(raw_bytes).hexdigest()[:16],
        "raw_rows": int(len(df)),
        "raw_columns": int(len(df.columns)),
        "sheet_name": sheet_name if ext in (".xlsx", ".xls") else None,
        "columns": list(df.columns),
    }
    return df, metadata


def load_sample_dataset(sample_path: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Load the bundled sample marketing funnel dataset."""
    if sample_path is None:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_marketing_data.csv"
    return load_dataset(sample_path, filename=Path(sample_path).name)
