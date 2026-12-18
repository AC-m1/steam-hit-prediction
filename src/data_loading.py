"""Utilities for locating and streaming the raw Steam CSV."""

import csv
from collections.abc import Iterator
from pathlib import Path

from src.config import EXPECTED_COLUMNS, RAW_DATA_CANDIDATES


def resolve_raw_csv(explicit_path: Path | None = None) -> Path:
    """Return the supplied CSV or the first configured file that exists."""
    candidates = (explicit_path,) if explicit_path is not None else RAW_DATA_CANDIDATES
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    rendered = ", ".join(str(path) for path in candidates if path is not None)
    raise FileNotFoundError(f"Steam CSV not found. Checked: {rendered}")


class CsvRows:
    """Context manager for memory-conscious CSV iteration."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream = None
        self.reader = None
        self.header: list[str] = []

    def __enter__(self) -> "CsvRows":
        csv.field_size_limit(100_000_000)
        self.stream = self.path.open("r", encoding="utf-8-sig", newline="")
        self.reader = csv.reader(self.stream)
        self.header = next(self.reader)
        if tuple(self.header) != EXPECTED_COLUMNS:
            raise ValueError(
                "Unexpected CSV schema. Review the source before continuing. "
                f"Observed {len(self.header)} columns: {self.header}"
            )
        return self

    def __iter__(self) -> Iterator[list[str]]:
        if self.reader is None:
            raise RuntimeError("CsvRows must be used as a context manager")
        return iter(self.reader)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.stream is not None:
            self.stream.close()


def open_csv_rows(path: Path) -> CsvRows:
    """Return a context manager that validates and streams the raw CSV."""
    return CsvRows(path)
