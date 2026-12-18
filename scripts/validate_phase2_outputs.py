"""Validate internal consistency of generated Phase 2 tables."""

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"


def read_dict_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_rectangular_csv(path: Path) -> None:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        for row_number, row in enumerate(reader, start=2):
            assert len(row) == len(header), (
                f"{path.name} row {row_number} has {len(row)} fields; "
                f"expected {len(header)}"
            )


def main() -> None:
    csv_paths = sorted(TABLES_DIR.glob("*.csv"))
    assert csv_paths, "No Phase 2 CSV outputs found"
    for path in csv_paths:
        validate_rectangular_csv(path)

    overview = {
        row["metric"]: row["value"]
        for row in read_dict_rows(TABLES_DIR / "dataset_overview.csv")
    }
    row_count = int(overview["valid_shape_row_count"])
    column_count = int(overview["column_count"])

    column_profile = read_dict_rows(TABLES_DIR / "column_profile.csv")
    assert len(column_profile) == column_count
    assert all(
        int(row["missing_count"]) + int(row["non_missing_count"]) == row_count
        for row in column_profile
    )

    ownership = read_dict_rows(TABLES_DIR / "ownership_range_distribution.csv")
    assert sum(int(row["count"]) for row in ownership) == row_count

    release_years = read_dict_rows(TABLES_DIR / "release_year_distribution.csv")
    assert sum(int(row["game_count"]) for row in release_years) == row_count

    duplicate_names = read_dict_rows(TABLES_DIR / "duplicate_names.csv")
    duplicate_rows = sum(
        int(row["duplicate_rows_beyond_first"]) for row in duplicate_names
    )
    quality = {
        row["check"]: row
        for row in read_dict_rows(TABLES_DIR / "data_quality_issues.csv")
    }
    assert duplicate_rows == int(quality["duplicate_name_rows"]["count"])

    leakage = read_dict_rows(PROJECT_ROOT / "reports" / "data_leakage_audit.csv")
    assert len(leakage) == column_count
    assert {row["column"] for row in leakage} == {
        row["column"] for row in column_profile
    }

    print(
        f"Validated {len(csv_paths)} Phase 2 tables: "
        f"{row_count:,} rows, {column_count} columns, all checks consistent."
    )


if __name__ == "__main__":
    main()

