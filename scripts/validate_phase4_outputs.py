"""Validate generated Phase 4 preparation and preprocessing artifacts."""

import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.data_preparation import (  # noqa: E402
    MODEL_INPUT_COLUMNS,
    PREPARED_FEATURE_COLUMNS,
    TARGET_COLUMN,
    validate_prepared_headers,
)
from src.preprocessing import assert_no_leakage  # noqa: E402


EXPECTED_COUNTS = {"train": 60_430, "validation": 13_286, "final_test": 18_044}
EXPECTED_HITS = {"train": 6_911, "validation": 627}


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 4 output: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def count_and_validate_cache(
    path: Path, split: str, expect_target: bool
) -> tuple[int, int]:
    count = hits = 0
    app_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = set(PREPARED_FEATURE_COLUMNS)
        if expect_target:
            expected.add(TARGET_COLUMN)
        assert reader.fieldnames is not None
        assert set(reader.fieldnames) == expected
        for row in reader:
            count += 1
            assert row["split"] == split
            assert row["app_id"] not in app_ids
            app_ids.add(row["app_id"])
            year = int(row["release_date"][:4])
            if split == "train":
                assert 2010 <= year <= 2022
            elif split == "validation":
                assert year == 2023
            else:
                assert year == 2024
            if expect_target:
                assert row[TARGET_COLUMN] in {"0", "1"}
                hits += int(row[TARGET_COLUMN])
            else:
                assert TARGET_COLUMN not in row
    return count, hits


def main() -> None:
    validate_prepared_headers(PROCESSED_DATA_DIR)
    assert_no_leakage(MODEL_INPUT_COLUMNS)

    observed = {}
    for split, filename, target_present in (
        ("train", "train_prepared.csv", True),
        ("validation", "validation_prepared.csv", True),
        ("final_test", "final_test_features.csv", False),
    ):
        count, hits = count_and_validate_cache(
            PROCESSED_DATA_DIR / filename, split, target_present
        )
        assert count == EXPECTED_COUNTS[split]
        if target_present:
            assert hits == EXPECTED_HITS[split]
        observed[split] = count

    cleaning = read_rows(REPORTS_DIR / "data_cleaning_log.csv")
    assert int(cleaning[0]["rows_before"]) == 114_172
    assert int(cleaning[-1]["rows_after"]) == sum(observed.values()) == 91_760

    manifest = read_rows(TABLES_DIR / "prepared_feature_manifest.csv")
    manifest_names = [row["prepared_column"] for row in manifest]
    assert len(manifest_names) == len(set(manifest_names))
    assert set(PREPARED_FEATURE_COLUMNS).issubset(manifest_names)
    assert TARGET_COLUMN in manifest_names

    split_summary = read_rows(TABLES_DIR / "prepared_split_summary.csv")
    assert {row["split"] for row in split_summary} == set(EXPECTED_COUNTS)
    test_summary = next(row for row in split_summary if row["split"] == "final_test")
    assert test_summary["target_column_present"] == "no"
    assert test_summary["hit_count"] == test_summary["hit_rate"] == ""

    preprocessing = read_rows(TABLES_DIR / "preprocessing_validation_core.csv")
    assert {row["split"] for row in preprocessing} == set(EXPECTED_COUNTS)
    assert next(row for row in preprocessing if row["split"] == "train")["action"] == "fit_transform"
    assert next(row for row in preprocessing if row["split"] == "final_test")["target_loaded"] == "no"
    output_counts = {int(row["output_feature_count"]) for row in preprocessing}
    assert len(output_counts) == 1 and next(iter(output_counts)) > 0

    feature_names = read_rows(TABLES_DIR / "preprocessor_feature_names_core.csv")
    assert len(feature_names) == next(iter(output_counts))
    assert (INTERIM_DATA_DIR / "preprocessor_core.joblib").exists()
    print(
        "Phase 4 outputs validated: cleaning counts, target construction, temporal "
        "caches, final-test isolation, leakage guard, and train-fitted preprocessing."
    )


if __name__ == "__main__":
    main()
