"""Validate the frozen Phase 3 research-design artifacts."""

import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    EXPECTED_COLUMNS,
    FINAL_TEST_YEAR,
    LEAKAGE_BLACKLIST,
    PRIMARY_PREDICTOR_SOURCE_COLUMNS,
    PRIMARY_TARGET_ID,
    TABLES_DIR,
    TRAIN_END_YEAR,
    VALIDATION_YEAR,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 3 output: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    flow = read_rows(TABLES_DIR / "analysis_population_flow.csv")
    targets = read_rows(TABLES_DIR / "hit_definition_analysis.csv")
    splits = read_rows(TABLES_DIR / "temporal_split_summary.csv")
    read_rows(TABLES_DIR / "target_definition_agreement.csv")
    prevalence = read_rows(TABLES_DIR / "target_prevalence_by_year_pretest.csv")
    read_rows(TABLES_DIR / "population_sensitivity_pretest.csv")
    folds = read_rows(TABLES_DIR / "temporal_cv_folds.csv")
    features = read_rows(TABLES_DIR / "predictive_feature_plan.csv")

    split_by_name = {row["split"]: row for row in splits}
    assert set(split_by_name) == {"train", "validation", "final_test"}
    assert split_by_name["train"]["end_date"].startswith(str(TRAIN_END_YEAR))
    assert split_by_name["validation"]["start_date"].startswith(
        str(VALIDATION_YEAR)
    )
    assert split_by_name["final_test"]["start_date"].startswith(
        str(FINAL_TEST_YEAR)
    )
    assert split_by_name["final_test"]["primary_target_hits"] == ""
    assert split_by_name["final_test"]["primary_target_rate"] == ""
    assert "Withheld" in split_by_name["final_test"]["target_status"]

    eligible_count = int(flow[-1]["remaining_count"])
    split_count = sum(int(row["observation_count"]) for row in splits)
    assert eligible_count == split_count
    assert {row["split"] for row in targets} == {"train", "validation"}
    assert any(
        row["definition_id"] == PRIMARY_TARGET_ID
        and row["intended_role"] == "Primary target"
        for row in targets
    )
    assert max(int(row["release_year"]) for row in prevalence) == VALIDATION_YEAR
    assert all(int(row["validation_year"]) <= TRAIN_END_YEAR for row in folds)

    assert len(features) == len(EXPECTED_COLUMNS)
    feature_by_column = {row["source_column"]: row for row in features}
    assert set(feature_by_column) == set(EXPECTED_COLUMNS)
    assert set(PRIMARY_PREDICTOR_SOURCE_COLUMNS).isdisjoint(LEAKAGE_BLACKLIST)
    for column in PRIMARY_PREDICTOR_SOURCE_COLUMNS:
        assert "include" in feature_by_column[column]["phase3_decision"]
    for column in LEAKAGE_BLACKLIST:
        assert "include" not in feature_by_column[column]["phase3_decision"]

    audit = read_rows(PROJECT_ROOT / "reports" / "data_leakage_audit.csv")
    assert len(audit) == len(EXPECTED_COLUMNS)
    assert all(row.get("phase3_decision") for row in audit)
    print(
        "Phase 3 outputs validated: population, target, temporal isolation, "
        "feature plan, and leakage audit are internally consistent."
    )


if __name__ == "__main__":
    main()
