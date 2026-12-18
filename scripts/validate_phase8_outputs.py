"""Validate Phase 8 robustness outputs without changing the primary result."""

import csv
import json
import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.data_loading import resolve_raw_csv  # noqa: E402
from src.final_evaluation import frozen_input_hashes  # noqa: E402


EXPECTED_TABLES = (
    "robustness_target_thresholds.csv",
    "robustness_alternative_outcomes.csv",
    "robustness_population_subsets.csv",
    "robustness_validation_design.csv",
    "robustness_figure_manifest.csv",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 8 output: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"Empty Phase 8 output: {path}")
    return rows


def close(left: str, right: str, tolerance: float = 1e-8) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def assert_pr_auc_skill(row: dict[str, str]) -> None:
    prevalence = float(row["prevalence"])
    expected = (float(row["pr_auc"]) - prevalence) / (1 - prevalence)
    assert abs(float(row["pr_auc_skill"]) - expected) < 1e-8


def main() -> None:
    tables = {name: read_rows(TABLES_DIR / name) for name in EXPECTED_TABLES}
    lock = json.loads(
        (REPORTS_DIR / "final_test_evaluation_lock.json").read_text(encoding="utf-8")
    )
    current_hashes = frozen_input_hashes(
        resolve_raw_csv(),
        PROCESSED_DATA_DIR / "final_test_features.csv",
        TABLES_DIR / "model_selection.csv",
        PROJECT_ROOT / "models",
    )
    assert current_hashes == lock["frozen_input_sha256"]

    targets = tables["robustness_target_thresholds.csv"]
    assert len(targets) == 8
    assert {row["definition_id"] for row in targets} == {
        "owner_lower_ge_20k",
        "owner_lower_ge_50k",
        "owner_lower_ge_100k",
        "owner_lower_ge_200k",
    }
    assert {row["evaluation_split"] for row in targets} == {
        "validation_2023",
        "final_test_2024",
    }
    assert all(int(row["observation_count"]) in {13_286, 18_044} for row in targets)
    for row in targets:
        assert_pr_auc_skill(row)

    outcomes = tables["robustness_alternative_outcomes.csv"]
    assert len(outcomes) == 6
    assert {row["definition_id"] for row in outcomes} == {
        "review_volume_train_q90",
        "peak_ccu_train_q90",
        "revenue_proxy_train_q90",
    }
    assert all("refitted; no tuning" in row["model_fit_role"] for row in outcomes)
    for row in outcomes:
        assert_pr_auc_skill(row)

    populations = tables["robustness_population_subsets.csv"]
    assert len(populations) == 10
    assert {row["sensitivity_id"] for row in populations} == {
        "primary_population",
        "exclude_owner_zero_zero",
        "exclude_all_possible_non_game_flags",
        "release_year_2015_or_later",
        "exclude_explicit_free_to_play_genre",
    }
    assert all(int(row["observation_count"]) > 0 for row in populations)
    assert all(0 <= float(row["prevalence"]) <= 1 for row in populations)
    for row in populations:
        assert_pr_auc_skill(row)

    final_metrics = {
        row["family"]: row
        for row in read_rows(TABLES_DIR / "final_test_model_metrics.csv")
    }
    primary_target_test = next(
        row
        for row in targets
        if row["definition_id"] == "owner_lower_ge_100k"
        and row["evaluation_split"] == "final_test_2024"
    )
    primary_population_test = next(
        row
        for row in populations
        if row["sensitivity_id"] == "primary_population"
        and row["evaluation_split"] == "final_test_2024"
    )
    for row in (primary_target_test, primary_population_test):
        assert int(row["observation_count"]) == 18_044
        assert int(row["positive_count"]) == 628
        for metric in (
            "prevalence",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "precision_at_10pct",
            "recall_at_10pct",
            "lift_at_10pct",
        ):
            assert close(row[metric], final_metrics["hist_gradient_boosting"][metric])

    designs = tables["robustness_validation_design.csv"]
    assert len(designs) == 2
    assert {row["validation_design"] for row in designs} == {
        "temporal_2023",
        "random_stratified_2010_2023",
    }
    assert all(int(row["training_count"]) == 60_430 for row in designs)
    assert all(int(row["observation_count"]) == 13_286 for row in designs)
    for row in designs:
        assert_pr_auc_skill(row)
    temporal = next(row for row in designs if row["validation_design"] == "temporal_2023")
    validation = {
        row["family"]: row
        for row in read_rows(TABLES_DIR / "validation_model_metrics.csv")
    }
    for metric in (
        "prevalence",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "precision_at_10pct",
        "recall_at_10pct",
        "lift_at_10pct",
    ):
        assert close(temporal[metric], validation["hist_gradient_boosting"][metric])

    manifest = tables["robustness_figure_manifest.csv"]
    assert len(manifest) == 4
    for row in manifest:
        assert "does not replace locked primary result" in row["scope"]
        assert int(row["dpi"]) == 300
        path = REPORTS_DIR / "figures" / row["figure"]
        assert path.exists() and path.stat().st_size > 20_000
        with Image.open(path) as image:
            assert image.width >= 1_800 and image.height >= 1_200
            dpi = image.info.get("dpi", (0, 0))
            assert 295 <= dpi[0] <= 305 and 295 <= dpi[1] <= 305

    summary = (REPORTS_DIR / "robustness_summary.md").read_text(encoding="utf-8")
    assert "secondary to the locked Phase 7 primary result" in summary
    assert "cannot replace the temporal estimate" in summary
    assert "not actual revenue" in summary
    print(
        "Phase 8 outputs validated: locked primary preserved, target and outcome "
        "variants, scope checks, recent training, random diagnostic, and figures."
    )


if __name__ == "__main__":
    main()
