"""Validate the locked Phase 7 final-test artifacts and result consistency."""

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
    "final_test_model_metrics.csv",
    "final_test_selected_threshold_metrics.csv",
    "final_test_ranking_metrics.csv",
    "final_test_calibration_bins.csv",
    "final_test_bootstrap_intervals.csv",
    "final_test_validation_comparison.csv",
    "final_test_predictions.csv",
    "final_test_permutation_importance.csv",
    "final_test_figure_manifest.csv",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 7 output: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"Empty Phase 7 output: {path}")
    return rows


def main() -> None:
    tables = {name: read_rows(TABLES_DIR / name) for name in EXPECTED_TABLES}
    lock_path = REPORTS_DIR / "final_test_evaluation_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["selected_candidate_id"] == "hgb_leaf_31"
    assert lock["selected_family"] == "hist_gradient_boosting"
    assert float(lock["frozen_threshold"]) == 0.25
    assert int(lock["test_release_year"]) == 2024
    current_hashes = frozen_input_hashes(
        resolve_raw_csv(),
        PROCESSED_DATA_DIR / "final_test_features.csv",
        TABLES_DIR / "model_selection.csv",
        PROJECT_ROOT / "models",
    )
    assert current_hashes == lock["frozen_input_sha256"]

    labels = read_rows(PROCESSED_DATA_DIR / "final_test_labels.csv")
    predictions = tables["final_test_predictions.csv"]
    assert len(labels) == len(predictions) == 18_044
    assert len({row["app_id"] for row in labels}) == 18_044
    assert [row["app_id"] for row in labels] == [
        row["app_id"] for row in predictions
    ]
    hit_count = sum(int(row["target_hit"]) for row in labels)
    assert 0 < hit_count < len(labels)
    assert hit_count == sum(int(row["target_hit"]) for row in predictions)

    metrics = {row["family"]: row for row in tables["final_test_model_metrics.csv"]}
    assert set(metrics) == {"dummy", "logistic", "hist_gradient_boosting"}
    for row in metrics.values():
        assert row["evaluation_scope"] == "Untouched 2024 final test"
        assert int(row["observation_count"]) == 18_044
        assert int(row["positive_count"]) == hit_count
        assert abs(float(row["prevalence"]) - hit_count / 18_044) < 1e-8
    assert abs(float(metrics["dummy"]["lift_at_10pct"]) - 1.0) < 1e-8

    thresholds = tables["final_test_selected_threshold_metrics.csv"]
    assert len(thresholds) == 2
    assert {row["threshold_role"] for row in thresholds} == {
        "default",
        "validation_frozen",
    }
    frozen = next(row for row in thresholds if row["threshold_role"] == "validation_frozen")
    assert float(frozen["threshold"]) == 0.25
    assert int(frozen["true_positive"]) + int(frozen["false_negative"]) == hit_count
    assert (
        int(frozen["true_negative"])
        + int(frozen["false_positive"])
        + hit_count
        == 18_044
    )

    rankings = tables["final_test_ranking_metrics.csv"]
    assert len(rankings) == 9
    assert {float(row["ranking_fraction"]) for row in rankings} == {0.05, 0.10, 0.20}
    assert all("Fractional" in row["tie_handling"] for row in rankings)

    calibration = tables["final_test_calibration_bins.csv"]
    assert {row["family"] for row in calibration} == set(metrics)
    for family in metrics:
        assert sum(
            int(row["observation_count"])
            for row in calibration
            if row["family"] == family
        ) == 18_044

    bootstrap = tables["final_test_bootstrap_intervals.csv"]
    assert len(bootstrap) == 6
    assert all(int(row["bootstrap_replicates"]) == 500 for row in bootstrap)
    assert all(int(row["random_state"]) == 42 for row in bootstrap)
    assert all(
        float(row["percentile_95_lower"]) <= float(row["percentile_95_upper"])
        for row in bootstrap
    )
    assert len(tables["final_test_validation_comparison.csv"]) == 21
    assert len(tables["final_test_permutation_importance.csv"]) == 35

    manifest = tables["final_test_figure_manifest.csv"]
    assert len(manifest) == 6
    for row in manifest:
        assert row["scope"] == "Frozen models on untouched 2024 final test"
        assert int(row["dpi"]) == 300
        path = REPORTS_DIR / "figures" / row["figure"]
        assert path.exists() and path.stat().st_size > 20_000
        with Image.open(path) as image:
            assert image.width >= 1_500 and image.height >= 1_200
            dpi = image.info.get("dpi", (0, 0))
            assert 295 <= dpi[0] <= 305 and 295 <= dpi[1] <= 305

    summary = (REPORTS_DIR / "final_evaluation_summary.md").read_text(
        encoding="utf-8"
    )
    assert "No model, feature, target, or threshold was changed" in summary
    assert "not optimized on 2024" in summary
    print(
        "Phase 7 outputs validated: immutable inputs, complete 2024 results, "
        "frozen threshold, uncertainty, calibration, ranking, and figures."
    )


if __name__ == "__main__":
    main()
