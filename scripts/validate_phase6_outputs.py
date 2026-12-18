"""Validate Phase 6 temporal tuning, metrics, artifacts, and test isolation."""

import csv
import sys
from pathlib import Path

import joblib
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import REPORTS_DIR, TABLES_DIR  # noqa: E402


EXPECTED_TABLES = (
    "model_candidate_cv.csv",
    "model_candidate_cv_summary.csv",
    "validation_model_metrics.csv",
    "validation_threshold_sweep.csv",
    "validation_calibration_bins.csv",
    "logistic_coefficients.csv",
    "model_selection.csv",
    "modeling_figure_manifest.csv",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 6 output: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"Empty Phase 6 output: {path}")
    return rows


def main() -> None:
    tables = {name: read_rows(TABLES_DIR / name) for name in EXPECTED_TABLES}
    cv = tables["model_candidate_cv.csv"]
    assert len(cv) == 20
    assert {int(row["validation_year"]) for row in cv} == {2019, 2020, 2021, 2022}
    assert {int(row["fold"]) for row in cv} == {1, 2, 3, 4}
    assert all(int(row["training_end_year"]) < int(row["validation_year"]) for row in cv)
    assert all(int(row["validation_year"]) <= 2022 for row in cv)

    cv_summary = tables["model_candidate_cv_summary.csv"]
    assert len(cv_summary) == 5
    assert all(int(row["fold_count"]) == 4 for row in cv_summary)

    validation = {
        row["family"]: row for row in tables["validation_model_metrics.csv"]
    }
    assert set(validation) == {"dummy", "logistic", "hist_gradient_boosting"}
    for row in validation.values():
        assert int(row["observation_count"]) == 13_286
        assert int(row["positive_count"]) == 627
        assert row["evaluation_scope"] == "2023 validation only"
    assert abs(float(validation["dummy"]["lift_at_10pct"]) - 1.0) < 1e-8
    assert float(validation["hist_gradient_boosting"]["pr_auc"]) > float(
        validation["logistic"]["pr_auc"]
    ) > float(validation["dummy"]["pr_auc"])

    thresholds = tables["validation_threshold_sweep.csv"]
    assert len(thresholds) == 19
    selection = tables["model_selection.csv"]
    assert len(selection) == 1
    selected = selection[0]
    assert selected["selected_family"] == "hist_gradient_boosting"
    assert selected["selected_candidate_id"] == "hgb_leaf_31"
    assert selected["selected_f1_threshold"] == "0.25"
    assert selected["final_test_status"] == "Untouched; not loaded in Phase 6"
    best_threshold = max(
        thresholds,
        key=lambda row: (float(row["f1"]), float(row["precision"]), float(row["threshold"])),
    )
    assert best_threshold["threshold"] == selected["selected_f1_threshold"]

    coefficients = tables["logistic_coefficients.csv"]
    assert len(coefficients) == 295
    assert all("x0" not in row["feature"] for row in coefficients)
    assert all("not causal" in row["interpretation"] for row in coefficients)

    calibration = tables["validation_calibration_bins.csv"]
    assert {row["family"] for row in calibration} == set(validation)
    assert sum(
        int(row["observation_count"])
        for row in calibration
        if row["family"] == "dummy"
    ) == 13_286
    assert len([row for row in calibration if row["family"] == "dummy"]) == 1

    model_dir = PROJECT_ROOT / "models"
    expected_models = (
        "dummy_pipeline.joblib",
        "logistic_pipeline.joblib",
        "hist_gradient_boosting_pipeline.joblib",
        "selected_model_pipeline.joblib",
    )
    for filename in expected_models:
        path = model_dir / filename
        assert path.exists() and path.stat().st_size > 10_000
    selected_pipeline = joblib.load(model_dir / "selected_model_pipeline.joblib")
    assert selected_pipeline.named_steps["classifier"].__class__.__name__ == "HistGradientBoostingClassifier"

    manifest = tables["modeling_figure_manifest.csv"]
    assert len(manifest) == 3
    for row in manifest:
        assert row["scope"] == "2023 validation only; no 2024 outcomes"
        assert int(row["dpi"]) == 300
        path = REPORTS_DIR / "figures" / row["figure"]
        assert path.exists() and path.stat().st_size > 20_000
        with Image.open(path) as image:
            assert image.width >= 1_800 and image.height >= 1_200
            dpi = image.info.get("dpi", (0, 0))
            assert 295 <= dpi[0] <= 305 and 295 <= dpi[1] <= 305

    summary = (REPORTS_DIR / "model_development_summary.md").read_text(
        encoding="utf-8"
    )
    assert "No final-test feature cache or 2024 outcome was read" in summary
    print(
        "Phase 6 outputs validated: expanding-window tuning, validation metrics, "
        "tie-aware lift, frozen threshold, model artifacts, figures, and test isolation."
    )


if __name__ == "__main__":
    main()
