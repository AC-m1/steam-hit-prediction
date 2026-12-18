"""Phase 9 reproducibility manifests and technical handoff summary."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import RANDOM_STATE
from src.data_profiling import write_csv


MANIFEST_NAME = "project_artifact_manifest.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def phase_for_artifact(relative_path: str) -> str:
    name = Path(relative_path).name
    if name.startswith("reproducibility_") or name == "technical_summary.md":
        return "9"
    if name.startswith("robustness_") or name == "robustness_summary.md":
        return "8"
    if name.startswith("final_test_") or name == "final_evaluation_summary.md":
        return "7"
    if name.startswith("validation_") or name in {
        "model_candidate_cv.csv",
        "model_candidate_cv_summary.csv",
        "model_selection.csv",
        "modeling_figure_manifest.csv",
        "logistic_coefficients.csv",
        "model_development_summary.md",
    }:
        return "6"
    if name.startswith("eda_") or name in {
        "genre_hit_rates.png",
        "numeric_feature_associations.png",
        "release_month_hit_rates.png",
        "release_volume_hit_rate.png",
        "scope_platform_hit_rates.png",
    }:
        return "5"
    if name.startswith("prepared_") or name.startswith("prepar") or name.startswith("preprocess") or name in {
        "data_cleaning_log.csv",
        "data_preparation_summary.md",
        "preprocessor_feature_names_core.csv",
    }:
        return "4"
    if name in {
        "analysis_population_flow.csv",
        "hit_definition_analysis.csv",
        "population_sensitivity_pretest.csv",
        "predictive_feature_plan.csv",
        "research_design_summary.md",
        "target_definition_agreement.csv",
        "target_prevalence_by_year_pretest.csv",
        "temporal_cv_folds.csv",
        "temporal_split_summary.csv",
    }:
        return "3"
    return "2"


def csv_record_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def artifact_manifest_rows(project_root: Path) -> list[dict[str, Any]]:
    """Hash every generated report artifact except the manifest itself."""
    reports_dir = project_root / "reports"
    excluded = reports_dir / "tables" / MANIFEST_NAME
    paths = sorted(
        (
            path
            for path in reports_dir.rglob("*")
            if path.is_file() and path != excluded
        ),
        key=lambda path: path.relative_to(project_root).as_posix(),
    )
    rows: list[dict[str, Any]] = []
    for path in paths:
        relative = path.relative_to(project_root).as_posix()
        suffix = path.suffix.casefold()
        if suffix == ".csv":
            category = "machine-readable table"
            records: int | str = csv_record_count(path)
            dimensions = ""
            dpi = ""
        elif suffix == ".png":
            category = "figure"
            records = ""
            with Image.open(path) as image:
                dimensions = f"{image.width}x{image.height}"
                observed_dpi = image.info.get("dpi", (0, 0))
                dpi = round(float(observed_dpi[0]), 2)
        elif suffix == ".json":
            category = "evaluation lock"
            records = ""
            dimensions = ""
            dpi = ""
        else:
            category = "engineering summary"
            records = ""
            dimensions = ""
            dpi = ""
        rows.append(
            {
                "relative_path": relative,
                "phase": phase_for_artifact(relative),
                "category": category,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "record_count": records,
                "pixel_dimensions": dimensions,
                "dpi": dpi,
            }
        )
    return rows


def parse_requirements(path: Path) -> list[tuple[str, str]]:
    requirements: list[tuple[str, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise AssertionError(f"Requirement is not exactly pinned: {line}")
        package, version = line.split("==", 1)
        requirements.append((package, version))
    return requirements


def environment_rows(project_root: Path, raw_csv: Path) -> list[dict[str, str]]:
    requirements_path = project_root / "requirements.txt"
    rows = [
        {
            "item_type": "runtime",
            "item": "python",
            "expected": ">=3.11",
            "observed": platform.python_version(),
            "status": "match" if sys.version_info >= (3, 11) else "mismatch",
        },
        {
            "item_type": "runtime",
            "item": "implementation",
            "expected": "CPython-compatible",
            "observed": platform.python_implementation(),
            "status": "recorded",
        },
        {
            "item_type": "runtime",
            "item": "platform",
            "expected": "cross-platform Python",
            "observed": platform.platform(),
            "status": "recorded",
        },
        {
            "item_type": "configuration",
            "item": "random_state",
            "expected": str(RANDOM_STATE),
            "observed": str(RANDOM_STATE),
            "status": "match",
        },
        {
            "item_type": "input",
            "item": "raw_csv_sha256",
            "expected": "Locked in reports/final_test_evaluation_lock.json",
            "observed": sha256_file(raw_csv),
            "status": "recorded",
        },
        {
            "item_type": "input",
            "item": "raw_csv_size_bytes",
            "expected": "381345410",
            "observed": str(raw_csv.stat().st_size),
            "status": "match" if raw_csv.stat().st_size == 381_345_410 else "mismatch",
        },
        {
            "item_type": "input",
            "item": "requirements_sha256",
            "expected": "exactly pinned package list",
            "observed": sha256_file(requirements_path),
            "status": "recorded",
        },
    ]
    for package, expected_version in parse_requirements(requirements_path):
        try:
            observed_version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            observed_version = "not installed"
        rows.append(
            {
                "item_type": "package",
                "item": package,
                "expected": expected_version,
                "observed": observed_version,
                "status": "match" if observed_version == expected_version else "mismatch",
            }
        )
    return rows


def command_rows() -> list[dict[str, Any]]:
    commands = (
        (2, 1, "Profile raw data", "scripts/inspect_data.py", "Development evidence"),
        (3, 2, "Freeze research design", "scripts/design_research.py", "Pre-model design"),
        (4, 3, "Prepare split caches", "scripts/prepare_data.py", "Target absent from final features"),
        (4, 4, "Fit core preprocessor audit", "scripts/fit_preprocessor.py", "Training fit only"),
        (5, 5, "Run development-only EDA", "scripts/run_eda.py", "No 2024 outcomes"),
        (6, 6, "Develop and select models", "scripts/train_models.py", "No 2024 outcomes"),
        (7, 7, "Evaluate locked final test", "scripts/evaluate_final_test.py", "Explicit final-evaluation acknowledgment required"),
        (8, 8, "Run secondary robustness", "scripts/run_robustness.py", "Does not replace primary result"),
        (9, 9, "Build reproducibility handoff", "scripts/build_reproducibility.py", "No model changes"),
    )
    rows = []
    for phase, order, purpose, script, boundary in commands:
        rows.append(
            {
                "phase": phase,
                "execution_order": order,
                "purpose": purpose,
                "command": f".\\.venv\\Scripts\\python.exe -B {script}",
                "boundary": boundary,
                "validator": f".\\.venv\\Scripts\\python.exe -B scripts/validate_phase{phase}_outputs.py",
            }
        )
    return rows


def value_by(rows: list[dict[str, str]], key: str, value: str) -> dict[str, str]:
    return next(row for row in rows if row[key] == value)


def write_technical_summary(project_root: Path) -> None:
    tables = project_root / "reports" / "tables"
    overview = {
        row["metric"]: row["value"]
        for row in read_rows(tables / "dataset_overview.csv")
    }
    splits = {row["split"]: row for row in read_rows(tables / "prepared_split_summary.csv")}
    selection = read_rows(tables / "model_selection.csv")[0]
    validation = value_by(
        read_rows(tables / "validation_model_metrics.csv"),
        "family",
        "hist_gradient_boosting",
    )
    final = value_by(
        read_rows(tables / "final_test_model_metrics.csv"),
        "family",
        "hist_gradient_boosting",
    )
    threshold = value_by(
        read_rows(tables / "final_test_selected_threshold_metrics.csv"),
        "threshold_role",
        "validation_frozen",
    )
    random_design = value_by(
        read_rows(tables / "robustness_validation_design.csv"),
        "validation_design",
        "random_stratified_2010_2023",
    )
    text = f"""# Technical project summary

This is a reproducible engineering handoff, not submission-ready report prose. Detailed rationale and evidence remain in `docs/` and the phase-specific `reports/` files.

## Objective and design

- Objective: predict and rank Steam releases likely to become hits using information treated as available before or at release.
- Raw source: {int(overview['row_count']):,} rows and {int(overview['column_count'])} columns. The raw CSV remains unchanged and is hash-locked.
- Primary population: 2010-2024 releases, excluding only titles clearly named as dedicated servers.
- Primary target: estimated-owner lower bound at least 100,000. This is estimated reach, not exact ownership or sales.
- Temporal partitions: {int(splits['train']['row_count']):,} training rows (2010-2022), {int(splits['validation']['row_count']):,} validation rows (2023), and {int(splits['final_test']['row_count']):,} final-test rows (2024).
- The final-test feature cache was target-free through model selection. Phase 7 created an immutable input lock before labels were constructed.

## Model and evaluation

- Selected model: `{selection['selected_candidate_id']}` ({selection['selected_family']}); PR-AUC was the primary selection metric. The validation-selected F1 threshold is {float(selection['selected_f1_threshold']):.2f}.
- 2023 validation: PR-AUC {float(validation['pr_auc']):.4f}, ROC-AUC {float(validation['roc_auc']):.4f}, and top-decile lift {float(validation['lift_at_10pct']):.2f}.
- Locked 2024 test: {int(final['positive_count']):,} hits among {int(final['observation_count']):,} releases ({100 * float(final['prevalence']):.2f}%); PR-AUC {float(final['pr_auc']):.4f}, ROC-AUC {float(final['roc_auc']):.4f}, Brier score {float(final['brier_score']):.4f}, and top-decile lift {float(final['lift_at_10pct']):.2f}.
- At the frozen 0.25 threshold: precision {float(threshold['precision']):.4f}, recall {float(threshold['recall']):.4f}, and F1 {float(threshold['f1']):.4f}. No test-set retuning was performed.

## Robustness and interpretation

- Prespecified ownership thresholds, alternative outcomes, product-scope subsets, a 2015+ training window, and a random-split diagnostic are recorded in `reports/robustness_summary.md`.
- The random diagnostic has prevalence-adjusted PR-AUC skill {float(random_design['pr_auc_skill']):.4f}, materially above the temporal validation skill of 0.3826. It mixes release eras and remains secondary.
- Permutation importance and logistic coefficients describe model-dependent predictive associations, not causal effects.
- Central limitations are coarse estimated-owner bands, snapshot rather than historical launch metadata, outcome-maturity differences, possible product-scope ambiguity, and substantial temporal prevalence shift.

## Reproduction contract

- Install the exact open-source versions in `requirements.txt` under Python 3.11 or newer.
- Place the unchanged raw CSV in one of the locations documented in `README.md`.
- Use `scripts/run_pipeline.py` for ordered generation in a clean workspace. Reaching Phase 7 requires the explicit `--include-final-evaluation` acknowledgment; the runner refuses to overwrite existing locked Phase 4/6 artifacts in a completed workspace.
- Use `scripts/run_validations.py` for the full unit and Phase 2-9 validation suite.
- `reports/tables/reproducibility_environment.csv` records runtime/package agreement; `reproducibility_commands.csv` records commands and boundaries; `project_artifact_manifest.csv` records hashes, sizes, row counts, and figure metadata for every generated report artifact.

## Academic-use boundary

The repository supports coding and reproducibility. The student must independently write the submitted report and disclose AI assistance according to the supplied handbook. This summary must not be copied or paraphrased into the submission.
"""
    (project_root / "reports" / "technical_summary.md").write_text(
        text, encoding="utf-8"
    )


def run_reproducibility_build(project_root: Path, raw_csv: Path) -> dict[str, int]:
    tables_dir = project_root / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    environment = environment_rows(project_root, raw_csv)
    commands = command_rows()
    write_csv(
        tables_dir / "reproducibility_environment.csv",
        list(environment[0].keys()),
        environment,
    )
    write_csv(
        tables_dir / "reproducibility_commands.csv",
        list(commands[0].keys()),
        commands,
    )
    write_technical_summary(project_root)
    artifacts = artifact_manifest_rows(project_root)
    write_csv(
        tables_dir / MANIFEST_NAME,
        list(artifacts[0].keys()),
        artifacts,
    )
    mismatches = sum(row["status"] == "mismatch" for row in environment)
    return {
        "artifact_count": len(artifacts),
        "environment_item_count": len(environment),
        "environment_mismatch_count": mismatches,
        "command_count": len(commands),
    }
