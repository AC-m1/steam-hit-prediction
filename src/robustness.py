"""Phase 8 robustness analyses secondary to the locked primary evaluation."""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any, Callable

MPL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE
from src.data_profiling import write_csv
from src.final_evaluation import frozen_input_hashes
from src.modeling import (
    MODEL_COLORS,
    build_fitted_pipeline,
    candidate_specs,
    configure_style,
    evaluate_probabilities,
    positive_probabilities,
    save_figure,
)
from src.preprocessing import PreparedSplit, read_prepared_split
from src.research_design import (
    DesignRecord,
    TargetDefinition,
    is_primary_population,
    load_design_records,
    split_name,
)


LOGGER = logging.getLogger(__name__)
PRIMARY_TARGET_ID = "owner_lower_ge_100k"
OWNERSHIP_TARGET_IDS = (
    "owner_lower_ge_20k",
    "owner_lower_ge_50k",
    PRIMARY_TARGET_ID,
    "owner_lower_ge_200k",
)
ALTERNATIVE_OUTCOME_IDS = (
    "review_volume_train_q90",
    "peak_ccu_train_q90",
    "revenue_proxy_train_q90",
)
SENSITIVITY_IDS = (
    "primary_population",
    "exclude_owner_zero_zero",
    "exclude_all_possible_non_game_flags",
    "release_year_2015_or_later",
    "exclude_explicit_free_to_play_genre",
)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_frozen_target_definitions(path: Path) -> dict[str, TargetDefinition]:
    """Read one definition per ID from the Phase 3 pre-test evidence."""
    definitions: dict[str, TargetDefinition] = {}
    for row in read_csv_rows(path):
        definition_id = row["definition_id"]
        operator = ">=" if ">=" in row["rule"] else ">"
        candidate = TargetDefinition(
            definition_id=definition_id,
            measure=row["measure"],
            operator=operator,
            threshold=float(row["threshold"]),
            threshold_source=row["threshold_source"],
            intended_role=row["intended_role"],
            business_interpretation=row["business_interpretation"],
        )
        existing = definitions.get(definition_id)
        if existing is not None and existing != candidate:
            raise AssertionError(f"Inconsistent frozen definition: {definition_id}")
        definitions[definition_id] = candidate
    required = set(OWNERSHIP_TARGET_IDS) | set(ALTERNATIVE_OUTCOME_IDS)
    if not required.issubset(definitions):
        raise AssertionError(f"Missing frozen target definitions: {required - definitions.keys()}")
    return definitions


def prepared_with_target(
    split: PreparedSplit,
    labels: np.ndarray,
    name: str,
    mask: np.ndarray | None = None,
) -> PreparedSplit:
    """Return an aligned prepared split with replacement labels and optional rows."""
    labels = np.asarray(labels, dtype=np.int8)
    if labels.shape != (len(split.app_ids),):
        raise ValueError("Replacement labels do not align with the prepared split")
    selected = np.ones(len(labels), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if selected.shape != labels.shape:
        raise ValueError("Sensitivity mask does not align with the prepared split")
    indices = np.flatnonzero(selected)
    return PreparedSplit(
        name=name,
        app_ids=[split.app_ids[index] for index in indices],
        release_dates=[split.release_dates[index] for index in indices],
        X=split.X[selected],
        y=labels[selected],
        input_columns=split.input_columns,
    )


def align_records(
    split: PreparedSplit, records_by_app_id: dict[str, DesignRecord]
) -> list[DesignRecord]:
    missing = [app_id for app_id in split.app_ids if app_id not in records_by_app_id]
    if missing:
        raise AssertionError(f"Prepared split has {len(missing)} AppIDs absent from design data")
    records = [records_by_app_id[app_id] for app_id in split.app_ids]
    if any(split_name(record) not in split.name for record in records):
        raise AssertionError(f"Release-year role mismatch in {split.name}")
    return records


def labels_for_definition(
    definition: TargetDefinition, records: list[DesignRecord]
) -> np.ndarray:
    return np.asarray([definition.is_hit(record) for record in records], dtype=np.int8)


def sensitivity_mask(
    sensitivity_id: str, records: list[DesignRecord]
) -> np.ndarray:
    predicates: dict[str, Callable[[DesignRecord], bool]] = {
        "primary_population": lambda record: True,
        "exclude_owner_zero_zero": lambda record: not (
            record.owner_lower == 0 and record.owner_upper == 0
        ),
        "exclude_all_possible_non_game_flags": lambda record: not record.possible_non_game,
        "release_year_2015_or_later": lambda record: record.release_date.year >= 2015,
        "exclude_explicit_free_to_play_genre": lambda record: not record.free_to_play_genre,
    }
    try:
        predicate = predicates[sensitivity_id]
    except KeyError as error:
        raise ValueError(f"Unknown sensitivity: {sensitivity_id}") from error
    return np.asarray([predicate(record) for record in records], dtype=bool)


def metric_fields(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    metrics = evaluate_probabilities(y_true, probability, threshold=0.5)
    retained = (
        "observation_count",
        "positive_count",
        "prevalence",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "precision_at_10pct",
        "recall_at_10pct",
        "lift_at_10pct",
    )
    result = {
        key: round(value, 8) if isinstance(value, float) else value
        for key, value in metrics.items()
        if key in retained
    }
    prevalence = float(metrics["prevalence"])
    result["pr_auc_skill"] = round(
        (float(metrics["pr_auc"]) - prevalence) / (1 - prevalence), 8
    )
    return result


def selected_spec() -> Any:
    return next(spec for spec in candidate_specs() if spec.candidate_id == "hgb_leaf_31")


def target_robustness_rows(
    definitions: dict[str, TargetDefinition],
    target_ids: tuple[str, ...],
    train: PreparedSplit,
    validation: PreparedSplit,
    final_test: PreparedSplit,
    records: dict[str, list[DesignRecord]],
    primary_pipeline: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for definition_id in target_ids:
        definition = definitions[definition_id]
        train_y = labels_for_definition(definition, records["train"])
        if definition_id == PRIMARY_TARGET_ID:
            pipeline = primary_pipeline
            fit_role = "Locked Phase 7 pipeline"
        else:
            fit_train = prepared_with_target(train, train_y, f"train_{definition_id}")
            pipeline = build_fitted_pipeline(selected_spec(), fit_train)
            fit_role = "Fixed selected architecture refitted; no tuning"
        LOGGER.info("Target robustness fitted: %s", definition_id)
        for evaluation_name, split, record_key in (
            ("validation_2023", validation, "validation"),
            ("final_test_2024", final_test, "final_test"),
        ):
            y_true = labels_for_definition(definition, records[record_key])
            probability = positive_probabilities(pipeline, split.X)
            rows.append(
                {
                    "definition_id": definition_id,
                    "measure": definition.measure,
                    "rule": f"{definition.measure} {definition.operator} {definition.threshold:g}",
                    "intended_role": definition.intended_role,
                    "business_interpretation": definition.business_interpretation,
                    "threshold_source": definition.threshold_source,
                    "model_fit_role": fit_role,
                    "training_count": len(train_y),
                    "training_positive_count": int(train_y.sum()),
                    "training_prevalence": round(float(train_y.mean()), 8),
                    "evaluation_split": evaluation_name,
                    **metric_fields(y_true, probability),
                }
            )
    return rows


def population_robustness_rows(
    train: PreparedSplit,
    validation: PreparedSplit,
    final_test: PreparedSplit,
    records: dict[str, list[DesignRecord]],
    primary_pipeline: Any,
) -> list[dict[str, Any]]:
    descriptions = {
        "primary_population": "Locked primary population and model",
        "exclude_owner_zero_zero": "Omit uncertain 0-0 ownership records from fitting and evaluation",
        "exclude_all_possible_non_game_flags": "Broad text-based product filter; expected false positives",
        "release_year_2015_or_later": "Fit on 2015-2022 only; evaluate full later cohorts",
        "exclude_explicit_free_to_play_genre": "Paid-oriented genre subset, not a current-price filter",
    }
    rows: list[dict[str, Any]] = []
    for sensitivity_id in SENSITIVITY_IDS:
        train_mask = sensitivity_mask(sensitivity_id, records["train"])
        if sensitivity_id == "primary_population":
            pipeline = primary_pipeline
            fit_role = "Locked Phase 7 pipeline"
        else:
            fit_train = prepared_with_target(
                train,
                np.asarray(train.y, dtype=np.int8),
                f"train_{sensitivity_id}",
                train_mask,
            )
            pipeline = build_fitted_pipeline(selected_spec(), fit_train)
            fit_role = "Fixed selected architecture refitted; no tuning"
        LOGGER.info("Population robustness fitted: %s", sensitivity_id)
        for evaluation_name, split, record_key in (
            ("validation_2023", validation, "validation"),
            ("final_test_2024", final_test, "final_test"),
        ):
            if sensitivity_id == "release_year_2015_or_later":
                evaluation_mask = np.ones(len(split.app_ids), dtype=bool)
            else:
                evaluation_mask = sensitivity_mask(
                    sensitivity_id, records[record_key]
                )
            evaluation = prepared_with_target(
                split,
                np.asarray(split.y, dtype=np.int8),
                f"{split.name}_{sensitivity_id}",
                evaluation_mask,
            )
            probability = positive_probabilities(pipeline, evaluation.X)
            rows.append(
                {
                    "sensitivity_id": sensitivity_id,
                    "description": descriptions[sensitivity_id],
                    "model_fit_role": fit_role,
                    "training_count": int(train_mask.sum()),
                    "training_positive_count": int(np.asarray(train.y)[train_mask].sum()),
                    "training_prevalence": round(
                        float(np.asarray(train.y)[train_mask].mean()), 8
                    ),
                    "evaluation_split": evaluation_name,
                    "evaluation_excluded_count": int(len(split.app_ids) - evaluation_mask.sum()),
                    **metric_fields(np.asarray(evaluation.y), probability),
                }
            )
    return rows


def combine_splits(first: PreparedSplit, second: PreparedSplit) -> PreparedSplit:
    if first.input_columns != second.input_columns or first.y is None or second.y is None:
        raise AssertionError("Development splits cannot be combined safely")
    return PreparedSplit(
        name="development_2010_2023",
        app_ids=[*first.app_ids, *second.app_ids],
        release_dates=[*first.release_dates, *second.release_dates],
        X=np.vstack((first.X, second.X)),
        y=np.concatenate((first.y, second.y)),
        input_columns=first.input_columns,
    )


def validation_design_rows(
    train: PreparedSplit,
    validation: PreparedSplit,
    primary_pipeline: Any,
) -> list[dict[str, Any]]:
    temporal_probability = positive_probabilities(primary_pipeline, validation.X)
    rows = [
        {
            "validation_design": "temporal_2023",
            "training_period": "2010-2022",
            "evaluation_period": "2023",
            "secondary_status": "Primary development validation design",
            "training_count": len(train.app_ids),
            "training_positive_count": int(np.asarray(train.y).sum()),
            "evaluation_year_min": 2023,
            "evaluation_year_max": 2023,
            **metric_fields(np.asarray(validation.y), temporal_probability),
        }
    ]
    development = combine_splits(train, validation)
    indices = np.arange(len(development.app_ids))
    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=len(validation.app_ids),
        stratify=development.y,
        random_state=RANDOM_STATE,
    )
    random_train_mask = np.zeros(len(indices), dtype=bool)
    random_train_mask[train_indices] = True
    random_holdout_mask = np.zeros(len(indices), dtype=bool)
    random_holdout_mask[holdout_indices] = True
    random_train = prepared_with_target(
        development,
        np.asarray(development.y),
        "random_train_2010_2023",
        random_train_mask,
    )
    random_holdout = prepared_with_target(
        development,
        np.asarray(development.y),
        "random_holdout_2010_2023",
        random_holdout_mask,
    )
    pipeline = build_fitted_pipeline(selected_spec(), random_train)
    probability = positive_probabilities(pipeline, random_holdout.X)
    holdout_years = [int(value[:4]) for value in random_holdout.release_dates]
    rows.append(
        {
            "validation_design": "random_stratified_2010_2023",
            "training_period": "Random 60,430 of 2010-2023",
            "evaluation_period": "Random 13,286 of 2010-2023",
            "secondary_status": "Secondary diagnostic; mixes release eras",
            "training_count": len(random_train.app_ids),
            "training_positive_count": int(np.asarray(random_train.y).sum()),
            "evaluation_year_min": min(holdout_years),
            "evaluation_year_max": max(holdout_years),
            **metric_fields(np.asarray(random_holdout.y), probability),
        }
    )
    LOGGER.info("Random-versus-temporal diagnostic complete")
    return rows


def plot_target_results(
    rows: list[dict[str, Any]], output_path: Path, title: str
) -> None:
    final_rows = [row for row in rows if row["evaluation_split"] == "final_test_2024"]
    labels = [row["definition_id"].replace("owner_lower_ge_", "≥") for row in final_rows]
    x = np.arange(len(final_rows))
    configure_style()
    fig, axis = plt.subplots(figsize=(9, 5.5))
    width = 0.36
    axis.bar(
        x - width / 2,
        [row["prevalence"] for row in final_rows],
        width,
        label="Target prevalence",
        color="#9CA3AF",
    )
    axis.bar(
        x + width / 2,
        [row["pr_auc"] for row in final_rows],
        width,
        label="PR-AUC",
        color=MODEL_COLORS["hist_gradient_boosting"],
    )
    axis.set_xticks(x, labels)
    axis.set_xlabel("Estimated-owner lower-bound target")
    axis.set_ylabel("Proportion / score")
    axis.set_title(title)
    axis.grid(axis="y")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_alternative_outcomes(rows: list[dict[str, Any]], output_path: Path) -> None:
    final_rows = [row for row in rows if row["evaluation_split"] == "final_test_2024"]
    labels = [
        {
            "review_volume_train_q90": "Review volume",
            "peak_ccu_train_q90": "Peak CCU",
            "revenue_proxy_train_q90": "Gross-revenue proxy",
        }[row["definition_id"]]
        for row in final_rows
    ]
    x = np.arange(len(final_rows))
    configure_style()
    fig, axis = plt.subplots(figsize=(9, 5.5))
    width = 0.36
    axis.bar(x - width / 2, [row["prevalence"] for row in final_rows], width, label="Outcome prevalence", color="#9CA3AF")
    axis.bar(x + width / 2, [row["pr_auc"] for row in final_rows], width, label="PR-AUC", color="#7C3AED")
    axis.set_xticks(x, labels)
    axis.set_ylabel("Proportion / score")
    axis.set_title("Fixed architecture across alternative 2024 success outcomes")
    axis.grid(axis="y")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_population_results(rows: list[dict[str, Any]], output_path: Path) -> None:
    final_rows = [row for row in rows if row["evaluation_split"] == "final_test_2024"]
    labels = [
        {
            "primary_population": "Primary",
            "exclude_owner_zero_zero": "Exclude 0-0",
            "exclude_all_possible_non_game_flags": "Broad game filter",
            "release_year_2015_or_later": "Train 2015+",
            "exclude_explicit_free_to_play_genre": "Exclude F2P",
        }[row["sensitivity_id"]]
        for row in final_rows
    ]
    x = np.arange(len(final_rows))
    configure_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5))
    left.bar(x, [row["pr_auc"] for row in final_rows], color="#0F766E")
    left.set_xticks(x, labels, rotation=20, ha="right")
    left.set_ylabel("PR-AUC")
    left.set_title("Final-test ranking quality")
    left.grid(axis="y")
    right.bar(x, [row["lift_at_10pct"] for row in final_rows], color="#2563EB")
    right.axhline(1, color="#6B7280", linestyle="--")
    right.set_xticks(x, labels, rotation=20, ha="right")
    right.set_ylabel("Lift at 10%")
    right.set_title("Final-test business lift")
    right.grid(axis="y")
    fig.suptitle("Population and training-window robustness", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, output_path)


def plot_validation_design(rows: list[dict[str, Any]], output_path: Path) -> None:
    labels = ["Temporal 2023", "Random 2010-2023"]
    metrics = ("pr_auc_skill", "roc_auc", "lift_at_10pct")
    titles = ("PR-AUC skill", "ROC-AUC", "Lift at 10%")
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    colors = ["#0F766E", "#F97316"]
    for axis, metric, title in zip(axes, metrics, titles):
        axis.bar(labels, [row[metric] for row in rows], color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y")
    fig.suptitle("Temporal validation versus secondary random holdout", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, output_path)


def write_robustness_summary(
    path: Path,
    target_rows: list[dict[str, Any]],
    outcome_rows: list[dict[str, Any]],
    population_rows: list[dict[str, Any]],
    design_rows: list[dict[str, Any]],
) -> None:
    final_targets = {
        row["definition_id"]: row
        for row in target_rows
        if row["evaluation_split"] == "final_test_2024"
    }
    final_outcomes = {
        row["definition_id"]: row
        for row in outcome_rows
        if row["evaluation_split"] == "final_test_2024"
    }
    final_populations = {
        row["sensitivity_id"]: row
        for row in population_rows
        if row["evaluation_split"] == "final_test_2024"
    }
    temporal, random = design_rows
    text = f"""# Phase 8 robustness analysis

This is a reproducible engineering record, not submission-ready report prose. Every analysis is secondary to the locked Phase 7 primary result. The selected 31-leaf architecture was reused without hyperparameter or threshold tuning.

## Alternative ownership thresholds

- Final-test PR-AUC is {float(final_targets['owner_lower_ge_20k']['pr_auc']):.4f} for the 20,000 lower-bound target, {float(final_targets['owner_lower_ge_50k']['pr_auc']):.4f} at 50,000, {float(final_targets[PRIMARY_TARGET_ID]['pr_auc']):.4f} at the primary 100,000 boundary, and {float(final_targets['owner_lower_ge_200k']['pr_auc']):.4f} at 200,000.
- Each non-primary target refits the fixed architecture on 2010-2022 labels defined before final evaluation. Different targets have different prevalence and business meaning, so their PR-AUC values are not directly interchangeable.

## Alternative outcomes

- Final-test PR-AUC is {float(final_outcomes['review_volume_train_q90']['pr_auc']):.4f} for the training-derived high-review target and {float(final_outcomes['peak_ccu_train_q90']['pr_auc']):.4f} for the high-Peak-CCU target.
- The estimated gross-revenue proxy variant has PR-AUC {float(final_outcomes['revenue_proxy_train_q90']['pr_auc']):.4f}. It combines current snapshot price with an ownership midpoint and is not actual revenue.

## Population and time-window checks

- Primary final-test PR-AUC/lift are {float(final_populations['primary_population']['pr_auc']):.4f}/{float(final_populations['primary_population']['lift_at_10pct']):.2f}. Excluding `0 - 0` records gives {float(final_populations['exclude_owner_zero_zero']['pr_auc']):.4f}/{float(final_populations['exclude_owner_zero_zero']['lift_at_10pct']):.2f}; the broad possible-non-game filter gives {float(final_populations['exclude_all_possible_non_game_flags']['pr_auc']):.4f}/{float(final_populations['exclude_all_possible_non_game_flags']['lift_at_10pct']):.2f}; and the paid-oriented subset gives {float(final_populations['exclude_explicit_free_to_play_genre']['pr_auc']):.4f}/{float(final_populations['exclude_explicit_free_to_play_genre']['lift_at_10pct']):.2f}.
- Training only on 2015-2022 gives final-test PR-AUC {float(final_populations['release_year_2015_or_later']['pr_auc']):.4f} and lift {float(final_populations['release_year_2015_or_later']['lift_at_10pct']):.2f}.

## Validation-design diagnostic

- The fixed temporal 2023 validation has PR-AUC {float(temporal['pr_auc']):.4f} at {100 * float(temporal['prevalence']):.2f}% prevalence (prevalence-adjusted PR-AUC skill {float(temporal['pr_auc_skill']):.4f}). The stratified random holdout has PR-AUC {float(random['pr_auc']):.4f} at {100 * float(random['prevalence']):.2f}% prevalence (skill {float(random['pr_auc_skill']):.4f}).
- The random result is a secondary diagnostic that mixes release eras. Its higher positive prevalence also raises the no-skill PR-AUC baseline; even the adjusted skill and ROC-AUC remain more optimistic. It cannot replace the temporal estimate and may obscure deployment-time distribution shift.

## Interpretation boundary

- Robustness does not mean invariance: target definitions, subset membership, and outcome maturity change the estimand and prevalence.
- Scope filters use snapshot metadata and the broad non-game rule is known to include false positives. The `0 - 0` exclusion is an outcome-quality sensitivity, not a deployable pre-release filter.
- No Phase 8 result changes the frozen Phase 7 model or primary test result. All generated outcomes, including unfavorable ones, are retained under `reports/tables/`.
"""
    path.write_text(text, encoding="utf-8")


def validate_locked_inputs(
    raw_csv: Path,
    processed_dir: Path,
    tables_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> None:
    import json

    lock = json.loads(
        (reports_dir / "final_test_evaluation_lock.json").read_text(encoding="utf-8")
    )
    current = frozen_input_hashes(
        raw_csv,
        processed_dir / "final_test_features.csv",
        tables_dir / "model_selection.csv",
        models_dir,
    )
    if current != lock["frozen_input_sha256"]:
        raise AssertionError("Phase 7 frozen inputs changed before robustness analysis")


def run_robustness_analysis(
    raw_csv: Path,
    processed_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Run prespecified secondary analyses without altering Phase 7 artifacts."""
    validate_locked_inputs(
        raw_csv, processed_dir, tables_dir, models_dir, reports_dir
    )
    train = read_prepared_split(processed_dir / "train_prepared.csv")
    validation = read_prepared_split(processed_dir / "validation_prepared.csv")
    final_features = read_prepared_split(processed_dir / "final_test_features.csv")
    final_label_rows = read_csv_rows(processed_dir / "final_test_labels.csv")
    if [row["app_id"] for row in final_label_rows] != final_features.app_ids:
        raise AssertionError("Phase 7 labels no longer align with final-test features")
    final_test = prepared_with_target(
        final_features,
        np.asarray([int(row["target_hit"]) for row in final_label_rows], dtype=np.int8),
        "final_test",
    )
    records_by_app_id = {
        record.app_id: record
        for record in load_design_records(raw_csv)
        if is_primary_population(record)
    }
    if len(records_by_app_id) != 91_760:
        raise AssertionError("Primary design-record count changed")
    records = {
        "train": align_records(train, records_by_app_id),
        "validation": align_records(validation, records_by_app_id),
        "final_test": align_records(final_test, records_by_app_id),
    }
    primary_from_raw = labels_for_definition(
        load_frozen_target_definitions(
            tables_dir / "hit_definition_analysis.csv"
        )[PRIMARY_TARGET_ID],
        records["final_test"],
    )
    if not np.array_equal(primary_from_raw, final_test.y):
        raise AssertionError("Phase 8 raw primary labels differ from locked Phase 7 labels")

    definitions = load_frozen_target_definitions(
        tables_dir / "hit_definition_analysis.csv"
    )
    primary_pipeline = joblib.load(models_dir / "selected_model_pipeline.joblib")
    target_rows = target_robustness_rows(
        definitions,
        OWNERSHIP_TARGET_IDS,
        train,
        validation,
        final_test,
        records,
        primary_pipeline,
    )
    outcome_rows = target_robustness_rows(
        definitions,
        ALTERNATIVE_OUTCOME_IDS,
        train,
        validation,
        final_test,
        records,
        primary_pipeline,
    )
    population_rows = population_robustness_rows(
        train, validation, final_test, records, primary_pipeline
    )
    design_rows = validation_design_rows(train, validation, primary_pipeline)

    outputs = {
        "robustness_target_thresholds.csv": target_rows,
        "robustness_alternative_outcomes.csv": outcome_rows,
        "robustness_population_subsets.csv": population_rows,
        "robustness_validation_design.csv": design_rows,
    }
    for filename, rows in outputs.items():
        write_csv(tables_dir / filename, list(rows[0].keys()), rows)

    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_target_results(
        target_rows,
        figures_dir / "robustness_target_thresholds.png",
        "Fixed architecture across 2024 ownership thresholds",
    )
    plot_alternative_outcomes(
        outcome_rows, figures_dir / "robustness_alternative_outcomes.png"
    )
    plot_population_results(
        population_rows, figures_dir / "robustness_population_subsets.png"
    )
    plot_validation_design(
        design_rows, figures_dir / "robustness_validation_design.png"
    )
    figure_rows = [
        {
            "figure": filename,
            "purpose": purpose,
            "scope": "Secondary Phase 8 robustness; does not replace locked primary result",
            "dpi": 300,
        }
        for filename, purpose in (
            ("robustness_target_thresholds.png", "Alternative ownership target comparison"),
            ("robustness_alternative_outcomes.png", "Alternative success outcome comparison"),
            ("robustness_population_subsets.png", "Population and training-window sensitivity"),
            ("robustness_validation_design.png", "Temporal versus random validation diagnostic"),
        )
    ]
    write_csv(
        tables_dir / "robustness_figure_manifest.csv",
        list(figure_rows[0].keys()),
        figure_rows,
    )
    write_robustness_summary(
        reports_dir / "robustness_summary.md",
        target_rows,
        outcome_rows,
        population_rows,
        design_rows,
    )
    primary_final = next(
        row
        for row in target_rows
        if row["definition_id"] == PRIMARY_TARGET_ID
        and row["evaluation_split"] == "final_test_2024"
    )
    return {
        "target_variants": len(OWNERSHIP_TARGET_IDS),
        "alternative_outcomes": len(ALTERNATIVE_OUTCOME_IDS),
        "population_variants": len(SENSITIVITY_IDS),
        "primary_pr_auc": primary_final["pr_auc"],
    }
