"""One-time Phase 7 evaluation of frozen models on the 2024 temporal test."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MPL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import FINAL_TEST_YEAR, RANDOM_STATE
from src.data_loading import open_csv_rows
from src.data_profiling import RELEASE_DATE_FORMAT, write_csv
from src.data_preparation import construct_primary_target
from src.modeling import (
    MODEL_COLORS,
    calibration_rows,
    configure_style,
    evaluate_probabilities,
    positive_probabilities,
    ranking_metrics,
    save_figure,
)
from src.preprocessing import PreparedSplit, read_prepared_split


FROZEN_THRESHOLD = 0.25
BOOTSTRAP_REPLICATES = 500
LOGGER = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def frozen_input_hashes(
    raw_csv: Path, final_features: Path, selection_path: Path, models_dir: Path
) -> dict[str, str]:
    paths = {
        "raw_csv": raw_csv,
        "final_test_features": final_features,
        "model_selection": selection_path,
        "dummy_pipeline": models_dir / "dummy_pipeline.joblib",
        "logistic_pipeline": models_dir / "logistic_pipeline.joblib",
        "hist_gradient_boosting_pipeline": models_dir
        / "hist_gradient_boosting_pipeline.joblib",
        "selected_model_pipeline": models_dir / "selected_model_pipeline.joblib",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Frozen Phase 7 input is missing: {missing}")
    return {name: sha256_file(path) for name, path in paths.items()}


def create_or_validate_evaluation_lock(
    lock_path: Path,
    raw_csv: Path,
    final_features: Path,
    selection_path: Path,
    models_dir: Path,
) -> dict[str, Any]:
    """Write the immutable evaluation lock before reading final outcomes."""
    selection_rows = read_rows(selection_path)
    if len(selection_rows) != 1:
        raise AssertionError("Expected one frozen model-selection row")
    selection = selection_rows[0]
    if (
        selection["selected_candidate_id"] != "hgb_leaf_31"
        or selection["selected_family"] != "hist_gradient_boosting"
        or float(selection["selected_f1_threshold"]) != FROZEN_THRESHOLD
    ):
        raise AssertionError("Frozen Phase 6 selection differs from the Phase 7 plan")
    hashes = frozen_input_hashes(
        raw_csv, final_features, selection_path, models_dir
    )
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing["frozen_input_sha256"] != hashes:
            raise AssertionError(
                "Frozen evaluation inputs changed after the test was unlocked"
            )
        return existing

    lock = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "One-time 2024 final temporal evaluation",
        "selected_candidate_id": selection["selected_candidate_id"],
        "selected_family": selection["selected_family"],
        "primary_metric": selection["primary_selection_metric"],
        "frozen_threshold": FROZEN_THRESHOLD,
        "target_rule": "Estimated owners lower bound >= 100000",
        "test_release_year": FINAL_TEST_YEAR,
        "post_unlock_rule": "Report all results; do not retune model, features, target, or threshold on 2024",
        "frozen_input_sha256": hashes,
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return lock


def extract_final_labels(
    raw_csv: Path, final_split: PreparedSplit, output_path: Path
) -> np.ndarray:
    """Construct 2024 labels after the evaluation lock has been created."""
    labels_by_app_id: dict[str, int] = {}
    with open_csv_rows(raw_csv) as source:
        for raw_row in source:
            values = dict(zip(source.header, raw_row))
            release_date = datetime.strptime(
                values["Release date"], RELEASE_DATE_FORMAT
            )
            if release_date.year != FINAL_TEST_YEAR:
                continue
            if "dedicated server" in values["Name"].casefold():
                continue
            app_id = values["AppID"].strip()
            if app_id in labels_by_app_id:
                raise AssertionError(f"Duplicate final-test AppID: {app_id}")
            labels_by_app_id[app_id] = construct_primary_target(
                values["Estimated owners"]
            )

    feature_ids = set(final_split.app_ids)
    if feature_ids != set(labels_by_app_id):
        missing = feature_ids - set(labels_by_app_id)
        extra = set(labels_by_app_id) - feature_ids
        raise AssertionError(
            f"Final feature/label AppIDs differ: missing={len(missing)}, extra={len(extra)}"
        )
    labels = np.asarray(
        [labels_by_app_id[app_id] for app_id in final_split.app_ids], dtype=np.int8
    )
    label_rows = [
        {"app_id": app_id, "target_hit": int(target)}
        for app_id, target in zip(final_split.app_ids, labels)
    ]
    write_csv(output_path, ["app_id", "target_hit"], label_rows)
    return labels


def bootstrap_metric_rows(
    y_true: np.ndarray,
    probability: np.ndarray,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> list[dict[str, Any]]:
    """Return deterministic percentile bootstrap intervals for key test metrics."""
    rng = np.random.default_rng(RANDOM_STATE)
    observed_ranking = ranking_metrics(y_true, probability, 0.10)
    observed = {
        "pr_auc": average_precision_score(y_true, probability),
        "roc_auc": roc_auc_score(y_true, probability),
        "brier_score": brier_score_loss(y_true, probability),
        "precision_at_10pct": observed_ranking["precision_at_10pct"],
        "recall_at_10pct": observed_ranking["recall_at_10pct"],
        "lift_at_10pct": observed_ranking["lift_at_10pct"],
    }
    samples = {metric: [] for metric in observed}
    count = len(y_true)
    for _ in range(replicates):
        indices = rng.integers(0, count, size=count)
        sampled_y = y_true[indices]
        sampled_probability = probability[indices]
        if sampled_y.min() == sampled_y.max():
            continue
        ranking = ranking_metrics(sampled_y, sampled_probability, 0.10)
        samples["pr_auc"].append(
            average_precision_score(sampled_y, sampled_probability)
        )
        samples["roc_auc"].append(roc_auc_score(sampled_y, sampled_probability))
        samples["brier_score"].append(
            brier_score_loss(sampled_y, sampled_probability)
        )
        for metric in (
            "precision_at_10pct",
            "recall_at_10pct",
            "lift_at_10pct",
        ):
            samples[metric].append(float(ranking[metric]))
    rows = []
    for metric, estimate in observed.items():
        values = np.asarray(samples[metric], dtype=float)
        rows.append(
            {
                "metric": metric,
                "estimate": round(float(estimate), 8),
                "bootstrap_replicates": len(values),
                "percentile_95_lower": round(float(np.quantile(values, 0.025)), 8),
                "percentile_95_upper": round(float(np.quantile(values, 0.975)), 8),
                "random_state": RANDOM_STATE,
            }
        )
    return rows


def ranking_rows(
    y_true: np.ndarray, probabilities: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    rows = []
    for family, probability in probabilities.items():
        for fraction in (0.05, 0.10, 0.20):
            metrics = ranking_metrics(y_true, probability, fraction)
            rows.append(
                {
                    "family": family,
                    "ranking_fraction": fraction,
                    "selected_count": metrics["selected_count"],
                    "expected_selected_hits": metrics[
                        "expected_selected_hits_at_10pct"
                    ],
                    "precision_at_fraction": round(
                        float(metrics["precision_at_10pct"]), 8
                    ),
                    "recall_at_fraction": round(
                        float(metrics["recall_at_10pct"]), 8
                    ),
                    "lift_at_fraction": round(float(metrics["lift_at_10pct"]), 8),
                    "tie_handling": "Fractional expected allocation at probability cutoff",
                }
            )
    return rows


def comparison_rows(
    validation_path: Path, final_metrics: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    validation = {row["family"]: row for row in read_rows(validation_path)}
    rows = []
    for test_row in final_metrics:
        family = test_row["family"]
        for metric in (
            "prevalence",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "precision_at_10pct",
            "recall_at_10pct",
            "lift_at_10pct",
        ):
            validation_value = float(validation[family][metric])
            test_value = float(test_row[metric])
            rows.append(
                {
                    "family": family,
                    "metric": metric,
                    "validation_2023": round(validation_value, 8),
                    "final_test_2024": round(test_value, 8),
                    "test_minus_validation": round(test_value - validation_value, 8),
                }
            )
    return rows


def permutation_rows(
    pipeline: Any, final_split: PreparedSplit, y_true: np.ndarray
) -> list[dict[str, Any]]:
    result = permutation_importance(
        pipeline,
        final_split.X,
        y_true,
        scoring="average_precision",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rows = [
        {
            "prepared_input": feature,
            "pr_auc_decrease_mean": round(float(mean_value), 8),
            "pr_auc_decrease_std": round(float(std_value), 8),
            "repeats": 3,
            "scope": "Frozen selected model on 2024 final test; post-evaluation interpretation only",
            "interpretation": "Model-agnostic predictive importance; correlated inputs can share importance; not causal",
        }
        for feature, mean_value, std_value in zip(
            final_split.input_columns, result.importances_mean, result.importances_std
        )
    ]
    return sorted(rows, key=lambda row: row["pr_auc_decrease_mean"], reverse=True)


def prediction_rows(
    final_split: PreparedSplit,
    y_true: np.ndarray,
    probabilities: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    selected_probability = probabilities["hist_gradient_boosting"]
    order = np.argsort(-selected_probability, kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return [
        {
            "app_id": app_id,
            "release_date": release_date,
            "target_hit": int(target),
            "dummy_probability": round(float(probabilities["dummy"][index]), 8),
            "logistic_probability": round(
                float(probabilities["logistic"][index]), 8
            ),
            "hist_gradient_boosting_probability": round(
                float(selected_probability[index]), 8
            ),
            "selected_model_rank": int(ranks[index]),
            "selected_model_top_fraction": round(float(ranks[index] / len(ranks)), 8),
            "prediction_at_frozen_0_25": int(
                selected_probability[index] >= FROZEN_THRESHOLD
            ),
        }
        for index, (app_id, release_date, target) in enumerate(
            zip(final_split.app_ids, final_split.release_dates, y_true)
        )
    ]


def plot_final_curves(
    y_true: np.ndarray,
    probabilities: dict[str, np.ndarray],
    figures_dir: Path,
) -> None:
    configure_style()
    fig, axis = plt.subplots(figsize=(8, 5.5))
    for family in ("logistic", "hist_gradient_boosting"):
        probability = probabilities[family]
        precision, recall, _ = precision_recall_curve(y_true, probability)
        score = average_precision_score(y_true, probability)
        axis.plot(
            recall,
            precision,
            color=MODEL_COLORS[family],
            linewidth=2,
            label=f"{family.replace('_', ' ').title()} (AP={score:.3f})",
        )
    axis.axhline(
        y_true.mean(),
        color="#6B7280",
        linestyle="--",
        label=f"Prevalence={y_true.mean():.3f}",
    )
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall performance on untouched 2024 test")
    axis.grid()
    axis.legend()
    fig.tight_layout()
    save_figure(fig, figures_dir / "final_test_precision_recall.png")

    fig, axis = plt.subplots(figsize=(8, 5.5))
    for family in ("logistic", "hist_gradient_boosting"):
        probability = probabilities[family]
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probability)
        score = roc_auc_score(y_true, probability)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=MODEL_COLORS[family],
            linewidth=2,
            label=f"{family.replace('_', ' ').title()} (AUC={score:.3f})",
        )
    axis.plot([0, 1], [0, 1], color="#6B7280", linestyle="--", label="Chance")
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_title("ROC performance on untouched 2024 test")
    axis.grid()
    axis.legend()
    fig.tight_layout()
    save_figure(fig, figures_dir / "final_test_roc.png")


def plot_final_calibration(
    rows: list[dict[str, Any]], figures_dir: Path
) -> None:
    configure_style()
    fig, axis = plt.subplots(figsize=(7, 6))
    for family in ("dummy", "logistic", "hist_gradient_boosting"):
        selected = [row for row in rows if row["family"] == family]
        axis.plot(
            [row["mean_predicted_probability"] for row in selected],
            [row["observed_hit_rate"] for row in selected],
            marker="o",
            linewidth=2,
            color=MODEL_COLORS[family],
            label=family.replace("_", " ").title(),
        )
    maximum = max(
        max(float(row["mean_predicted_probability"]), float(row["observed_hit_rate"]))
        for row in rows
    )
    axis_limit = min(1.0, max(0.4, maximum * 1.15))
    axis.plot([0, axis_limit], [0, axis_limit], "--", color="#111827", label="Ideal")
    axis.set_xlim(0, axis_limit)
    axis.set_ylim(0, axis_limit)
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed hit rate")
    axis.set_title("Probability calibration on untouched 2024 test")
    axis.grid()
    axis.legend()
    fig.tight_layout()
    save_figure(fig, figures_dir / "final_test_calibration.png")


def plot_lift(
    y_true: np.ndarray, probability: np.ndarray, figures_dir: Path
) -> None:
    ordering = np.argsort(-probability, kind="stable")
    cumulative_hits = np.cumsum(y_true[ordering])
    fractions = np.arange(1, len(y_true) + 1) / len(y_true)
    recall = cumulative_hits / y_true.sum()
    lift = (cumulative_hits / np.arange(1, len(y_true) + 1)) / y_true.mean()
    configure_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    left.plot(fractions, recall, color=MODEL_COLORS["hist_gradient_boosting"], linewidth=2)
    left.plot([0, 1], [0, 1], "--", color="#6B7280", label="Random ranking")
    left.axvline(0.10, color="#F97316", linestyle=":")
    left.set_xlabel("Fraction of releases reviewed")
    left.set_ylabel("Fraction of actual hits captured")
    left.set_title("Cumulative gains")
    left.grid()
    left.legend()
    right.plot(fractions, lift, color=MODEL_COLORS["hist_gradient_boosting"], linewidth=2)
    right.axhline(1, color="#6B7280", linestyle="--", label="Random ranking")
    right.axvline(0.10, color="#F97316", linestyle=":")
    right.set_xlim(0.01, 1)
    right.set_xlabel("Fraction of releases reviewed")
    right.set_ylabel("Lift over random")
    right.set_title("Cumulative lift")
    right.grid()
    right.legend()
    fig.suptitle("Business ranking performance on untouched 2024 test", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, figures_dir / "final_test_lift.png")


def plot_confusion(
    metrics: dict[str, Any], figures_dir: Path
) -> None:
    matrix = np.asarray(
        [
            [metrics["true_negative"], metrics["false_positive"]],
            [metrics["false_negative"], metrics["true_positive"]],
        ]
    )
    configure_style()
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "#111827",
                fontsize=13,
                fontweight="bold",
            )
    axis.set_xticks([0, 1], ["Predicted non-hit", "Predicted hit"])
    axis.set_yticks([0, 1], ["Actual non-hit", "Actual hit"])
    axis.set_title("Selected model at frozen 0.25 threshold (2024 test)")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, figures_dir / "final_test_confusion_matrix.png")


def plot_permutation_importance(
    rows: list[dict[str, Any]], figures_dir: Path
) -> None:
    selected = list(reversed(rows[:15]))
    configure_style()
    fig, axis = plt.subplots(figsize=(9, 6.5))
    axis.barh(
        [row["prepared_input"] for row in selected],
        [row["pr_auc_decrease_mean"] for row in selected],
        xerr=[row["pr_auc_decrease_std"] for row in selected],
        color="#0F766E",
        alpha=0.9,
    )
    axis.axvline(0, color="#111827", linewidth=1)
    axis.set_xlabel("Mean decrease in test PR-AUC after permutation")
    axis.set_title("Model-agnostic importance for the frozen selected model")
    axis.grid(axis="x")
    axis.text(
        0.01,
        -0.10,
        "Post-evaluation interpretation only; correlated inputs can share importance; not causal.",
        transform=axis.transAxes,
        color="#4B5563",
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, figures_dir / "final_test_permutation_importance.png")


def write_final_summary(
    path: Path,
    metrics: list[dict[str, Any]],
    selected_threshold_metrics: dict[str, Any],
    bootstrap: list[dict[str, Any]],
) -> None:
    by_family = {row["family"]: row for row in metrics}
    selected = by_family["hist_gradient_boosting"]
    logistic = by_family["logistic"]
    intervals = {row["metric"]: row for row in bootstrap}
    text = f"""# Phase 7 final temporal evaluation

This is a reproducible engineering record, not submission-ready report prose. The frozen models and 0.25 threshold were evaluated once on 18,044 releases from 2024. No model, feature, target, or threshold was changed after unlocking the labels.

## Held-out population

- The 2024 test contains {int(selected['positive_count']):,} hits among {int(selected['observation_count']):,} releases, a prevalence of {100 * float(selected['prevalence']):.2f}%.
- The target remains the estimated-ownership lower bound of at least 100,000. It is estimated reach, not exact ownership or sales.

## Frozen model results

- Histogram gradient boosting: PR-AUC {float(selected['pr_auc']):.4f} (bootstrap 95% interval {float(intervals['pr_auc']['percentile_95_lower']):.4f}-{float(intervals['pr_auc']['percentile_95_upper']):.4f}), ROC-AUC {float(selected['roc_auc']):.4f}, and Brier score {float(selected['brier_score']):.4f}.
- Logistic regression: PR-AUC {float(logistic['pr_auc']):.4f}, ROC-AUC {float(logistic['roc_auc']):.4f}, and Brier score {float(logistic['brier_score']):.4f}.
- At the top 10% review capacity, the selected model has precision {float(selected['precision_at_10pct']):.4f}, recall {float(selected['recall_at_10pct']):.4f}, and lift {float(selected['lift_at_10pct']):.2f} over random ranking.
- At the frozen 0.25 threshold, precision is {float(selected_threshold_metrics['precision']):.4f}, recall is {float(selected_threshold_metrics['recall']):.4f}, and F1 is {float(selected_threshold_metrics['f1']):.4f}. The threshold was not optimized on 2024.

## Interpretation boundary

- These results are the final unbiased temporal evaluation for the frozen primary pipeline. Phase 8 robustness analyses may examine prespecified alternative targets/subsets, but must not replace or retune the primary result.
- Bootstrap intervals represent sampling variability conditional on this dataset and frozen model. They do not include ownership-estimation error, snapshot timing, or broader market-regime uncertainty.
- Permutation importance describes dependence of this model's test ranking on prepared inputs. It is sensitive to correlated features and is not causal.
- The snapshot design still approximates a launch-time forecasting problem; several metadata fields may have changed after release.

Detailed metrics, ranking capacities, calibration bins, predictions, uncertainty intervals, validation-to-test changes, and importance results are stored under `reports/tables/`.
"""
    path.write_text(text, encoding="utf-8")


def run_final_evaluation(
    raw_csv: Path,
    processed_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Unlock 2024 outcomes and evaluate the frozen Phase 6 artifacts."""
    selection_path = tables_dir / "model_selection.csv"
    final_features_path = processed_dir / "final_test_features.csv"
    lock_path = reports_dir / "final_test_evaluation_lock.json"
    lock = create_or_validate_evaluation_lock(
        lock_path, raw_csv, final_features_path, selection_path, models_dir
    )
    LOGGER.info("Frozen-input evaluation lock validated at %s", lock_path)
    final_split = read_prepared_split(final_features_path)
    if final_split.y is not None:
        raise AssertionError("Final feature cache unexpectedly contains a target")
    labels_path = processed_dir / "final_test_labels.csv"
    y_true = extract_final_labels(raw_csv, final_split, labels_path)
    LOGGER.info(
        "Final labels constructed after lock: rows=%s, hits=%s",
        f"{len(y_true):,}",
        f"{int(y_true.sum()):,}",
    )

    pipelines = {
        "dummy": joblib.load(models_dir / "dummy_pipeline.joblib"),
        "logistic": joblib.load(models_dir / "logistic_pipeline.joblib"),
        "hist_gradient_boosting": joblib.load(
            models_dir / "hist_gradient_boosting_pipeline.joblib"
        ),
    }
    probabilities = {
        family: positive_probabilities(pipeline, final_split.X)
        for family, pipeline in pipelines.items()
    }
    LOGGER.info("Predictions generated from all three frozen pipelines")
    metrics = []
    for family, probability in probabilities.items():
        row = evaluate_probabilities(y_true, probability, threshold=0.5)
        metrics.append(
            {
                "family": family,
                "evaluation_scope": "Untouched 2024 final test",
                **{
                    key: round(value, 8) if isinstance(value, float) else value
                    for key, value in row.items()
                },
            }
        )
    selected_probability = probabilities["hist_gradient_boosting"]
    selected_threshold_metrics = evaluate_probabilities(
        y_true, selected_probability, FROZEN_THRESHOLD
    )
    threshold_rows = []
    for threshold, label in ((0.5, "default"), (FROZEN_THRESHOLD, "validation_frozen")):
        values = evaluate_probabilities(y_true, selected_probability, threshold)
        threshold_rows.append(
            {
                "threshold_role": label,
                **{
                    key: round(value, 8) if isinstance(value, float) else value
                    for key, value in values.items()
                },
            }
        )
    rankings = ranking_rows(y_true, probabilities)
    calibration = calibration_rows(y_true, probabilities)
    bootstrap = bootstrap_metric_rows(y_true, selected_probability)
    comparison = comparison_rows(
        tables_dir / "validation_model_metrics.csv", metrics
    )
    predictions = prediction_rows(final_split, y_true, probabilities)
    LOGGER.info("Computing post-evaluation permutation importance")
    importance = permutation_rows(
        pipelines["hist_gradient_boosting"], final_split, y_true
    )
    LOGGER.info("Permutation importance complete")

    outputs = {
        "final_test_model_metrics.csv": metrics,
        "final_test_selected_threshold_metrics.csv": threshold_rows,
        "final_test_ranking_metrics.csv": rankings,
        "final_test_calibration_bins.csv": calibration,
        "final_test_bootstrap_intervals.csv": bootstrap,
        "final_test_validation_comparison.csv": comparison,
        "final_test_predictions.csv": predictions,
        "final_test_permutation_importance.csv": importance,
    }
    for filename, rows in outputs.items():
        write_csv(tables_dir / filename, list(rows[0].keys()), rows)

    plot_final_curves(y_true, probabilities, figures_dir)
    plot_final_calibration(calibration, figures_dir)
    plot_lift(y_true, selected_probability, figures_dir)
    plot_confusion(selected_threshold_metrics, figures_dir)
    plot_permutation_importance(importance, figures_dir)
    figure_rows = [
        {
            "figure": filename,
            "purpose": purpose,
            "scope": "Frozen models on untouched 2024 final test",
            "dpi": 300,
        }
        for filename, purpose in (
            ("final_test_precision_recall.png", "Primary ranking comparison"),
            ("final_test_roc.png", "Discrimination comparison"),
            ("final_test_calibration.png", "Probability calibration"),
            ("final_test_lift.png", "Business cumulative gains and lift"),
            ("final_test_confusion_matrix.png", "Frozen 0.25 threshold outcomes"),
            ("final_test_permutation_importance.png", "Post-evaluation model-agnostic interpretation"),
        )
    ]
    write_csv(
        tables_dir / "final_test_figure_manifest.csv",
        list(figure_rows[0].keys()),
        figure_rows,
    )
    write_final_summary(
        reports_dir / "final_evaluation_summary.md",
        metrics,
        selected_threshold_metrics,
        bootstrap,
    )
    return {
        "lock_created_at_utc": lock["created_at_utc"],
        "observation_count": len(y_true),
        "hit_count": int(y_true.sum()),
        "hit_rate": float(y_true.mean()),
        "selected_pr_auc": next(
            row["pr_auc"]
            for row in metrics
            if row["family"] == "hist_gradient_boosting"
        ),
        "selected_threshold": FROZEN_THRESHOLD,
    }
