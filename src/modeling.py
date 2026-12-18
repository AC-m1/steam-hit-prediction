"""Phase 6 temporal model development without final-test access."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable

import joblib
MPL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import RANDOM_STATE, TEMPORAL_CV_VALIDATION_YEARS
from src.data_profiling import write_csv
from src.preprocessing import (
    PreparedSplit,
    build_preprocessor,
    read_prepared_split,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PRIMARY_SELECTION_METRIC = "pr_auc"
PARSMONY_MARGIN = 0.005
TRAIN_COLOR = "#2563EB"
VALIDATION_COLOR = "#F97316"
MODEL_COLORS = {
    "dummy": "#6B7280",
    "logistic": "#2563EB",
    "hist_gradient_boosting": "#0F766E",
}


def to_dense(matrix: Any) -> np.ndarray:
    """Convert a sparse design matrix for histogram gradient boosting."""
    if sparse.issparse(matrix):
        return matrix.toarray().astype(np.float32, copy=False)
    return np.asarray(matrix, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    candidate_id: str
    family: str
    estimator_factory: Callable[[], BaseEstimator]
    dense_required: bool
    configuration: str


def candidate_specs() -> tuple[CandidateSpec, ...]:
    return (
        CandidateSpec(
            "dummy_prior",
            "dummy",
            lambda: DummyClassifier(strategy="prior"),
            False,
            "strategy=prior",
        ),
        CandidateSpec(
            "logistic_c_0_1",
            "logistic",
            lambda: LogisticRegression(
                C=0.1,
                solver="liblinear",
                max_iter=2_000,
                random_state=RANDOM_STATE,
            ),
            False,
            "C=0.1; solver=liblinear; class_weight=None",
        ),
        CandidateSpec(
            "logistic_c_1",
            "logistic",
            lambda: LogisticRegression(
                C=1.0,
                solver="liblinear",
                max_iter=2_000,
                random_state=RANDOM_STATE,
            ),
            False,
            "C=1.0; solver=liblinear; class_weight=None",
        ),
        CandidateSpec(
            "hgb_leaf_15",
            "hist_gradient_boosting",
            lambda: HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=120,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
            True,
            "learning_rate=0.08; max_iter=120; max_leaf_nodes=15; min_samples_leaf=30; l2=1",
        ),
        CandidateSpec(
            "hgb_leaf_31",
            "hist_gradient_boosting",
            lambda: HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=160,
                max_leaf_nodes=31,
                min_samples_leaf=30,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
            True,
            "learning_rate=0.05; max_iter=160; max_leaf_nodes=31; min_samples_leaf=30; l2=1",
        ),
    )


def positive_probabilities(estimator: BaseEstimator, X: Any) -> np.ndarray:
    probabilities = estimator.predict_proba(X)
    classes = list(estimator.classes_)
    if 1 not in classes:
        raise AssertionError("Estimator lacks the positive class")
    return np.asarray(probabilities[:, classes.index(1)], dtype=float)


def ranking_metrics(y_true: np.ndarray, probability: np.ndarray, fraction: float = 0.10) -> dict[str, float | int]:
    """Return top-fraction metrics with fractional allocation for cutoff ties."""
    if not 0 < fraction <= 1:
        raise ValueError("Ranking fraction must be in (0, 1]")
    count = len(y_true)
    selected_count = max(1, math.ceil(count * fraction))
    ranking = np.argsort(-probability, kind="stable")
    cutoff = probability[ranking[selected_count - 1]]
    above_mask = probability > cutoff
    tied_mask = probability == cutoff
    above_count = int(above_mask.sum())
    tied_count = int(tied_mask.sum())
    remaining_slots = selected_count - above_count
    selected_hits = float(y_true[above_mask].sum())
    if remaining_slots:
        selected_hits += float(y_true[tied_mask].sum()) * remaining_slots / tied_count
    total_hits = int(y_true.sum())
    precision_at_k = selected_hits / selected_count
    recall_at_k = selected_hits / total_hits if total_hits else 0.0
    prevalence = total_hits / count if count else 0.0
    lift_at_k = precision_at_k / prevalence if prevalence else 0.0
    return {
        "ranking_fraction": fraction,
        "selected_count": selected_count,
        "expected_selected_hits_at_10pct": round(selected_hits, 8),
        "precision_at_10pct": precision_at_k,
        "recall_at_10pct": recall_at_k,
        "lift_at_10pct": lift_at_k,
    }


def evaluate_probabilities(
    y_true: np.ndarray, probability: np.ndarray, threshold: float = 0.5
) -> dict[str, float | int]:
    prediction = (probability >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    ranking = ranking_metrics(y_true, probability)
    return {
        "observation_count": len(y_true),
        "positive_count": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "brier_score": brier_score_loss(y_true, probability),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        **ranking,
    }


def subset(split: PreparedSplit, mask: np.ndarray, name: str) -> PreparedSplit:
    target = split.y[mask] if split.y is not None else None
    indices = np.flatnonzero(mask)
    return PreparedSplit(
        name=name,
        app_ids=[split.app_ids[index] for index in indices],
        release_dates=[split.release_dates[index] for index in indices],
        X=split.X[mask],
        y=target,
        input_columns=split.input_columns,
    )


def temporal_fold_masks(release_dates: list[str]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    years = np.asarray([int(value[:4]) for value in release_dates], dtype=np.int16)
    folds = []
    for validation_year in TEMPORAL_CV_VALIDATION_YEARS:
        train_mask = years < validation_year
        validation_mask = years == validation_year
        if not train_mask.any() or not validation_mask.any():
            raise AssertionError(f"Empty temporal fold for {validation_year}")
        folds.append((validation_year, train_mask, validation_mask))
    return folds


def cross_validate_candidates(train: PreparedSplit) -> list[dict[str, Any]]:
    if train.y is None:
        raise AssertionError("Training target is required")
    rows: list[dict[str, Any]] = []
    specs = candidate_specs()
    for fold_number, (validation_year, train_mask, validation_mask) in enumerate(
        temporal_fold_masks(train.release_dates), start=1
    ):
        fold_train = subset(train, train_mask, f"cv_train_{validation_year}")
        fold_validation = subset(
            train, validation_mask, f"cv_validation_{validation_year}"
        )
        preprocessor = build_preprocessor()
        start = time.perf_counter()
        X_train = preprocessor.fit_transform(fold_train.X, fold_train.y)
        X_validation = preprocessor.transform(fold_validation.X)
        preprocessing_seconds = time.perf_counter() - start
        dense_train = dense_validation = None

        for spec in specs:
            if spec.dense_required:
                if dense_train is None:
                    dense_train = to_dense(X_train)
                    dense_validation = to_dense(X_validation)
                candidate_train = dense_train
                candidate_validation = dense_validation
            else:
                candidate_train = X_train
                candidate_validation = X_validation
            estimator = spec.estimator_factory()
            fit_start = time.perf_counter()
            estimator.fit(candidate_train, fold_train.y)
            fit_seconds = time.perf_counter() - fit_start
            probability = positive_probabilities(estimator, candidate_validation)
            metrics = evaluate_probabilities(
                fold_validation.y, probability, threshold=0.5
            )
            rows.append(
                {
                    "candidate_id": spec.candidate_id,
                    "family": spec.family,
                    "configuration": spec.configuration,
                    "fold": fold_number,
                    "training_end_year": validation_year - 1,
                    "validation_year": validation_year,
                    "training_count": len(fold_train.y),
                    "validation_count": len(fold_validation.y),
                    "output_feature_count": X_train.shape[1],
                    "preprocessing_seconds_shared": round(preprocessing_seconds, 4),
                    "model_fit_seconds": round(fit_seconds, 4),
                    **{key: round(value, 8) if isinstance(value, float) else value for key, value in metrics.items()},
                }
            )
    return rows


def summarize_cv(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for spec in candidate_specs():
        candidate_rows = [row for row in rows if row["candidate_id"] == spec.candidate_id]
        summaries.append(
            {
                "candidate_id": spec.candidate_id,
                "family": spec.family,
                "configuration": spec.configuration,
                "fold_count": len(candidate_rows),
                "mean_pr_auc": round(mean(row["pr_auc"] for row in candidate_rows), 8),
                "std_pr_auc": round(stdev(row["pr_auc"] for row in candidate_rows), 8),
                "mean_roc_auc": round(mean(row["roc_auc"] for row in candidate_rows), 8),
                "mean_brier_score": round(mean(row["brier_score"] for row in candidate_rows), 8),
                "mean_lift_at_10pct": round(mean(row["lift_at_10pct"] for row in candidate_rows), 8),
                "total_model_fit_seconds": round(sum(row["model_fit_seconds"] for row in candidate_rows), 4),
            }
        )
    return sorted(summaries, key=lambda row: (-row["mean_pr_auc"], row["candidate_id"]))


def select_family_winners(cv_summary: list[dict[str, Any]]) -> dict[str, CandidateSpec]:
    specs = {spec.candidate_id: spec for spec in candidate_specs()}
    winners: dict[str, CandidateSpec] = {}
    for family in ("dummy", "logistic", "hist_gradient_boosting"):
        candidates = [row for row in cv_summary if row["family"] == family]
        best = max(candidates, key=lambda row: (row["mean_pr_auc"], -row["mean_brier_score"]))
        winners[family] = specs[best["candidate_id"]]
    return winners


def build_fitted_pipeline(spec: CandidateSpec, train: PreparedSplit) -> Pipeline:
    steps: list[tuple[str, Any]] = [("preprocessor", build_preprocessor())]
    if spec.dense_required:
        steps.append(
            (
                "densify",
                FunctionTransformer(to_dense, accept_sparse=True, feature_names_out="one-to-one"),
            )
        )
    steps.append(("classifier", spec.estimator_factory()))
    pipeline = Pipeline(steps)
    pipeline.fit(train.X, train.y)
    return pipeline


def fit_family_winners(
    winners: dict[str, CandidateSpec], train: PreparedSplit, validation: PreparedSplit
) -> tuple[dict[str, Pipeline], list[dict[str, Any]], dict[str, np.ndarray]]:
    if train.y is None or validation.y is None:
        raise AssertionError("Development targets are required")
    pipelines: dict[str, Pipeline] = {}
    metric_rows = []
    probabilities: dict[str, np.ndarray] = {}
    for family, spec in winners.items():
        start = time.perf_counter()
        pipeline = build_fitted_pipeline(spec, train)
        fit_seconds = time.perf_counter() - start
        probability = positive_probabilities(pipeline, validation.X)
        metrics = evaluate_probabilities(validation.y, probability)
        pipelines[family] = pipeline
        probabilities[family] = probability
        metric_rows.append(
            {
                "candidate_id": spec.candidate_id,
                "family": family,
                "configuration": spec.configuration,
                "fit_scope": "2010-2022 training only",
                "evaluation_scope": "2023 validation only",
                "fit_seconds": round(fit_seconds, 4),
                **{key: round(value, 8) if isinstance(value, float) else value for key, value in metrics.items()},
            }
        )
    return pipelines, metric_rows, probabilities


def choose_final_family(metric_rows: list[dict[str, Any]]) -> tuple[str, str]:
    by_family = {row["family"]: row for row in metric_rows}
    logistic = by_family["logistic"]
    nonlinear = by_family["hist_gradient_boosting"]
    improvement = nonlinear[PRIMARY_SELECTION_METRIC] - logistic[PRIMARY_SELECTION_METRIC]
    if improvement >= PARSMONY_MARGIN:
        return (
            "hist_gradient_boosting",
            f"Validation PR-AUC exceeds logistic by {improvement:.6f}, at least the predeclared {PARSMONY_MARGIN:.3f} parsimony margin",
        )
    return (
        "logistic",
        f"Nonlinear validation PR-AUC improvement is {improvement:.6f}, below the predeclared {PARSMONY_MARGIN:.3f} parsimony margin",
    )


def threshold_sweep(y_true: np.ndarray, probability: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 19):
        metrics = evaluate_probabilities(y_true, probability, float(threshold))
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": round(float(metrics["precision"]), 8),
                "recall": round(float(metrics["recall"]), 8),
                "f1": round(float(metrics["f1"]), 8),
                "predicted_positive_count": int(metrics["true_positive"] + metrics["false_positive"]),
                "true_positive": metrics["true_positive"],
                "false_positive": metrics["false_positive"],
                "false_negative": metrics["false_negative"],
            }
        )
    return rows


def calibration_rows(
    y_true: np.ndarray, probabilities: dict[str, np.ndarray], bin_count: int = 10
) -> list[dict[str, Any]]:
    rows = []
    for family, probability in probabilities.items():
        ordering = np.argsort(probability, kind="stable")
        index_bins = (
            [ordering]
            if np.unique(probability).size == 1
            else np.array_split(ordering, bin_count)
        )
        for bin_number, indices in enumerate(index_bins, start=1):
            rows.append(
                {
                    "family": family,
                    "bin": bin_number,
                    "observation_count": len(indices),
                    "mean_predicted_probability": round(float(probability[indices].mean()), 8),
                    "observed_hit_rate": round(float(y_true[indices].mean()), 8),
                    "minimum_probability": round(float(probability[indices].min()), 8),
                    "maximum_probability": round(float(probability[indices].max()), 8),
                }
            )
    return rows


def logistic_coefficient_rows(
    pipeline: Pipeline, input_columns: tuple[str, ...]
) -> list[dict[str, Any]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out(input_columns)
    coefficients = classifier.coef_[0]
    rows = [
        {
            "feature": feature,
            "coefficient": round(float(coefficient), 8),
            "odds_ratio_per_transformed_unit": round(float(math.exp(np.clip(coefficient, -20, 20))), 8),
            "direction": "positive" if coefficient > 0 else "negative" if coefficient < 0 else "zero",
            "interpretation": "Predictive association conditional on other transformed features; not causal",
        }
        for feature, coefficient in zip(feature_names, coefficients)
    ]
    return sorted(rows, key=lambda row: abs(row["coefficient"]), reverse=True)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#374151",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "font.size": 10,
            "grid.color": "#D1D5DB",
            "grid.alpha": 0.65,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_validation_curves(
    y_true: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    configure_style()
    fig, axis = plt.subplots(figsize=(8, 5.5))
    for family, probability in probabilities.items():
        if family == "dummy":
            continue
        precision, recall, _ = precision_recall_curve(y_true, probability)
        score = average_precision_score(y_true, probability)
        axis.plot(
            recall,
            precision,
            label=f"{family.replace('_', ' ').title()} (AP={score:.3f})",
            color=MODEL_COLORS[family],
            linewidth=2,
        )
    axis.axhline(y_true.mean(), color="#6B7280", linestyle="--", label=f"Prevalence={y_true.mean():.3f}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall performance on 2023 validation")
    axis.grid()
    axis.legend()
    fig.tight_layout()
    save_figure(fig, output_dir / "validation_precision_recall.png")

    fig, axis = plt.subplots(figsize=(8, 5.5))
    for family, probability in probabilities.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probability)
        score = roc_auc_score(y_true, probability)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{family.replace('_', ' ').title()} (AUC={score:.3f})",
            color=MODEL_COLORS[family],
            linewidth=2,
        )
    axis.plot([0, 1], [0, 1], color="#6B7280", linestyle="--")
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_title("ROC performance on 2023 validation")
    axis.grid()
    axis.legend()
    fig.tight_layout()
    save_figure(fig, output_dir / "validation_roc.png")


def plot_calibration(rows: list[dict[str, Any]], output_dir: Path) -> None:
    configure_style()
    fig, axis = plt.subplots(figsize=(7, 6))
    families = sorted({row["family"] for row in rows})
    for family in families:
        selected = [row for row in rows if row["family"] == family]
        axis.plot(
            [row["mean_predicted_probability"] for row in selected],
            [row["observed_hit_rate"] for row in selected],
            marker="o",
            label=family.replace("_", " ").title(),
            color=MODEL_COLORS[family],
            linewidth=2,
        )
    maximum_observed = max(
        max(float(row["mean_predicted_probability"]), float(row["observed_hit_rate"]))
        for row in rows
    )
    axis_limit = min(1.0, max(0.4, maximum_observed * 1.15))
    axis.plot(
        [0, axis_limit],
        [0, axis_limit],
        color="#111827",
        linestyle="--",
        label="Ideal calibration",
    )
    axis.set_xlim(0, axis_limit)
    axis.set_ylim(0, axis_limit)
    axis.set_xlabel("Mean predicted probability")
    axis.set_ylabel("Observed hit rate")
    axis.set_title("Probability calibration on 2023 validation")
    axis.grid()
    axis.legend()
    fig.tight_layout()
    save_figure(fig, output_dir / "validation_calibration.png")


def write_modeling_summary(
    path: Path,
    cv_summary: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    selected_family: str,
    selection_reason: str,
    selected_threshold: float,
) -> None:
    validation = {row["family"]: row for row in validation_rows}
    selected = validation[selected_family]
    logistic = validation["logistic"]
    nonlinear = validation["hist_gradient_boosting"]
    text = f"""# Phase 6 model-development summary

This is a reproducible engineering record, not submission-ready report prose. Models use 2010-2022 training outcomes and 2023 validation outcomes only. No final-test feature cache or 2024 outcome was read.

## Selection protocol

- Candidate hyperparameters were compared by mean PR-AUC across four expanding-window folds ending in 2019-2022.
- The family winners were refitted on all 60,430 training rows and evaluated on 13,286 validation rows.
- The selected family is `{selected_family}`. {selection_reason}.
- The validation-selected F1 threshold is {selected_threshold:.2f}. This threshold is frozen before final-test evaluation.

## Validation evidence

- Logistic regression: PR-AUC {float(logistic['pr_auc']):.4f}, ROC-AUC {float(logistic['roc_auc']):.4f}, Brier score {float(logistic['brier_score']):.4f}, Precision@10% {float(logistic['precision_at_10pct']):.4f}, Recall@10% {float(logistic['recall_at_10pct']):.4f}, lift@10% {float(logistic['lift_at_10pct']):.2f}.
- Histogram gradient boosting: PR-AUC {float(nonlinear['pr_auc']):.4f}, ROC-AUC {float(nonlinear['roc_auc']):.4f}, Brier score {float(nonlinear['brier_score']):.4f}, Precision@10% {float(nonlinear['precision_at_10pct']):.4f}, Recall@10% {float(nonlinear['recall_at_10pct']):.4f}, lift@10% {float(nonlinear['lift_at_10pct']):.2f}.
- Selected model at the default 0.50 threshold: precision {float(selected['precision']):.4f}, recall {float(selected['recall']):.4f}, and F1 {float(selected['f1']):.4f}. Ranking and probability metrics are more informative than accuracy under the observed class imbalance.

## Interpretation constraints

- Validation performance is model-selection evidence, not the final unbiased estimate. The 2024 test remains unopened.
- The temporal prevalence shift can degrade calibration even when ranking remains useful. Calibration curves and Brier scores must be carried into Phase 7.
- Logistic coefficients are conditional predictive associations in the transformed feature space. They are not causal effects or standalone business prescriptions.
- Hyperparameter search was deliberately small. No result was discarded for being unfavorable.

Candidate, fold, metric, coefficient, calibration, threshold, and selection evidence is stored in `reports/tables/model_*.csv` and `reports/tables/validation_*.csv`.
"""
    path.write_text(text, encoding="utf-8")


def run_model_development(
    processed_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    models_dir: Path,
    summary_path: Path,
) -> dict[str, Any]:
    """Run temporal candidate tuning and validation without touching final test."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    train = read_prepared_split(processed_dir / "train_prepared.csv")
    validation = read_prepared_split(processed_dir / "validation_prepared.csv")
    if train.y is None or validation.y is None:
        raise AssertionError("Phase 6 requires training and validation targets")

    cv_rows = cross_validate_candidates(train)
    cv_summary = summarize_cv(cv_rows)
    winners = select_family_winners(cv_summary)
    pipelines, validation_rows, probabilities = fit_family_winners(
        winners, train, validation
    )
    selected_family, selection_reason = choose_final_family(validation_rows)
    selected_spec = winners[selected_family]
    selected_probability = probabilities[selected_family]
    threshold_rows = threshold_sweep(validation.y, selected_probability)
    selected_threshold_row = max(
        threshold_rows,
        key=lambda row: (row["f1"], row["precision"], row["threshold"]),
    )
    selected_threshold = float(selected_threshold_row["threshold"])
    calibration = calibration_rows(validation.y, probabilities)
    coefficients = logistic_coefficient_rows(
        pipelines["logistic"], train.input_columns
    )

    write_csv(tables_dir / "model_candidate_cv.csv", list(cv_rows[0].keys()), cv_rows)
    write_csv(
        tables_dir / "model_candidate_cv_summary.csv",
        list(cv_summary[0].keys()),
        cv_summary,
    )
    write_csv(
        tables_dir / "validation_model_metrics.csv",
        list(validation_rows[0].keys()),
        validation_rows,
    )
    write_csv(
        tables_dir / "validation_threshold_sweep.csv",
        list(threshold_rows[0].keys()),
        threshold_rows,
    )
    write_csv(
        tables_dir / "validation_calibration_bins.csv",
        list(calibration[0].keys()),
        calibration,
    )
    write_csv(
        tables_dir / "logistic_coefficients.csv",
        list(coefficients[0].keys()),
        coefficients,
    )
    selection_rows = [
        {
            "selected_candidate_id": selected_spec.candidate_id,
            "selected_family": selected_family,
            "primary_selection_metric": PRIMARY_SELECTION_METRIC,
            "parsimony_margin": PARSMONY_MARGIN,
            "selection_reason": selection_reason,
            "validation_pr_auc": next(
                row["pr_auc"] for row in validation_rows if row["family"] == selected_family
            ),
            "selected_f1_threshold": selected_threshold,
            "training_count": len(train.y),
            "validation_count": len(validation.y),
            "final_test_status": "Untouched; not loaded in Phase 6",
        }
    ]
    write_csv(
        tables_dir / "model_selection.csv",
        list(selection_rows[0].keys()),
        selection_rows,
    )

    for family, pipeline in pipelines.items():
        joblib.dump(pipeline, models_dir / f"{family}_pipeline.joblib")
    joblib.dump(pipelines[selected_family], models_dir / "selected_model_pipeline.joblib")

    plot_validation_curves(validation.y, probabilities, figures_dir)
    plot_calibration(calibration, figures_dir)
    manifest = [
        {
            "figure": figure,
            "purpose": purpose,
            "scope": "2023 validation only; no 2024 outcomes",
            "dpi": 300,
        }
        for figure, purpose in (
            ("validation_precision_recall.png", "Compare precision-recall ranking performance and prevalence baseline"),
            ("validation_roc.png", "Compare discrimination across model families"),
            ("validation_calibration.png", "Assess agreement between predicted probabilities and observed validation rates"),
        )
    ]
    write_csv(
        tables_dir / "modeling_figure_manifest.csv",
        list(manifest[0].keys()),
        manifest,
    )
    write_modeling_summary(
        summary_path,
        cv_summary,
        validation_rows,
        selected_family,
        selection_reason,
        selected_threshold,
    )
    return {
        "selected_family": selected_family,
        "selected_candidate_id": selected_spec.candidate_id,
        "selected_threshold": selected_threshold,
        "train_count": len(train.y),
        "validation_count": len(validation.y),
        "cv_rows": len(cv_rows),
    }
