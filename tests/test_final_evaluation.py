"""Tests for Phase 7 locking, uncertainty, and ranking outputs."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.final_evaluation import (
    bootstrap_metric_rows,
    create_or_validate_evaluation_lock,
    ranking_rows,
)


class EvaluationLockTests(unittest.TestCase):
    def test_lock_detects_changed_frozen_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            raw = root / "raw.csv"
            features = root / "final_test_features.csv"
            selection = root / "model_selection.csv"
            lock = root / "final_test_evaluation_lock.json"
            raw.write_text("raw", encoding="utf-8")
            features.write_text("features", encoding="utf-8")
            for filename in (
                "dummy_pipeline.joblib",
                "logistic_pipeline.joblib",
                "hist_gradient_boosting_pipeline.joblib",
                "selected_model_pipeline.joblib",
            ):
                (models / filename).write_text(filename, encoding="utf-8")
            with selection.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "selected_candidate_id",
                        "selected_family",
                        "selected_f1_threshold",
                        "primary_selection_metric",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "selected_candidate_id": "hgb_leaf_31",
                        "selected_family": "hist_gradient_boosting",
                        "selected_f1_threshold": "0.25",
                        "primary_selection_metric": "pr_auc",
                    }
                )

            first = create_or_validate_evaluation_lock(
                lock, raw, features, selection, models
            )
            second = create_or_validate_evaluation_lock(
                lock, raw, features, selection, models
            )
            self.assertEqual(first, second)
            self.assertEqual(first["frozen_threshold"], 0.25)

            raw.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "inputs changed"):
                create_or_validate_evaluation_lock(
                    lock, raw, features, selection, models
                )


class FinalMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.y_true = np.asarray([0] * 80 + [1] * 20, dtype=np.int8)
        self.probability = np.linspace(0.01, 0.99, 100)

    def test_bootstrap_intervals_are_deterministic_and_complete(self) -> None:
        first = bootstrap_metric_rows(self.y_true, self.probability, replicates=25)
        second = bootstrap_metric_rows(self.y_true, self.probability, replicates=25)
        self.assertEqual(first, second)
        self.assertEqual(
            {row["metric"] for row in first},
            {
                "pr_auc",
                "roc_auc",
                "brier_score",
                "precision_at_10pct",
                "recall_at_10pct",
                "lift_at_10pct",
            },
        )
        for row in first:
            self.assertEqual(row["bootstrap_replicates"], 25)
            self.assertLessEqual(
                row["percentile_95_lower"], row["percentile_95_upper"]
            )

    def test_ranking_rows_cover_all_models_and_capacities(self) -> None:
        probabilities = {
            "dummy": np.full(100, 0.2),
            "logistic": self.probability,
            "hist_gradient_boosting": self.probability,
        }
        rows = ranking_rows(self.y_true, probabilities)
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            {(row["family"], row["ranking_fraction"]) for row in rows},
            {
                (family, fraction)
                for family in probabilities
                for fraction in (0.05, 0.10, 0.20)
            },
        )
        dummy = [row for row in rows if row["family"] == "dummy"]
        self.assertTrue(all(abs(row["lift_at_fraction"] - 1.0) < 1e-8 for row in dummy))


if __name__ == "__main__":
    unittest.main()
