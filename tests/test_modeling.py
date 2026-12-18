"""Tests for Phase 6 metrics and model-selection rules."""

import unittest

import numpy as np

from src.modeling import (
    PARSMONY_MARGIN,
    choose_final_family,
    evaluate_probabilities,
    ranking_metrics,
    temporal_fold_masks,
)


class RankingMetricTests(unittest.TestCase):
    def test_top_decile_metrics_use_highest_probabilities(self) -> None:
        y_true = np.asarray([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8)
        probability = np.asarray([0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
        metrics = ranking_metrics(y_true, probability, fraction=0.10)
        self.assertEqual(metrics["selected_count"], 1)
        self.assertEqual(metrics["expected_selected_hits_at_10pct"], 1)
        self.assertEqual(metrics["precision_at_10pct"], 1.0)
        self.assertEqual(metrics["recall_at_10pct"], 0.5)
        self.assertEqual(metrics["lift_at_10pct"], 5.0)

    def test_constant_probability_has_expected_random_lift(self) -> None:
        y_true = np.asarray([0] * 90 + [1] * 10, dtype=np.int8)
        probability = np.full(100, 0.10)
        metrics = ranking_metrics(y_true, probability, fraction=0.10)
        self.assertEqual(metrics["expected_selected_hits_at_10pct"], 1.0)
        self.assertAlmostEqual(metrics["precision_at_10pct"], 0.10)
        self.assertAlmostEqual(metrics["recall_at_10pct"], 0.10)
        self.assertAlmostEqual(metrics["lift_at_10pct"], 1.0)

    def test_probability_metrics_are_computed(self) -> None:
        y_true = np.asarray([0, 0, 1, 1], dtype=np.int8)
        probability = np.asarray([0.1, 0.4, 0.6, 0.9])
        metrics = evaluate_probabilities(y_true, probability)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["true_positive"], 2)
        self.assertGreater(metrics["pr_auc"], 0.9)


class TemporalFoldTests(unittest.TestCase):
    def test_expanding_windows_preserve_order(self) -> None:
        dates = [f"{year}-01-01" for year in range(2010, 2023)]
        folds = temporal_fold_masks(dates)
        self.assertEqual([fold[0] for fold in folds], [2019, 2020, 2021, 2022])
        for validation_year, train_mask, validation_mask in folds:
            years = np.asarray(range(2010, 2023))
            self.assertTrue(np.all(years[train_mask] < validation_year))
            self.assertTrue(np.all(years[validation_mask] == validation_year))


class ParsimonyRuleTests(unittest.TestCase):
    def test_logistic_selected_when_nonlinear_gain_is_too_small(self) -> None:
        rows = [
            {"family": "dummy", "pr_auc": 0.05},
            {"family": "logistic", "pr_auc": 0.20},
            {
                "family": "hist_gradient_boosting",
                "pr_auc": 0.20 + PARSMONY_MARGIN - 0.0001,
            },
        ]
        family, _ = choose_final_family(rows)
        self.assertEqual(family, "logistic")

    def test_nonlinear_selected_when_gain_meets_margin(self) -> None:
        rows = [
            {"family": "dummy", "pr_auc": 0.05},
            {"family": "logistic", "pr_auc": 0.20},
            {
                "family": "hist_gradient_boosting",
                "pr_auc": 0.20 + PARSMONY_MARGIN,
            },
        ]
        family, _ = choose_final_family(rows)
        self.assertEqual(family, "hist_gradient_boosting")


if __name__ == "__main__":
    unittest.main()
