"""Tests for Phase 5 aggregate EDA calculations."""

import json
import unittest

from src.eda import EdaAggregator, RunningStats, wilson_interval


def prepared_row(hit: int = 1) -> dict[str, str]:
    return {
        "split": "train",
        "target_hit": str(hit),
        "release_year": "2022",
        "release_month": "10",
        "genres_raw": json.dumps(["Action", "Free To Play"]),
        "categories_raw": json.dumps(["Single-player"]),
        "windows": "1",
        "mac": "0",
        "linux": "1",
        "title_word_count": "3",
        "about_word_count": "100",
        "supported_language_count": "5",
        "full_audio_language_count": "1",
        "category_count": "1",
        "genre_count": "2",
        "screenshot_count": "8",
        "required_age": "16",
        "website_present": "1",
    }


class StatisticalHelperTests(unittest.TestCase):
    def test_running_stats_sample_variance(self) -> None:
        stats = RunningStats()
        for value in (1.0, 2.0, 3.0):
            stats.add(value)
        self.assertEqual(stats.mean, 2.0)
        self.assertAlmostEqual(stats.variance, 1.0)

    def test_wilson_interval_contains_observed_rate(self) -> None:
        lower, upper = wilson_interval(10, 100)
        self.assertLess(lower, 0.10)
        self.assertGreater(upper, 0.10)
        self.assertGreaterEqual(lower, 0.0)
        self.assertLessEqual(upper, 1.0)

    def test_invalid_wilson_input_fails(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)


class AggregationTests(unittest.TestCase):
    def test_multi_label_groups_and_scope_are_counted(self) -> None:
        aggregator = EdaAggregator()
        aggregator.add(prepared_row(hit=1), "train")
        self.assertEqual(aggregator.split_counts[("train", "n")], 1)
        self.assertEqual(aggregator.genre_counts[("train", "Action", "hits")], 1)
        self.assertEqual(
            aggregator.f2p_counts[
                ("train", "Explicit Free To Play genre", "hits")
            ],
            1,
        )
        self.assertEqual(
            aggregator.platform_counts[("train", "Mac", "Not supported", "n")],
            1,
        )


if __name__ == "__main__":
    unittest.main()
