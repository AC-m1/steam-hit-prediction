"""Tests for Phase 4 deterministic cleaning and feature derivation."""

import json
import unittest
from datetime import datetime

from src.data_preparation import (
    MODEL_INPUT_COLUMNS,
    construct_primary_target,
    derive_feature_row,
    split_for_year,
)


def source_row() -> dict[str, str]:
    return {
        "AppID": "123",
        "Name": "Game 2: Test!",
        "Required age": "16",
        "About the game": "  A game\nwith words. ",
        "Supported languages": "['English', 'German']",
        "Full audio languages": "['English']",
        "Website": "https://example.test",
        "Support url": "",
        "Support email": "help@example.test",
        "Windows": "True",
        "Mac": "False",
        "Linux": "True",
        "Notes": "Contains violence and strong language.",
        "Developers": "Studio, Inc.",
        "Publishers": "Publisher",
        "Categories": "Single-player, Steam Achievements",
        "Genres": "Action, Indie",
        "Screenshots": "one.jpg,two.jpg",
    }


class TargetAndSplitTests(unittest.TestCase):
    def test_primary_target_uses_lower_bound(self) -> None:
        self.assertEqual(construct_primary_target("100000 - 200000"), 1)
        self.assertEqual(construct_primary_target("50000 - 100000"), 0)
        self.assertEqual(construct_primary_target("0 - 0"), 0)

    def test_temporal_boundaries(self) -> None:
        self.assertEqual(split_for_year(2022), "train")
        self.assertEqual(split_for_year(2023), "validation")
        self.assertEqual(split_for_year(2024), "final_test")
        self.assertIsNone(split_for_year(2025))


class DerivedFeatureTests(unittest.TestCase):
    def test_derived_schema_and_values(self) -> None:
        row, malformed = derive_feature_row(source_row(), datetime(2022, 10, 3))
        self.assertEqual(set(row), set(MODEL_INPUT_COLUMNS))
        self.assertEqual(row["title_has_digit"], 1)
        self.assertEqual(row["release_quarter"], 4)
        self.assertEqual(row["supported_language_count"], 2)
        self.assertEqual(row["notes_has_content_warning"], 1)
        self.assertEqual(row["screenshot_count"], 2)
        self.assertEqual(json.loads(row["genres_raw"]), ["Action", "Indie"])
        self.assertFalse(any(malformed.values()))

    def test_invalid_boolean_fails_loudly(self) -> None:
        values = source_row()
        values["Windows"] = "maybe"
        with self.assertRaises(ValueError):
            derive_feature_row(values, datetime(2022, 1, 1))


if __name__ == "__main__":
    unittest.main()
