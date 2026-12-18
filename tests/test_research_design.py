"""Tests for Phase 3 research-design rules."""

import unittest
from datetime import date

from src.config import (
    EXPECTED_COLUMNS,
    LEAKAGE_BLACKLIST,
    PRIMARY_PREDICTOR_SOURCE_COLUMNS,
)
from src.research_design import (
    DesignRecord,
    TargetDefinition,
    feature_plan_rows,
    is_primary_population,
    split_name,
)


def make_record(year: int, owner_lower: int = 0, name: str = "Game") -> DesignRecord:
    return DesignRecord(
        app_id="1",
        name=name,
        release_date=date(year, 6, 1),
        owner_lower=owner_lower,
        owner_upper=max(owner_lower, 20_000),
        total_reviews=10,
        peak_ccu=2,
        current_price=9.99,
        revenue_proxy=99_900,
        free_to_play_genre=False,
        possible_non_game=False,
        dedicated_server="dedicated server" in name.casefold(),
    )


class TemporalDesignTests(unittest.TestCase):
    def test_primary_split_boundaries(self) -> None:
        self.assertEqual(split_name(make_record(2022)), "train")
        self.assertEqual(split_name(make_record(2023)), "validation")
        self.assertEqual(split_name(make_record(2024)), "final_test")
        self.assertIsNone(split_name(make_record(2025)))

    def test_dedicated_server_is_outside_primary_population(self) -> None:
        self.assertFalse(
            is_primary_population(make_record(2020, name="Example Dedicated Server"))
        )


class TargetDefinitionTests(unittest.TestCase):
    def test_primary_boundary_is_inclusive(self) -> None:
        definition = TargetDefinition(
            "owner_lower_ge_100k",
            "owner_lower",
            ">=",
            100_000,
            "fixed",
            "primary",
            "test",
        )
        self.assertTrue(definition.is_hit(make_record(2020, owner_lower=100_000)))
        self.assertFalse(definition.is_hit(make_record(2020, owner_lower=50_000)))


class FeaturePlanTests(unittest.TestCase):
    def test_every_source_column_has_one_plan(self) -> None:
        planned = feature_plan_rows()
        self.assertEqual(len(planned), len(EXPECTED_COLUMNS))
        self.assertEqual(
            {row["source_column"] for row in planned}, set(EXPECTED_COLUMNS)
        )

    def test_blacklisted_columns_are_not_included_as_predictors(self) -> None:
        decisions = {
            row["source_column"]: row["phase3_decision"]
            for row in feature_plan_rows()
        }
        for column in LEAKAGE_BLACKLIST:
            self.assertNotIn("include", decisions[column])

    def test_primary_predictors_are_included_and_not_blacklisted(self) -> None:
        decisions = {
            row["source_column"]: row["phase3_decision"]
            for row in feature_plan_rows()
        }
        self.assertTrue(
            set(PRIMARY_PREDICTOR_SOURCE_COLUMNS).isdisjoint(LEAKAGE_BLACKLIST)
        )
        for column in PRIMARY_PREDICTOR_SOURCE_COLUMNS:
            self.assertIn("include", decisions[column])


if __name__ == "__main__":
    unittest.main()
