"""Tests for Phase 8 target and population sensitivity helpers."""

import unittest
from datetime import date

import numpy as np

from src.preprocessing import PreparedSplit
from src.research_design import DesignRecord
from src.robustness import prepared_with_target, sensitivity_mask


def record(
    app_id: str,
    *,
    year: int = 2020,
    owner_lower: int = 0,
    owner_upper: int = 20_000,
    free_to_play: bool = False,
    possible_non_game: bool = False,
) -> DesignRecord:
    return DesignRecord(
        app_id=app_id,
        name=f"Game {app_id}",
        release_date=date(year, 1, 1),
        owner_lower=owner_lower,
        owner_upper=owner_upper,
        total_reviews=0,
        peak_ccu=0,
        current_price=0.0,
        revenue_proxy=0.0,
        free_to_play_genre=free_to_play,
        possible_non_game=possible_non_game,
        dedicated_server=False,
    )


class PreparedTargetTests(unittest.TestCase):
    def test_replacement_target_and_mask_stay_aligned(self) -> None:
        split = PreparedSplit(
            name="train",
            app_ids=["1", "2", "3"],
            release_dates=["2020-01-01", "2021-01-01", "2022-01-01"],
            X=np.asarray([[1], [2], [3]], dtype=object),
            y=np.asarray([0, 0, 0], dtype=np.int8),
            input_columns=("release_year",),
        )
        result = prepared_with_target(
            split,
            np.asarray([0, 1, 1], dtype=np.int8),
            "subset",
            np.asarray([True, False, True]),
        )
        self.assertEqual(result.app_ids, ["1", "3"])
        self.assertEqual(result.release_dates, ["2020-01-01", "2022-01-01"])
        self.assertEqual(result.X[:, 0].tolist(), [1, 3])
        self.assertEqual(result.y.tolist(), [0, 1])

    def test_misaligned_target_fails(self) -> None:
        split = PreparedSplit(
            name="train",
            app_ids=["1", "2"],
            release_dates=["2020-01-01", "2021-01-01"],
            X=np.asarray([[1], [2]], dtype=object),
            y=np.asarray([0, 1], dtype=np.int8),
            input_columns=("release_year",),
        )
        with self.assertRaisesRegex(ValueError, "do not align"):
            prepared_with_target(split, np.asarray([1]), "bad")


class SensitivityMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            record("zero", owner_lower=0, owner_upper=0),
            record("older", year=2014, possible_non_game=True),
            record("f2p", year=2020, free_to_play=True),
            record("kept", year=2020),
        ]

    def test_prespecified_masks(self) -> None:
        self.assertEqual(
            sensitivity_mask("exclude_owner_zero_zero", self.records).tolist(),
            [False, True, True, True],
        )
        self.assertEqual(
            sensitivity_mask(
                "exclude_all_possible_non_game_flags", self.records
            ).tolist(),
            [True, False, True, True],
        )
        self.assertEqual(
            sensitivity_mask("release_year_2015_or_later", self.records).tolist(),
            [True, False, True, True],
        )
        self.assertEqual(
            sensitivity_mask(
                "exclude_explicit_free_to_play_genre", self.records
            ).tolist(),
            [True, True, False, True],
        )

    def test_unknown_mask_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown sensitivity"):
            sensitivity_mask("unknown", self.records)


if __name__ == "__main__":
    unittest.main()
