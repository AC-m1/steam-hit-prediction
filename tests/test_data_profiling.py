"""Validation tests for Phase 2 parsing primitives."""

import unittest

from src.data_profiling import HyperLogLog, parse_list_value, parse_ownership_range


class OwnershipRangeTests(unittest.TestCase):
    def test_valid_range(self) -> None:
        self.assertEqual(parse_ownership_range("20000 - 50000"), (20_000, 50_000))

    def test_zero_range(self) -> None:
        self.assertEqual(parse_ownership_range("0 - 0"), (0, 0))

    def test_reversed_range_is_rejected(self) -> None:
        self.assertIsNone(parse_ownership_range("50000 - 20000"))

    def test_malformed_range_is_rejected(self) -> None:
        self.assertIsNone(parse_ownership_range("about 20000"))


class ListParsingTests(unittest.TestCase):
    def test_python_list_language_format(self) -> None:
        parsed, malformed = parse_list_value(
            "['English', 'Hungarian']", "Supported languages"
        )
        self.assertEqual(parsed, ["English", "Hungarian"])
        self.assertEqual(malformed, 0)

    def test_comma_separated_categories(self) -> None:
        parsed, malformed = parse_list_value(
            "Single-player,Steam Cloud", "Categories"
        )
        self.assertEqual(parsed, ["Single-player", "Steam Cloud"])
        self.assertEqual(malformed, 0)

    def test_developer_company_name_is_not_split_on_ambiguous_comma(self) -> None:
        parsed, malformed = parse_list_value("Example Studios, Inc.", "Developers")
        self.assertEqual(parsed, ["Example Studios, Inc."])
        self.assertEqual(malformed, 0)

    def test_malformed_language_list_uses_flagged_fallback(self) -> None:
        parsed, malformed = parse_list_value("[English, French]", "Supported languages")
        self.assertEqual(parsed, ["English", "French"])
        self.assertEqual(malformed, 1)

    def test_language_suffix_is_excluded_from_flagged_fallback(self) -> None:
        parsed, malformed = parse_list_value(
            "['English', 'French']<br>extra note", "Supported languages"
        )
        self.assertEqual(parsed, ["English", "French"])
        self.assertEqual(malformed, 1)


class CardinalityTests(unittest.TestCase):
    def test_hyperloglog_is_close_for_small_known_set(self) -> None:
        counter = HyperLogLog()
        for index in range(1_000):
            counter.add(str(index))
        self.assertLess(abs(counter.estimate() - 1_000) / 1_000, 0.08)


if __name__ == "__main__":
    unittest.main()
