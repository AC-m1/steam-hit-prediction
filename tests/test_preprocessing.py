"""Tests for Phase 4 training-fitted preprocessing components."""

import json
import unittest

import numpy as np

from src.data_preparation import MODEL_INPUT_COLUMNS
from src.preprocessing import (
    CORE_MODEL_INPUT_COLUMNS,
    TopMultiValueEncoder,
    assert_no_leakage,
    build_preprocessor,
)


class LeakageGuardTests(unittest.TestCase):
    def test_frozen_inputs_pass(self) -> None:
        assert_no_leakage(CORE_MODEL_INPUT_COLUMNS)

    def test_target_or_unapproved_input_fails(self) -> None:
        with self.assertRaises(AssertionError):
            assert_no_leakage(("target_hit",))
        with self.assertRaises(AssertionError):
            assert_no_leakage(("mystery_feature",))

    def test_preprocessor_is_unfitted_when_built(self) -> None:
        preprocessor = build_preprocessor()
        self.assertFalse(hasattr(preprocessor, "transformers_"))
        self.assertEqual(
            set(CORE_MODEL_INPUT_COLUMNS), set(MODEL_INPUT_COLUMNS) - {"about_text"}
        )


class MultiValueEncoderTests(unittest.TestCase):
    def test_categories_are_selected_from_fit_data_only(self) -> None:
        X_train = np.asarray(
            [
                [json.dumps(["A", "B"])],
                [json.dumps(["A"])],
                [json.dumps(["C"])],
            ],
            dtype=object,
        )
        encoder = TopMultiValueEncoder(
            ("example",), min_frequency=2, max_categories_per_column=10
        ).fit(X_train)
        self.assertEqual(encoder.categories_, [("A",)])
        transformed = encoder.transform(
            np.asarray([[json.dumps(["A", "UNSEEN"])]], dtype=object)
        )
        self.assertEqual(transformed.shape, (1, 1))
        self.assertEqual(transformed.nnz, 1)


if __name__ == "__main__":
    unittest.main()
