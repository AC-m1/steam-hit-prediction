"""Training-fitted scikit-learn preprocessing for the prepared Phase 4 data."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import LEAKAGE_BLACKLIST
from src.data_preparation import (
    CATEGORICAL_FEATURE_COLUMNS,
    MODEL_INPUT_COLUMNS,
    MULTIVALUE_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEXT_FEATURE_COLUMNS,
)


CORE_MODEL_INPUT_COLUMNS = tuple(
    column for column in MODEL_INPUT_COLUMNS if column not in TEXT_FEATURE_COLUMNS
)


def _parse_serialized_values(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    parsed = json.loads(str(value))
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"Expected a JSON string list, observed: {value!r}")
    return parsed


class TopMultiValueEncoder(TransformerMixin, BaseEstimator):
    """Training-fitted bounded multi-hot encoder for list-valued columns."""

    def __init__(
        self,
        feature_names: tuple[str, ...],
        min_frequency: int = 50,
        max_categories_per_column: int = 50,
    ) -> None:
        self.feature_names = feature_names
        self.min_frequency = min_frequency
        self.max_categories_per_column = max_categories_per_column

    def fit(self, X: Any, y: Any = None) -> "TopMultiValueEncoder":
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != len(self.feature_names):
            raise ValueError("Unexpected multi-value matrix shape")
        self.n_features_in_ = values.shape[1]
        self.categories_: list[tuple[str, ...]] = []
        for column_index in range(values.shape[1]):
            counts: Counter[str] = Counter()
            for raw_value in values[:, column_index]:
                counts.update(set(_parse_serialized_values(raw_value)))
            selected = [
                value
                for value, count in sorted(
                    counts.items(), key=lambda item: (-item[1], item[0].casefold())
                )
                if count >= self.min_frequency
            ][: self.max_categories_per_column]
            self.categories_.append(tuple(selected))
        return self

    def transform(self, X: Any) -> sparse.csr_matrix:
        if not hasattr(self, "categories_"):
            raise RuntimeError("TopMultiValueEncoder must be fitted before transform")
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != len(self.categories_):
            raise ValueError("Unexpected multi-value matrix shape")
        offsets: list[int] = []
        total = 0
        lookups: list[dict[str, int]] = []
        for categories in self.categories_:
            offsets.append(total)
            lookups.append({value: index for index, value in enumerate(categories)})
            total += len(categories)
        row_indices: list[int] = []
        column_indices: list[int] = []
        for row_index, row in enumerate(values):
            for source_index, raw_value in enumerate(row):
                lookup = lookups[source_index]
                for value in set(_parse_serialized_values(raw_value)):
                    local_index = lookup.get(value)
                    if local_index is not None:
                        row_indices.append(row_index)
                        column_indices.append(offsets[source_index] + local_index)
        data = np.ones(len(row_indices), dtype=np.float32)
        return sparse.csr_matrix(
            (data, (row_indices, column_indices)),
            shape=(values.shape[0], total),
            dtype=np.float32,
        )

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if not hasattr(self, "categories_"):
            raise RuntimeError("TopMultiValueEncoder must be fitted first")
        names = [
            f"{source}={value}"
            for source, categories in zip(self.feature_names, self.categories_)
            for value in categories
        ]
        return np.asarray(names, dtype=object)


class TextTfidfTransformer(TransformerMixin, BaseEstimator):
    """Optional bounded TF-IDF transformer for one prepared text column."""

    def __init__(
        self,
        max_features: int = 2_000,
        min_df: int = 10,
        max_df: float = 0.95,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range

    @staticmethod
    def _flatten(X: Any) -> list[str]:
        values = np.asarray(X, dtype=object)
        if values.ndim != 2 or values.shape[1] != 1:
            raise ValueError("TextTfidfTransformer expects exactly one column")
        return ["" if value is None else str(value) for value in values[:, 0]]

    def fit(self, X: Any, y: Any = None) -> "TextTfidfTransformer":
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=self.ngram_range,
            dtype=np.float32,
            strip_accents="unicode",
            sublinear_tf=True,
        )
        self.vectorizer_.fit(self._flatten(X))
        self.n_features_in_ = 1
        return self

    def transform(self, X: Any) -> sparse.csr_matrix:
        if not hasattr(self, "vectorizer_"):
            raise RuntimeError("TextTfidfTransformer must be fitted before transform")
        return self.vectorizer_.transform(self._flatten(X))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if not hasattr(self, "vectorizer_"):
            raise RuntimeError("TextTfidfTransformer must be fitted first")
        return np.asarray(
            [f"about_text={term}" for term in self.vectorizer_.get_feature_names_out()],
            dtype=object,
        )


@dataclass(slots=True)
class PreparedSplit:
    name: str
    app_ids: list[str]
    release_dates: list[str]
    X: np.ndarray
    y: np.ndarray | None
    input_columns: tuple[str, ...]


def normalized_source_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def assert_no_leakage(input_columns: tuple[str, ...]) -> None:
    """Fail loudly if metadata, target, or a raw leakage source enters X."""
    forbidden = {
        TARGET_COLUMN,
        "app_id",
        "release_date",
        "split",
        *(normalized_source_name(column) for column in LEAKAGE_BLACKLIST),
    }
    overlap = forbidden.intersection(input_columns)
    if overlap:
        raise AssertionError(f"Leakage/metadata columns entered model input: {sorted(overlap)}")
    allowed = set(MODEL_INPUT_COLUMNS)
    unknown = set(input_columns) - allowed
    if unknown:
        raise AssertionError(f"Unapproved model inputs: {sorted(unknown)}")


def read_prepared_split(path: Path, *, include_text: bool = False) -> PreparedSplit:
    """Load one compact prepared split for scikit-learn preprocessing."""
    input_columns = MODEL_INPUT_COLUMNS if include_text else CORE_MODEL_INPUT_COLUMNS
    assert_no_leakage(input_columns)
    feature_rows: list[list[Any]] = []
    app_ids: list[str] = []
    release_dates: list[str] = []
    target: list[int] | None = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing header in {path}")
        has_target = TARGET_COLUMN in reader.fieldnames
        if path.name == "final_test_features.csv" and has_target:
            raise AssertionError("Final-test cache unexpectedly exposes the target")
        if not has_target:
            target = None
        for row in reader:
            app_ids.append(row["app_id"])
            release_dates.append(row["release_date"])
            feature_rows.append([row[column] for column in input_columns])
            if target is not None:
                target.append(int(row[TARGET_COLUMN]))
    return PreparedSplit(
        name=path.stem,
        app_ids=app_ids,
        release_dates=release_dates,
        X=np.asarray(feature_rows, dtype=object),
        y=np.asarray(target, dtype=np.int8) if target is not None else None,
        input_columns=input_columns,
    )


def build_preprocessor(*, include_text: bool = False) -> ColumnTransformer:
    """Build an unfitted preprocessor; callers must fit it on training only."""
    input_columns = MODEL_INPUT_COLUMNS if include_text else CORE_MODEL_INPUT_COLUMNS
    assert_no_leakage(input_columns)
    indices = {column: index for index, column in enumerate(input_columns)}
    numeric_indices = [indices[column] for column in NUMERIC_FEATURE_COLUMNS]
    categorical_indices = [indices[column] for column in CATEGORICAL_FEATURE_COLUMNS]
    multi_indices = [indices[column] for column in MULTIVALUE_FEATURE_COLUMNS]
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )
    categorical = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=50,
        max_categories=101,
        dtype=np.float32,
    )
    transformers: list[tuple[str, Any, list[int]]] = [
        ("numeric", numeric, numeric_indices),
        ("bounded_categorical", categorical, categorical_indices),
        (
            "multi_value",
            TopMultiValueEncoder(
                feature_names=MULTIVALUE_FEATURE_COLUMNS,
                min_frequency=50,
                max_categories_per_column=50,
            ),
            multi_indices,
        ),
    ]
    if include_text:
        transformers.append(
            ("description_tfidf", TextTfidfTransformer(), [indices["about_text"]])
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def transformed_matrix_summary(matrix: Any) -> tuple[int, int, float]:
    rows, columns = matrix.shape
    nonzero = matrix.nnz if sparse.issparse(matrix) else int(np.count_nonzero(matrix))
    density = nonzero / (rows * columns) if rows and columns else 0.0
    return columns, nonzero, density
