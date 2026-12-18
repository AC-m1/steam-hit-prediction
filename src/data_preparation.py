"""Leakage-safe Phase 4 cleaning, target construction, and feature derivation."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import (
    EXPECTED_COLUMNS,
    FINAL_TEST_YEAR,
    LEAKAGE_BLACKLIST,
    PRIMARY_ANALYSIS_START_YEAR,
    PRIMARY_TARGET_THRESHOLD,
    TRAIN_END_YEAR,
    VALIDATION_YEAR,
)
from src.data_loading import open_csv_rows
from src.data_profiling import (
    RELEASE_DATE_FORMAT,
    parse_list_value,
    parse_ownership_range,
    write_csv,
)


TARGET_COLUMN = "target_hit"
METADATA_COLUMNS = ("app_id", "release_date", "split")
NUMERIC_FEATURE_COLUMNS = (
    "title_char_count",
    "title_word_count",
    "title_punctuation_count",
    "title_has_digit",
    "release_year",
    "release_month",
    "release_quarter",
    "release_month_sin",
    "release_month_cos",
    "required_age",
    "about_char_count",
    "about_word_count",
    "supported_language_count",
    "full_audio_language_count",
    "website_present",
    "support_url_present",
    "support_email_present",
    "windows",
    "mac",
    "linux",
    "notes_present",
    "notes_char_count",
    "notes_word_count",
    "notes_has_content_warning",
    "developer_present",
    "publisher_present",
    "category_count",
    "genre_count",
    "screenshot_count",
)
CATEGORICAL_FEATURE_COLUMNS = ("developers_raw", "publishers_raw")
MULTIVALUE_FEATURE_COLUMNS = (
    "supported_languages_raw",
    "full_audio_languages_raw",
    "categories_raw",
    "genres_raw",
)
TEXT_FEATURE_COLUMNS = ("about_text",)
MODEL_INPUT_COLUMNS = (
    NUMERIC_FEATURE_COLUMNS
    + CATEGORICAL_FEATURE_COLUMNS
    + MULTIVALUE_FEATURE_COLUMNS
    + TEXT_FEATURE_COLUMNS
)
PREPARED_FEATURE_COLUMNS = METADATA_COLUMNS + MODEL_INPUT_COLUMNS

CONTENT_WARNING_TERMS = (
    "violence",
    "sexual",
    "nudity",
    "mature content",
    "strong language",
    "blood",
    "gore",
)


def normalize_text(value: str) -> str:
    """Collapse whitespace while preserving Unicode text content."""
    return " ".join(value.split())


def parse_boolean(value: str, column: str) -> int:
    normalized = value.strip().casefold()
    if normalized == "true":
        return 1
    if normalized == "false":
        return 0
    raise ValueError(f"Invalid {column} boolean value: {value!r}")


def serialize_values(values: list[str]) -> str:
    """Serialize parsed multi-value data without ambiguous delimiters."""
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def split_for_year(year: int) -> str | None:
    if PRIMARY_ANALYSIS_START_YEAR <= year <= TRAIN_END_YEAR:
        return "train"
    if year == VALIDATION_YEAR:
        return "validation"
    if year == FINAL_TEST_YEAR:
        return "final_test"
    return None


def construct_primary_target(estimated_owners: str) -> int:
    ownership = parse_ownership_range(estimated_owners)
    if ownership is None:
        raise ValueError(f"Invalid ownership range: {estimated_owners!r}")
    return int(ownership[0] >= PRIMARY_TARGET_THRESHOLD)


def derive_feature_row(values: dict[str, str], release_date: datetime) -> tuple[dict[str, Any], Counter[str]]:
    """Derive only features approved by the Phase 3 source-column plan."""
    name = normalize_text(values["Name"])
    about = normalize_text(values["About the game"])
    notes = normalize_text(values["Notes"])

    supported_languages, supported_malformed = parse_list_value(
        values["Supported languages"], "Supported languages"
    )
    full_audio_languages, audio_malformed = parse_list_value(
        values["Full audio languages"], "Full audio languages"
    )
    categories, categories_malformed = parse_list_value(
        values["Categories"], "Categories"
    )
    genres, genres_malformed = parse_list_value(values["Genres"], "Genres")
    screenshots, screenshots_malformed = parse_list_value(
        values["Screenshots"], "Screenshots"
    )
    malformed = Counter(
        {
            "supported_languages_fallback": supported_malformed,
            "full_audio_languages_fallback": audio_malformed,
            "categories_fallback": categories_malformed,
            "genres_fallback": genres_malformed,
            "screenshots_fallback": screenshots_malformed,
        }
    )

    try:
        required_age = int(values["Required age"])
    except ValueError as error:
        raise ValueError(
            f"Invalid Required age for AppID {values['AppID']}: {values['Required age']!r}"
        ) from error
    if required_age < 0:
        raise ValueError(f"Negative Required age for AppID {values['AppID']}")

    month = release_date.month
    month_angle = 2 * math.pi * (month - 1) / 12
    notes_folded = notes.casefold()
    row: dict[str, Any] = {
        "title_char_count": len(name),
        "title_word_count": len(name.split()),
        "title_punctuation_count": sum(
            1 for character in name if not character.isalnum() and not character.isspace()
        ),
        "title_has_digit": int(any(character.isdigit() for character in name)),
        "release_year": release_date.year,
        "release_month": month,
        "release_quarter": (month - 1) // 3 + 1,
        "release_month_sin": round(math.sin(month_angle), 12),
        "release_month_cos": round(math.cos(month_angle), 12),
        "required_age": required_age,
        "about_char_count": len(about),
        "about_word_count": len(about.split()),
        "supported_language_count": len(supported_languages),
        "full_audio_language_count": len(full_audio_languages),
        "website_present": int(bool(values["Website"].strip())),
        "support_url_present": int(bool(values["Support url"].strip())),
        "support_email_present": int(bool(values["Support email"].strip())),
        "windows": parse_boolean(values["Windows"], "Windows"),
        "mac": parse_boolean(values["Mac"], "Mac"),
        "linux": parse_boolean(values["Linux"], "Linux"),
        "notes_present": int(bool(notes)),
        "notes_char_count": len(notes),
        "notes_word_count": len(notes.split()),
        "notes_has_content_warning": int(
            any(term in notes_folded for term in CONTENT_WARNING_TERMS)
        ),
        "developer_present": int(bool(values["Developers"].strip())),
        "publisher_present": int(bool(values["Publishers"].strip())),
        "category_count": len(categories),
        "genre_count": len(genres),
        "screenshot_count": len(screenshots),
        "developers_raw": normalize_text(values["Developers"]),
        "publishers_raw": normalize_text(values["Publishers"]),
        "supported_languages_raw": serialize_values(supported_languages),
        "full_audio_languages_raw": serialize_values(full_audio_languages),
        "categories_raw": serialize_values(categories),
        "genres_raw": serialize_values(genres),
        "about_text": about,
    }
    if set(row) != set(MODEL_INPUT_COLUMNS):
        raise AssertionError("Derived feature schema differs from the frozen model inputs")
    return row, malformed


def feature_manifest_rows() -> list[dict[str, str]]:
    """Describe every prepared field and its allowed modeling role."""
    numeric_sources = {
        "title": {"title_char_count", "title_word_count", "title_punctuation_count", "title_has_digit"},
        "release date": {"release_year", "release_month", "release_quarter", "release_month_sin", "release_month_cos"},
        "required age": {"required_age"},
        "description": {"about_char_count", "about_word_count"},
        "language lists": {"supported_language_count", "full_audio_language_count"},
        "contact metadata": {"website_present", "support_url_present", "support_email_present"},
        "platform flags": {"windows", "mac", "linux"},
        "notes": {"notes_present", "notes_char_count", "notes_word_count", "notes_has_content_warning"},
        "developer/publisher": {"developer_present", "publisher_present"},
        "store classifications": {"category_count", "genre_count"},
        "screenshots": {"screenshot_count"},
    }
    source_by_feature = {
        feature: source
        for source, features in numeric_sources.items()
        for feature in features
    }
    rows = [
        {
            "prepared_column": column,
            "role": "metadata",
            "source": {"app_id": "AppID", "release_date": "Release date", "split": "derived from Release date"}[column],
            "transformation": "Retained for identity/audit only; excluded from X",
            "model_input": "no",
        }
        for column in METADATA_COLUMNS
    ]
    rows.extend(
        {
            "prepared_column": column,
            "role": "numeric predictor",
            "source": source_by_feature[column],
            "transformation": "Deterministic release-time derivation; median impute and scale in training pipeline",
            "model_input": "yes",
        }
        for column in NUMERIC_FEATURE_COLUMNS
    )
    rows.extend(
        {
            "prepared_column": column,
            "role": "bounded categorical predictor",
            "source": "Developers" if column.startswith("developers") else "Publishers",
            "transformation": "Training-fitted rare grouping and bounded one-hot encoding",
            "model_input": "yes",
        }
        for column in CATEGORICAL_FEATURE_COLUMNS
    )
    rows.extend(
        {
            "prepared_column": column,
            "role": "multi-value predictor",
            "source": column.removesuffix("_raw").replace("_", " "),
            "transformation": "Parsed list; training-fitted top-value multi-hot encoding",
            "model_input": "yes",
        }
        for column in MULTIVALUE_FEATURE_COLUMNS
    )
    rows.append(
        {
            "prepared_column": "about_text",
            "role": "optional text predictor",
            "source": "About the game",
            "transformation": "Training-fitted bounded TF-IDF augmentation; disabled in core preprocessor",
            "model_input": "optional",
        }
    )
    rows.append(
        {
            "prepared_column": TARGET_COLUMN,
            "role": "target",
            "source": "Estimated owners lower bound",
            "transformation": f"1 when lower bound >= {PRIMARY_TARGET_THRESHOLD}; absent from final-test cache",
            "model_input": "no",
        }
    )
    return rows


def run_data_preparation(
    csv_path: Path, processed_dir: Path, reports_dir: Path
) -> dict[str, Any]:
    """Stream raw data once and write split-specific, leakage-safe caches."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": processed_dir / "train_prepared.csv",
        "validation": processed_dir / "validation_prepared.csv",
        "final_test": processed_dir / "final_test_features.csv",
    }
    temporary_paths = {
        split: path.with_suffix(path.suffix + ".tmp") for split, path in paths.items()
    }
    counts: Counter[str] = Counter()
    malformed_counts: Counter[str] = Counter()
    seen_app_ids: set[str] = set()

    try:
        with ExitStack() as stack:
            writers: dict[str, csv.DictWriter] = {}
            for split, temp_path in temporary_paths.items():
                handle = stack.enter_context(
                    temp_path.open("w", encoding="utf-8", newline="")
                )
                fieldnames = list(PREPARED_FEATURE_COLUMNS)
                if split != "final_test":
                    fieldnames.append(TARGET_COLUMN)
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writers[split] = writer

            with open_csv_rows(csv_path) as source:
                for raw_row in source:
                    counts["raw_rows"] += 1
                    if len(raw_row) != len(EXPECTED_COLUMNS):
                        raise ValueError(
                            f"Malformed CSV row {counts['raw_rows']}: expected "
                            f"{len(EXPECTED_COLUMNS)} fields, observed {len(raw_row)}"
                        )
                    values = dict(zip(source.header, raw_row))
                    try:
                        release_date = datetime.strptime(
                            values["Release date"], RELEASE_DATE_FORMAT
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid release date for AppID {values['AppID']}: "
                            f"{values['Release date']!r}"
                        ) from error

                    year = release_date.year
                    if year < PRIMARY_ANALYSIS_START_YEAR:
                        counts["excluded_before_start_year"] += 1
                        continue
                    if year > FINAL_TEST_YEAR:
                        counts["excluded_after_test_year"] += 1
                        continue
                    if "dedicated server" in values["Name"].casefold():
                        counts["excluded_dedicated_server"] += 1
                        continue

                    app_id = values["AppID"].strip()
                    if not app_id or app_id in seen_app_ids:
                        raise ValueError(f"Blank or duplicate eligible AppID: {app_id!r}")
                    seen_app_ids.add(app_id)
                    split = split_for_year(year)
                    if split is None:
                        raise AssertionError(f"Eligible year {year} has no split")

                    features, malformed = derive_feature_row(values, release_date)
                    malformed_counts.update(malformed)
                    output_row: dict[str, Any] = {
                        "app_id": app_id,
                        "release_date": release_date.date().isoformat(),
                        "split": split,
                        **features,
                    }
                    if split != "final_test":
                        output_row[TARGET_COLUMN] = construct_primary_target(
                            values["Estimated owners"]
                        )
                        counts[f"{split}_hits"] += output_row[TARGET_COLUMN]
                    writers[split].writerow(output_row)
                    counts[f"{split}_rows"] += 1

        for split, path in paths.items():
            temporary_paths[split].replace(path)
    except Exception:
        for temporary_path in temporary_paths.values():
            temporary_path.unlink(missing_ok=True)
        raise

    eligible_count = sum(counts[f"{split}_rows"] for split in paths)
    cleaning_rows = [
        {
            "step": 0,
            "action": "Raw parsed rows",
            "rows_before": counts["raw_rows"],
            "rows_removed": 0,
            "rows_after": counts["raw_rows"],
            "reason": "Phase 2 schema-validated source; raw file unchanged",
        },
        {
            "step": 1,
            "action": f"Exclude release year before {PRIMARY_ANALYSIS_START_YEAR}",
            "rows_before": counts["raw_rows"],
            "rows_removed": counts["excluded_before_start_year"],
            "rows_after": counts["raw_rows"] - counts["excluded_before_start_year"],
            "reason": "Frozen Phase 3 analysis-period boundary",
        },
        {
            "step": 2,
            "action": f"Exclude release year after {FINAL_TEST_YEAR}",
            "rows_before": counts["raw_rows"] - counts["excluded_before_start_year"],
            "rows_removed": counts["excluded_after_test_year"],
            "rows_after": counts["raw_rows"] - counts["excluded_before_start_year"] - counts["excluded_after_test_year"],
            "reason": "2025-2026 outcomes are immature; 2026 is partial",
        },
        {
            "step": 3,
            "action": "Exclude title containing Dedicated Server",
            "rows_before": counts["raw_rows"] - counts["excluded_before_start_year"] - counts["excluded_after_test_year"],
            "rows_removed": counts["excluded_dedicated_server"],
            "rows_after": eligible_count,
            "reason": "Frozen narrow product-scope rule for clear infrastructure",
        },
    ]
    write_csv(
        reports_dir / "data_cleaning_log.csv",
        list(cleaning_rows[0].keys()),
        cleaning_rows,
    )
    manifest = feature_manifest_rows()
    write_csv(
        reports_dir / "tables" / "prepared_feature_manifest.csv",
        list(manifest[0].keys()),
        manifest,
    )
    split_rows = []
    for split in ("train", "validation", "final_test"):
        row_count = counts[f"{split}_rows"]
        disclose = split != "final_test"
        hits = counts[f"{split}_hits"] if disclose else ""
        split_rows.append(
            {
                "split": split,
                "row_count": row_count,
                "target_column_present": "yes" if disclose else "no",
                "hit_count": hits,
                "hit_rate": round(hits / row_count, 6) if disclose else "",
                "prepared_file": paths[split].relative_to(processed_dir.parent.parent).as_posix(),
            }
        )
    write_csv(
        reports_dir / "tables" / "prepared_split_summary.csv",
        list(split_rows[0].keys()),
        split_rows,
    )
    parsing_rows = [
        {
            "check": check,
            "affected_rows": count,
            "handling": "Flagged comma fallback inherited from Phase 2 parser; no row removed",
        }
        for check, count in sorted(malformed_counts.items())
        if count
    ]
    if not parsing_rows:
        parsing_rows = [
            {
                "check": "multi_value_parser_fallback",
                "affected_rows": 0,
                "handling": "No fallback required; no row removed",
            }
        ]
    write_csv(
        reports_dir / "tables" / "preparation_quality_summary.csv",
        list(parsing_rows[0].keys()),
        parsing_rows,
    )
    return {
        "raw_count": counts["raw_rows"],
        "eligible_count": eligible_count,
        "train_count": counts["train_rows"],
        "validation_count": counts["validation_rows"],
        "final_test_count": counts["final_test_rows"],
        "paths": paths,
    }


def validate_prepared_headers(processed_dir: Path) -> None:
    """Fail if cache headers expose a target or known leakage field to X."""
    expected_features = set(PREPARED_FEATURE_COLUMNS)
    for split, filename in (
        ("train", "train_prepared.csv"),
        ("validation", "validation_prepared.csv"),
        ("final_test", "final_test_features.csv"),
    ):
        path = processed_dir / filename
        with path.open("r", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        expected = expected_features | ({TARGET_COLUMN} if split != "final_test" else set())
        if set(header) != expected or len(header) != len(expected):
            raise AssertionError(f"Unexpected {split} prepared header: {header}")
        if split == "final_test" and TARGET_COLUMN in header:
            raise AssertionError("Final-test feature cache must not contain its target")
        forbidden_raw = set(LEAKAGE_BLACKLIST) & set(header)
        if forbidden_raw:
            raise AssertionError(f"Raw leakage columns entered prepared data: {forbidden_raw}")
