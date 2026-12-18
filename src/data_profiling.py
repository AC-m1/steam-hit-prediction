"""Streaming dataset profiling for the Phase 2 data-understanding audit."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import logging
import math
import re
import tracemalloc
from array import array
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.data_loading import open_csv_rows


LOGGER = logging.getLogger(__name__)
RELEASE_DATE_FORMAT = "%b %d, %Y"
STEAM_LAUNCH_DATE = date(2003, 9, 12)
NEAR_CONSTANT_THRESHOLD = 0.99

NUMERIC_COLUMNS = {
    "AppID": "integer",
    "Peak CCU": "integer",
    "Required age": "integer",
    "Price": "float",
    "Discount": "integer",
    "DLC count": "integer",
    "Metacritic score": "integer",
    "User score": "integer",
    "Positive": "integer",
    "Negative": "integer",
    "Achievements": "integer",
    "Recommendations": "integer",
    "Average playtime forever": "integer",
    "Average playtime two weeks": "integer",
    "Median playtime forever": "integer",
    "Median playtime two weeks": "integer",
}

BOOLEAN_COLUMNS = {"Windows", "Mac", "Linux"}
LIST_COLUMNS = {
    "Supported languages",
    "Full audio languages",
    "Developers",
    "Publishers",
    "Categories",
    "Genres",
    "Tags",
    "Screenshots",
}

NON_GAME_INDICATOR_NAMES = (
    "name_soundtrack_or_ost",
    "name_demo",
    "name_playtest",
    "name_dedicated_server",
    "name_explicit_dlc",
    "name_artbook",
    "software_or_tool_genre",
)

EXACT_COUNTER_COLUMNS = {
    "Estimated owners",
    "Required age",
    "Price",
    "Discount",
    "DLC count",
    "Windows",
    "Mac",
    "Linux",
    "Metacritic score",
    "User score",
    "Achievements",
}

COLUMN_TYPES = {
    "AppID": "integer identifier",
    "Name": "text identifier",
    "Release date": "date",
    "Estimated owners": "integer interval",
    "Peak CCU": "integer outcome",
    "Required age": "integer metadata",
    "Price": "decimal monetary snapshot",
    "Discount": "integer percentage snapshot",
    "DLC count": "integer snapshot",
    "About the game": "long text",
    "Supported languages": "list-like categorical",
    "Full audio languages": "list-like categorical",
    "Reviews": "long text editorial quotes",
    "Header image": "URL",
    "Website": "URL",
    "Support url": "URL",
    "Support email": "email/text identifier",
    "Windows": "boolean",
    "Mac": "boolean",
    "Linux": "boolean",
    "Metacritic score": "integer outcome",
    "Metacritic url": "URL outcome indicator",
    "User score": "integer outcome",
    "Positive": "integer outcome",
    "Negative": "integer outcome",
    "Achievements": "integer snapshot",
    "Recommendations": "integer outcome",
    "Notes": "long text",
    "Average playtime forever": "integer outcome minutes",
    "Average playtime two weeks": "integer outcome minutes",
    "Median playtime forever": "integer outcome minutes",
    "Median playtime two weeks": "integer outcome minutes",
    "Developers": "list-like high-cardinality categorical",
    "Publishers": "list-like high-cardinality categorical",
    "Categories": "list-like categorical",
    "Genres": "list-like categorical",
    "Tags": "list-like community categorical",
    "Screenshots": "list-like URL",
}

COLUMN_NOTES = {
    "Estimated owners": "Observed as coarse lower-upper ranges, not exact ownership.",
    "Price": "Current snapshot price; the source does not identify it as launch price.",
    "Discount": "Time-varying current promotion field.",
    "Reviews": "Editorial quotes, not the numeric count of Steam user reviews.",
    "Metacritic score": "Zero appears to encode no recorded score for most rows.",
    "User score": "Zero appears to encode no recorded score for nearly all rows.",
    "Tags": "Community/store tags can accumulate after release.",
}

SUCCESS_METRIC_COLUMNS = (
    "estimated_owner_lower",
    "estimated_owner_upper",
    "estimated_owner_midpoint",
    "peak_ccu",
    "positive_reviews",
    "negative_reviews",
    "total_user_reviews",
    "recommendations",
    "average_playtime_forever_minutes",
    "median_playtime_forever_minutes",
    "current_price",
    "estimated_gross_revenue_proxy_current_price_x_owner_midpoint",
)


class HyperLogLog:
    """Small-memory approximate distinct counter using 4,096 registers."""

    def __init__(self, precision: int = 12) -> None:
        self.precision = precision
        self.register_count = 1 << precision
        self.registers = bytearray(self.register_count)

    def add(self, value: str) -> None:
        digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        index = number >> (64 - self.precision)
        remainder_bits = 64 - self.precision
        remainder = number & ((1 << remainder_bits) - 1)
        rank = (
            remainder_bits - remainder.bit_length() + 1
            if remainder
            else remainder_bits + 1
        )
        if rank > self.registers[index]:
            self.registers[index] = rank

    def estimate(self) -> int:
        m = self.register_count
        alpha = 0.7213 / (1 + 1.079 / m)
        harmonic = sum(2.0 ** (-register) for register in self.registers)
        raw_estimate = alpha * m * m / harmonic
        zero_registers = self.registers.count(0)
        if raw_estimate <= 2.5 * m and zero_registers:
            raw_estimate = m * math.log(m / zero_registers)
        return max(0, round(raw_estimate))


@dataclass
class ColumnStats:
    name: str
    exact_counter: Counter[str] | None = None
    missing_count: int = 0
    non_missing_count: int = 0
    total_length: int = 0
    min_length: int | None = None
    max_length: int = 0
    examples: list[str] = field(default_factory=list)
    distinct: HyperLogLog = field(default_factory=HyperLogLog)

    def add(self, raw_value: str) -> None:
        value = raw_value.strip()
        if not value:
            self.missing_count += 1
            return
        self.non_missing_count += 1
        length = len(value)
        self.total_length += length
        self.min_length = length if self.min_length is None else min(self.min_length, length)
        self.max_length = max(self.max_length, length)
        self.distinct.add(value)
        if self.exact_counter is not None:
            self.exact_counter[value] += 1
        if len(self.examples) < 3:
            rendered = " ".join(value.split())[:100]
            if rendered not in self.examples:
                self.examples.append(rendered)


@dataclass
class NumericStats:
    count: int = 0
    invalid_count: int = 0
    zero_count: int = 0
    negative_count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    total: float = 0.0

    def add(self, raw_value: str) -> float | None:
        value = raw_value.strip()
        if not value:
            return None
        try:
            number = float(value)
        except ValueError:
            self.invalid_count += 1
            return None
        if not math.isfinite(number):
            self.invalid_count += 1
            return None
        self.count += 1
        self.total += number
        self.zero_count += number == 0
        self.negative_count += number < 0
        self.minimum = number if self.minimum is None else min(self.minimum, number)
        self.maximum = number if self.maximum is None else max(self.maximum, number)
        return number


@dataclass
class ListStats:
    keep_frequencies: bool = True
    nonblank_rows: int = 0
    malformed_rows: int = 0
    total_elements: int = 0
    max_elements_per_row: int = 0
    elements: HyperLogLog = field(default_factory=HyperLogLog)
    frequencies: Counter[str] = field(default_factory=Counter)
    malformed_examples: list[str] = field(default_factory=list)

    def add(self, raw_value: str, column: str) -> list[str]:
        if not raw_value.strip():
            return []
        values, malformed = parse_list_value(raw_value, column)
        self.nonblank_rows += 1
        self.malformed_rows += malformed
        if malformed and len(self.malformed_examples) < 5:
            compact = " ".join(raw_value.split())
            rendered = (
                compact
                if len(compact) <= 240
                else f"{compact[:115]} ... {compact[-115:]}"
            )
            self.malformed_examples.append(rendered)
        self.total_elements += len(values)
        self.max_elements_per_row = max(self.max_elements_per_row, len(values))
        for value in values:
            self.elements.add(value)
            if self.keep_frequencies:
                self.frequencies[value] += 1
        return values


def parse_list_value(raw_value: str, column: str) -> tuple[list[str], int]:
    """Parse list-like fields, returning values and a malformed-value flag."""
    value = raw_value.strip()
    malformed = 0
    if column in {"Supported languages", "Full audio languages"}:
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()], 0
            malformed = 1
        except (SyntaxError, ValueError):
            malformed = 1
        left_bracket = value.find("[")
        right_bracket = value.rfind("]")
        fallback = (
            value[left_bracket + 1 : right_bracket]
            if left_bracket >= 0 and right_bracket > left_bracket
            else value.strip("[]")
        )
        values = [
            item.strip().strip("'\"")
            for item in fallback.split(",")
            if item.strip().strip("'\"")
        ]
        return values, malformed
    if column in {"Developers", "Publishers"}:
        # Commas are both a possible separator and part of legal company names.
        # Treat the raw field as one value until source provenance defines escaping.
        return [value], 0
    values = [item.strip() for item in value.split(",") if item.strip()]
    return values, malformed


def parse_ownership_range(raw_value: str) -> tuple[int, int] | None:
    """Parse an ownership interval such as ``0 - 20000``."""
    match = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", raw_value)
    if not match:
        return None
    lower, upper = (int(match.group(1)), int(match.group(2)))
    if lower > upper:
        return None
    return lower, upper


def safe_float(raw_value: str) -> float | None:
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def exact_quantile(sorted_values: list[float], probability: float) -> float | None:
    """Return a linearly interpolated quantile for sorted finite values."""
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    fraction = position - lower_index
    return (
        sorted_values[lower_index] * (1 - fraction)
        + sorted_values[upper_index] * fraction
    )


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a UTF-8 CSV with a stable header and newline convention."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_leakage_categories() -> dict[str, str]:
    audit_path = PROJECT_ROOT / "reports" / "data_leakage_audit.csv"
    if not audit_path.is_file():
        return {}
    with audit_path.open("r", encoding="utf-8", newline="") as stream:
        return {
            row["column"]: row["preliminary_category"]
            for row in csv.DictReader(stream)
        }


def non_game_indicators(values: dict[str, str]) -> set[str]:
    """Return conservative text-based indicators; these are not exclusions."""
    name = values["Name"].casefold()
    metadata = " ".join(
        [values["Genres"], values["Categories"], values["Tags"]]
    ).casefold()
    indicators: set[str] = set()
    if "soundtrack" in name or re.search(r"\bost\b", name):
        indicators.add("name_soundtrack_or_ost")
    if re.search(r"\bdemo\b", name):
        indicators.add("name_demo")
    if "playtest" in name:
        indicators.add("name_playtest")
    if "dedicated server" in name:
        indicators.add("name_dedicated_server")
    if re.search(r"\b(dlc|downloadable content)\b", name):
        indicators.add("name_explicit_dlc")
    if re.search(r"\b(artbook|art book)\b", name):
        indicators.add("name_artbook")
    if any(
        term in metadata
        for term in (
            "software training",
            "utilities",
            "design & illustration",
            "audio production",
            "video production",
            "web publishing",
            "game development",
            "animation & modeling",
            "photo editing",
        )
    ):
        indicators.add("software_or_tool_genre")
    return indicators


def potential_target_rows() -> list[dict[str, str]]:
    return [
        {
            "measure": "Estimated owners",
            "source_columns": "Estimated owners",
            "business_interpretation": "Reach/adoption proxy",
            "strengths": "Broadly available and directly related to market reach",
            "limitations": "Coarse ranges; snapshot estimate; 0-0 bin; not exact sales",
            "recommended_role": "Primary target candidate for Phase 3 comparison",
        },
        {
            "measure": "Total user reviews",
            "source_columns": "Positive + Negative",
            "business_interpretation": "Observed audience engagement/reception volume",
            "strengths": "Exact count in the snapshot; more granular than owner ranges",
            "limitations": "Reviews are not purchases; propensity to review varies",
            "recommended_role": "Alternative target and sensitivity analysis",
        },
        {
            "measure": "Peak CCU",
            "source_columns": "Peak CCU",
            "business_interpretation": "Peak concurrent audience size",
            "strengths": "Captures concentrated player attention",
            "limitations": "Strongly age/event dependent; peak timing is unspecified",
            "recommended_role": "Alternative popularity target",
        },
        {
            "measure": "Recommendations",
            "source_columns": "Recommendations",
            "business_interpretation": "Observed recommendation volume",
            "strengths": "Related to audience response",
            "limitations": "Many zeros; definition/source timing requires confirmation",
            "recommended_role": "Secondary descriptive outcome",
        },
        {
            "measure": "Estimated gross revenue proxy",
            "source_columns": "Price x ownership-range midpoint",
            "business_interpretation": "Very rough commercial scale proxy",
            "strengths": "Combines reach with a monetary field",
            "limitations": "Current price is not launch or realized price; ignores discounts, regional pricing, refunds, taxes, platform share, keys, and range uncertainty",
            "recommended_role": "Sensitivity analysis only; never label actual revenue",
        },
        {
            "measure": "Lifetime playtime",
            "source_columns": "Average/Median playtime forever",
            "business_interpretation": "Observed player engagement",
            "strengths": "Adds an engagement dimension",
            "limitations": "Post-release, age-dependent, highly skewed, and not commercial success",
            "recommended_role": "Descriptive outcome only",
        },
        {
            "measure": "Metacritic/User score",
            "source_columns": "Metacritic score; User score",
            "business_interpretation": "Critical/user acclaim",
            "strengths": "Can distinguish acclaim from scale",
            "limitations": "Extremely sparse/zero-coded and not equivalent to a market hit",
            "recommended_role": "Descriptive outcome; not the primary hit target",
        },
    ]


def profile_dataset(csv_path: Path, output_dir: Path) -> dict[str, Any]:
    """Profile the raw dataset in one streaming pass and write audit tables."""
    tracemalloc.start()
    output_dir.mkdir(parents=True, exist_ok=True)
    leakage_categories = load_leakage_categories()

    row_count = 0
    malformed_row_count = 0
    exact_duplicate_rows = 0
    duplicate_app_id_rows = 0
    duplicate_name_rows = 0
    seen_row_hashes: set[bytes] = set()
    seen_app_ids: set[str] = set()
    name_counts: Counter[str] = Counter()
    release_dates: list[date] = []
    release_year_counts: Counter[int] = Counter()
    invalid_release_dates = 0
    pre_steam_release_dates = 0
    future_release_dates = 0
    ownership_invalid = 0
    ownership_lower_gt_upper = 0
    ownership_zero_zero = 0
    ownership_counts: Counter[str] = Counter()
    non_game_counts: Counter[str] = Counter()
    non_game_examples: dict[str, list[dict[str, str]]] = {
        indicator: [] for indicator in NON_GAME_INDICATOR_NAMES
    }
    rows_with_non_game_indicator = 0
    free_snapshot_counts: Counter[str] = Counter()

    column_stats: dict[str, ColumnStats] = {}
    numeric_stats = {column: NumericStats() for column in NUMERIC_COLUMNS}
    list_stats = {
        column: ListStats(keep_frequencies=column != "Screenshots")
        for column in LIST_COLUMNS
    }
    success_values = {metric: array("d") for metric in SUCCESS_METRIC_COLUMNS}

    with open_csv_rows(csv_path) as source:
        header = source.header
        column_stats = {
            column: ColumnStats(
                name=column,
                exact_counter=Counter() if column in EXACT_COUNTER_COLUMNS else None,
            )
            for column in header
        }

        for raw_row in source:
            row_count += 1
            if len(raw_row) != len(header):
                malformed_row_count += 1
                continue

            row_digest = hashlib.blake2b(
                "\x1f".join(raw_row).encode("utf-8"), digest_size=16
            ).digest()
            if row_digest in seen_row_hashes:
                exact_duplicate_rows += 1
            else:
                seen_row_hashes.add(row_digest)

            values = dict(zip(header, raw_row))
            app_id = values["AppID"].strip()
            if app_id in seen_app_ids:
                duplicate_app_id_rows += 1
            elif app_id:
                seen_app_ids.add(app_id)

            name = values["Name"].strip()
            if name_counts[name]:
                duplicate_name_rows += 1
            if name:
                name_counts[name] += 1

            for column, value in values.items():
                column_stats[column].add(value)

            parsed_numeric: dict[str, float | None] = {}
            for column, stats in numeric_stats.items():
                parsed_numeric[column] = stats.add(values[column])

            release_raw = values["Release date"].strip()
            try:
                release_date = datetime.strptime(
                    release_raw, RELEASE_DATE_FORMAT
                ).date()
                release_dates.append(release_date)
                release_year_counts[release_date.year] += 1
                pre_steam_release_dates += release_date < STEAM_LAUNCH_DATE
                future_release_dates += release_date > date.today()
            except ValueError:
                invalid_release_dates += 1

            ownership_raw = values["Estimated owners"].strip()
            ownership_counts[ownership_raw or "<blank>"] += 1
            ownership = parse_ownership_range(ownership_raw)
            if ownership is None:
                ownership_invalid += 1
            else:
                owner_lower, owner_upper = ownership
                ownership_lower_gt_upper += owner_lower > owner_upper
                ownership_zero_zero += owner_lower == 0 and owner_upper == 0
                owner_midpoint = (owner_lower + owner_upper) / 2
                success_values["estimated_owner_lower"].append(owner_lower)
                success_values["estimated_owner_upper"].append(owner_upper)
                success_values["estimated_owner_midpoint"].append(owner_midpoint)

                price = parsed_numeric["Price"]
                if price is not None:
                    success_values[
                        "estimated_gross_revenue_proxy_current_price_x_owner_midpoint"
                    ].append(price * owner_midpoint)

            metric_mapping = {
                "peak_ccu": parsed_numeric["Peak CCU"],
                "positive_reviews": parsed_numeric["Positive"],
                "negative_reviews": parsed_numeric["Negative"],
                "recommendations": parsed_numeric["Recommendations"],
                "average_playtime_forever_minutes": parsed_numeric[
                    "Average playtime forever"
                ],
                "median_playtime_forever_minutes": parsed_numeric[
                    "Median playtime forever"
                ],
                "current_price": parsed_numeric["Price"],
            }
            for metric, number in metric_mapping.items():
                if number is not None:
                    success_values[metric].append(number)

            positive = parsed_numeric["Positive"]
            negative = parsed_numeric["Negative"]
            if positive is not None and negative is not None:
                success_values["total_user_reviews"].append(positive + negative)

            price = parsed_numeric["Price"]
            discount = parsed_numeric["Discount"]
            genre_values = {
                item.strip() for item in values["Genres"].split(",") if item.strip()
            }
            price_zero = price == 0
            free_to_play_genre = "Free To Play" in genre_values
            free_snapshot_counts["current_price_zero"] += price_zero
            free_snapshot_counts["free_to_play_genre"] += free_to_play_genre
            free_snapshot_counts["both_price_zero_and_free_to_play_genre"] += (
                price_zero and free_to_play_genre
            )
            free_snapshot_counts["price_zero_without_free_to_play_genre"] += (
                price_zero and not free_to_play_genre
            )
            free_snapshot_counts["free_to_play_genre_with_nonzero_price"] += (
                free_to_play_genre and not price_zero
            )
            free_snapshot_counts["price_zero_with_100_percent_discount"] += (
                price_zero and discount == 100
            )
            free_snapshot_counts["any_nonzero_discount"] += (
                discount is not None and discount > 0
            )

            for column, stats in list_stats.items():
                stats.add(values[column], column)

            indicators = non_game_indicators(values)
            if indicators:
                rows_with_non_game_indicator += 1
                for indicator in indicators:
                    non_game_counts[indicator] += 1
                    if len(non_game_examples[indicator]) < 10:
                        non_game_examples[indicator].append(
                            {
                                "indicator": indicator,
                                "AppID": app_id,
                                "Name": name,
                            }
                        )

    current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del current_memory

    valid_row_count = row_count - malformed_row_count
    release_min = min(release_dates) if release_dates else None
    release_max = max(release_dates) if release_dates else None

    column_profile_rows: list[dict[str, Any]] = []
    for column in header:
        stats = column_stats[column]
        numeric = numeric_stats.get(column)
        if column == "AppID":
            distinct_count = len(seen_app_ids)
            cardinality_method = "exact set"
        elif column == "Name":
            distinct_count = len(name_counts)
            cardinality_method = "exact set"
        elif stats.exact_counter is not None:
            distinct_count = len(stats.exact_counter)
            cardinality_method = "exact counter"
        else:
            distinct_count = stats.distinct.estimate()
            cardinality_method = "HyperLogLog estimate (p=12)"

        mode_candidates: list[tuple[str, int]] = []
        if stats.missing_count:
            mode_candidates.append(("<blank>", stats.missing_count))
        if stats.exact_counter:
            mode_candidates.append(stats.exact_counter.most_common(1)[0])
        if numeric is not None and numeric.zero_count:
            mode_candidates.append(("0", numeric.zero_count))
        mode_value, mode_count = max(mode_candidates, key=lambda item: item[1]) if mode_candidates else ("not calculated", 0)
        mode_pct = mode_count / valid_row_count if valid_row_count else 0

        column_profile_rows.append(
            {
                "column": column,
                "observed_type": COLUMN_TYPES.get(column, "unclassified"),
                "preliminary_role": leakage_categories.get(column, "unclassified"),
                "non_missing_count": stats.non_missing_count,
                "missing_count": stats.missing_count,
                "missing_pct": round(stats.missing_count / valid_row_count, 6),
                "distinct_non_missing": distinct_count,
                "cardinality_method": cardinality_method,
                "minimum": numeric.minimum if numeric else "",
                "maximum": numeric.maximum if numeric else "",
                "mean": (
                    numeric.total / numeric.count
                    if numeric is not None and numeric.count
                    else ""
                ),
                "invalid_numeric_count": numeric.invalid_count if numeric else "",
                "zero_count": numeric.zero_count if numeric else "",
                "negative_count": numeric.negative_count if numeric else "",
                "minimum_text_length": stats.min_length if stats.min_length is not None else "",
                "maximum_text_length": stats.max_length,
                "mean_text_length": (
                    stats.total_length / stats.non_missing_count
                    if stats.non_missing_count
                    else ""
                ),
                "mode_candidate": mode_value,
                "mode_candidate_count": mode_count,
                "mode_candidate_pct": round(mode_pct, 6),
                "constant_flag": mode_count == valid_row_count,
                "near_constant_flag": mode_pct >= NEAR_CONSTANT_THRESHOLD,
                "examples": " | ".join(stats.examples),
                "notes": COLUMN_NOTES.get(column, ""),
            }
        )

    missing_rows = [
        {
            "column": row["column"],
            "missing_count": row["missing_count"],
            "missing_pct": row["missing_pct"],
            "non_missing_count": row["non_missing_count"],
        }
        for row in sorted(
            column_profile_rows,
            key=lambda item: (-item["missing_count"], item["column"]),
        )
    ]

    categorical_rows: list[dict[str, Any]] = []
    frequency_rows: list[dict[str, Any]] = []
    for column in sorted(LIST_COLUMNS):
        stats = list_stats[column]
        top_elements = stats.frequencies.most_common(10)
        categorical_rows.append(
            {
                "column": column,
                "nonblank_rows": stats.nonblank_rows,
                "malformed_rows": stats.malformed_rows,
                "distinct_raw_values_estimate": column_stats[column].distinct.estimate(),
                "distinct_elements_estimate": stats.elements.estimate(),
                "mean_elements_per_nonblank_row": (
                    stats.total_elements / stats.nonblank_rows
                    if stats.nonblank_rows
                    else 0
                ),
                "max_elements_per_row": stats.max_elements_per_row,
                "top_elements": " | ".join(
                    f"{value} ({count})" for value, count in top_elements
                ),
                "parsing_note": (
                    "Python-list syntax parsed with literal_eval; comma fallback used"
                    if column in {"Supported languages", "Full audio languages"}
                    else "Raw combination retained because commas inside company names are ambiguous"
                    if column in {"Developers", "Publishers"}
                    else "Comma-separated snapshot field"
                ),
                "malformed_examples": " | ".join(stats.malformed_examples),
            }
        )
        for rank, (value, count) in enumerate(
            stats.frequencies.most_common(50), start=1
        ):
            frequency_rows.append(
                {
                    "column": column,
                    "rank": rank,
                    "value": value,
                    "row_occurrence_count": count,
                    "row_occurrence_pct": round(count / valid_row_count, 6),
                }
            )

    success_summary_rows: list[dict[str, Any]] = []
    for metric, values in success_values.items():
        ordered = sorted(values)
        count = len(ordered)
        success_summary_rows.append(
            {
                "measure": metric,
                "count": count,
                "zero_count": sum(value == 0 for value in ordered),
                "zero_pct": round(sum(value == 0 for value in ordered) / count, 6) if count else "",
                "minimum": ordered[0] if ordered else "",
                "p25": exact_quantile(ordered, 0.25),
                "median": exact_quantile(ordered, 0.50),
                "p75": exact_quantile(ordered, 0.75),
                "p90": exact_quantile(ordered, 0.90),
                "p95": exact_quantile(ordered, 0.95),
                "p99": exact_quantile(ordered, 0.99),
                "maximum": ordered[-1] if ordered else "",
                "mean": sum(ordered) / count if count else "",
                "interpretation_note": (
                    "Not actual revenue; uses current price and ownership midpoint"
                    if metric.startswith("estimated_gross_revenue_proxy")
                    else "Snapshot outcome distribution"
                ),
            }
        )

    ownership_rows = [
        {
            "ownership_range": ownership_range,
            "count": count,
            "pct": round(count / valid_row_count, 6),
            "lower_bound": (
                parse_ownership_range(ownership_range)[0]
                if parse_ownership_range(ownership_range)
                else ""
            ),
            "upper_bound": (
                parse_ownership_range(ownership_range)[1]
                if parse_ownership_range(ownership_range)
                else ""
            ),
            "midpoint": (
                sum(parse_ownership_range(ownership_range)) / 2
                if parse_ownership_range(ownership_range)
                else ""
            ),
        }
        for ownership_range, count in sorted(
            ownership_counts.items(),
            key=lambda item: (
                parse_ownership_range(item[0])[0]
                if parse_ownership_range(item[0])
                else math.inf,
                parse_ownership_range(item[0])[1]
                if parse_ownership_range(item[0])
                else math.inf,
            ),
        )
    ]

    release_year_rows = [
        {
            "release_year": year,
            "game_count": count,
            "pct": round(count / valid_row_count, 6),
        }
        for year, count in sorted(release_year_counts.items())
    ]

    non_game_rows = [
        {
            "indicator": indicator,
            "matching_rows": non_game_counts[indicator],
            "matching_pct": round(non_game_counts[indicator] / valid_row_count, 6),
            "interpretation": "Screening signal only; inspect records before exclusion",
        }
        for indicator in NON_GAME_INDICATOR_NAMES
    ]
    non_game_rows.insert(
        0,
        {
            "indicator": "any_listed_indicator",
            "matching_rows": rows_with_non_game_indicator,
            "matching_pct": round(rows_with_non_game_indicator / valid_row_count, 6),
            "interpretation": "Union of overlapping text-based indicators; not a confirmed non-game count",
        },
    )
    non_game_example_rows = [
        row
        for indicator in NON_GAME_INDICATOR_NAMES
        for row in non_game_examples[indicator]
    ]

    duplicate_name_rows_output = [
        {
            "Name": name,
            "record_count": count,
            "duplicate_rows_beyond_first": count - 1,
        }
        for name, count in sorted(
            name_counts.items(), key=lambda item: (-item[1], item[0].casefold())
        )
        if count > 1
    ]

    free_snapshot_notes = {
        "current_price_zero": "Current snapshot price equals zero; not necessarily permanent free-to-play status",
        "free_to_play_genre": "Genres contains the explicit Free To Play label",
        "both_price_zero_and_free_to_play_genre": "Agreement between current zero price and genre label",
        "price_zero_without_free_to_play_genre": "Could include temporary promotions or products not labeled Free To Play",
        "free_to_play_genre_with_nonzero_price": "Potential labeling or snapshot inconsistency requiring review",
        "price_zero_with_100_percent_discount": "Current zero price coincides with a full discount",
        "any_nonzero_discount": "Confirms the price/discount fields are time-varying snapshot values",
    }
    free_snapshot_rows = [
        {
            "metric": metric,
            "count": free_snapshot_counts[metric],
            "pct": round(free_snapshot_counts[metric] / valid_row_count, 6),
            "notes": free_snapshot_notes[metric],
        }
        for metric in free_snapshot_notes
    ]

    descriptive_rows = []
    for column in NUMERIC_COLUMNS:
        stats = numeric_stats[column]
        descriptive_rows.append(
            {
                "column": column,
                "count": stats.count,
                "missing_count": column_stats[column].missing_count,
                "invalid_count": stats.invalid_count,
                "zero_count": stats.zero_count,
                "zero_pct": round(stats.zero_count / stats.count, 6) if stats.count else "",
                "negative_count": stats.negative_count,
                "minimum": stats.minimum,
                "mean": stats.total / stats.count if stats.count else "",
                "maximum": stats.maximum,
            }
        )

    quality_rows = [
        {
            "check": "malformed_csv_rows",
            "count": malformed_row_count,
            "pct": round(malformed_row_count / row_count, 6) if row_count else 0,
            "status": "pass" if malformed_row_count == 0 else "investigate",
            "interpretation": "Rows whose field count differs from the 38-column header",
        },
        {
            "check": "exact_duplicate_rows",
            "count": exact_duplicate_rows,
            "pct": round(exact_duplicate_rows / valid_row_count, 6),
            "status": "pass" if exact_duplicate_rows == 0 else "investigate",
            "interpretation": "Exact duplicate records based on a 128-bit row digest",
        },
        {
            "check": "duplicate_app_id_rows",
            "count": duplicate_app_id_rows,
            "pct": round(duplicate_app_id_rows / valid_row_count, 6),
            "status": "pass" if duplicate_app_id_rows == 0 else "investigate",
            "interpretation": "Repeated nonblank Steam AppID values",
        },
        {
            "check": "duplicate_name_rows",
            "count": duplicate_name_rows,
            "pct": round(duplicate_name_rows / valid_row_count, 6),
            "status": "review",
            "interpretation": "Repeated titles can be legitimate editions and are not removed automatically",
        },
        {
            "check": "invalid_release_dates",
            "count": invalid_release_dates,
            "pct": round(invalid_release_dates / valid_row_count, 6),
            "status": "pass" if invalid_release_dates == 0 else "investigate",
            "interpretation": f"Values not parsed with {RELEASE_DATE_FORMAT}",
        },
        {
            "check": "release_dates_before_steam_launch",
            "count": pre_steam_release_dates,
            "pct": round(pre_steam_release_dates / valid_row_count, 6),
            "status": "review",
            "interpretation": "May represent original release dates or back-catalog titles; do not delete automatically",
        },
        {
            "check": "future_release_dates_relative_to_profile_run",
            "count": future_release_dates,
            "pct": round(future_release_dates / valid_row_count, 6),
            "status": "review" if future_release_dates else "pass",
            "interpretation": "Potential unreleased/upcoming products relative to the run date",
        },
        {
            "check": "invalid_ownership_ranges",
            "count": ownership_invalid,
            "pct": round(ownership_invalid / valid_row_count, 6),
            "status": "pass" if ownership_invalid == 0 else "investigate",
            "interpretation": "Ownership values that do not parse as lower-upper integer ranges",
        },
        {
            "check": "ownership_lower_greater_than_upper",
            "count": ownership_lower_gt_upper,
            "pct": round(ownership_lower_gt_upper / valid_row_count, 6),
            "status": "pass" if ownership_lower_gt_upper == 0 else "investigate",
            "interpretation": "Parsed ownership intervals with inconsistent bounds",
        },
        {
            "check": "ownership_zero_to_zero",
            "count": ownership_zero_zero,
            "pct": round(ownership_zero_zero / valid_row_count, 6),
            "status": "review",
            "interpretation": "Special range requires interpretation before target construction",
        },
        {
            "check": "negative_numeric_values",
            "count": sum(stats.negative_count for stats in numeric_stats.values()),
            "pct": "",
            "status": "pass" if all(stats.negative_count == 0 for stats in numeric_stats.values()) else "investigate",
            "interpretation": "Sum of negative values across fields expected to be nonnegative",
        },
        {
            "check": "price_above_200",
            "count": sum(value > 200 for value in success_values["current_price"]),
            "pct": round(sum(value > 200 for value in success_values["current_price"]) / valid_row_count, 6),
            "status": "review",
            "interpretation": "Potential bundles/software/outliers; values remain untouched",
        },
        {
            "check": "dlc_count_above_100",
            "count": sum(
                count
                for value, count in column_stats["DLC count"].exact_counter.items()
                if safe_float(value) is not None and safe_float(value) > 100
            ),
            "pct": round(
                sum(
                    count
                    for value, count in column_stats["DLC count"].exact_counter.items()
                    if safe_float(value) is not None and safe_float(value) > 100
                )
                / valid_row_count,
                6,
            ),
            "status": "review",
            "interpretation": "Extreme current DLC counts may identify unusual products or mature franchises",
        },
    ]
    for column in ("Supported languages", "Full audio languages"):
        stats = list_stats[column]
        quality_rows.append(
            {
                "check": f"malformed_{column.casefold().replace(' ', '_')}_syntax",
                "count": stats.malformed_rows,
                "pct": round(stats.malformed_rows / valid_row_count, 6),
                "status": "review" if stats.malformed_rows else "pass",
                "interpretation": "literal_eval failed; comma fallback was used and examples were retained in categorical_cardinality.csv",
            }
        )

    overview_rows = [
        {"metric": "file_name", "value": csv_path.name, "notes": "Raw source remains unchanged"},
        {"metric": "file_size_bytes", "value": csv_path.stat().st_size, "notes": "On-disk size"},
        {"metric": "file_size_mib", "value": round(csv_path.stat().st_size / 1024**2, 3), "notes": "On-disk size"},
        {"metric": "encoding", "value": "UTF-8 with optional BOM", "notes": "Opened as utf-8-sig"},
        {"metric": "delimiter", "value": ",", "notes": "RFC-style quoted CSV parsing"},
        {"metric": "row_count", "value": row_count, "notes": "Data rows excluding header"},
        {"metric": "valid_shape_row_count", "value": valid_row_count, "notes": "Rows with 38 parsed fields"},
        {"metric": "column_count", "value": len(header), "notes": "Validated against expected schema"},
        {"metric": "unique_app_id_count", "value": len(seen_app_ids), "notes": "Exact"},
        {"metric": "unique_name_count", "value": len(name_counts), "notes": "Exact"},
        {"metric": "release_date_min", "value": release_min.isoformat() if release_min else "", "notes": "Parsed observed minimum"},
        {"metric": "release_date_max", "value": release_max.isoformat() if release_max else "", "notes": "Parsed observed maximum"},
        {"metric": "profile_peak_python_memory_mib", "value": round(peak_memory / 1024**2, 3), "notes": "tracemalloc peak for streaming profiler; not a pandas DataFrame estimate"},
        {"metric": "profile_run_date", "value": date.today().isoformat(), "notes": "Used for future-date check"},
    ]

    write_csv(
        output_dir / "dataset_overview.csv",
        ["metric", "value", "notes"],
        overview_rows,
    )
    write_csv(
        output_dir / "column_profile.csv",
        list(column_profile_rows[0].keys()),
        column_profile_rows,
    )
    write_csv(
        output_dir / "missing_values.csv",
        ["column", "missing_count", "missing_pct", "non_missing_count"],
        missing_rows,
    )
    write_csv(
        output_dir / "categorical_cardinality.csv",
        list(categorical_rows[0].keys()),
        categorical_rows,
    )
    write_csv(
        output_dir / "descriptive_statistics.csv",
        list(descriptive_rows[0].keys()),
        descriptive_rows,
    )
    write_csv(
        output_dir / "multi_value_frequencies_top50.csv",
        ["column", "rank", "value", "row_occurrence_count", "row_occurrence_pct"],
        frequency_rows,
    )
    write_csv(
        output_dir / "success_measure_summary.csv",
        list(success_summary_rows[0].keys()),
        success_summary_rows,
    )
    write_csv(
        output_dir / "ownership_range_distribution.csv",
        list(ownership_rows[0].keys()),
        ownership_rows,
    )
    write_csv(
        output_dir / "release_year_distribution.csv",
        ["release_year", "game_count", "pct"],
        release_year_rows,
    )
    write_csv(
        output_dir / "non_game_indicators.csv",
        ["indicator", "matching_rows", "matching_pct", "interpretation"],
        non_game_rows,
    )
    write_csv(
        output_dir / "non_game_indicator_examples.csv",
        ["indicator", "AppID", "Name"],
        non_game_example_rows,
    )
    write_csv(
        output_dir / "duplicate_names.csv",
        ["Name", "record_count", "duplicate_rows_beyond_first"],
        duplicate_name_rows_output,
    )
    write_csv(
        output_dir / "free_to_play_snapshot_summary.csv",
        ["metric", "count", "pct", "notes"],
        free_snapshot_rows,
    )
    write_csv(
        output_dir / "data_quality_issues.csv",
        ["check", "count", "pct", "status", "interpretation"],
        quality_rows,
    )
    write_csv(
        output_dir / "potential_target_assessment.csv",
        [
            "measure",
            "source_columns",
            "business_interpretation",
            "strengths",
            "limitations",
            "recommended_role",
        ],
        potential_target_rows(),
    )

    enrich_leakage_audit(column_profile_rows)
    write_profile_summary(
        output_dir.parent / "data_profile_summary.md",
        valid_row_count=valid_row_count,
        column_count=len(header),
        file_size_mib=csv_path.stat().st_size / 1024**2,
        release_min=release_min,
        release_max=release_max,
        duplicate_app_id_rows=duplicate_app_id_rows,
        exact_duplicate_rows=exact_duplicate_rows,
        missing_rows=missing_rows,
        ownership_rows=ownership_rows,
        non_game_rows=non_game_rows,
        peak_memory_mib=peak_memory / 1024**2,
    )

    return {
        "row_count": row_count,
        "column_count": len(header),
        "malformed_row_count": malformed_row_count,
        "duplicate_app_id_rows": duplicate_app_id_rows,
        "exact_duplicate_rows": exact_duplicate_rows,
        "release_date_min": release_min.isoformat() if release_min else None,
        "release_date_max": release_max.isoformat() if release_max else None,
        "output_dir": str(output_dir.resolve()),
    }


def enrich_leakage_audit(column_profile_rows: list[dict[str, Any]]) -> None:
    """Append observed profile evidence to the preliminary leakage audit."""
    audit_path = PROJECT_ROOT / "reports" / "data_leakage_audit.csv"
    if not audit_path.is_file():
        return
    profiles = {row["column"]: row for row in column_profile_rows}
    with audit_path.open("r", encoding="utf-8", newline="") as stream:
        existing_rows = list(csv.DictReader(stream))
    enriched_rows: list[dict[str, Any]] = []
    for row in existing_rows:
        profile = profiles[row["column"]]
        row["observed_type"] = profile["observed_type"]
        row["missing_pct"] = profile["missing_pct"]
        row["distinct_non_missing"] = profile["distinct_non_missing"]
        row["cardinality_method"] = profile["cardinality_method"]
        enriched_rows.append(row)
    fieldnames = list(enriched_rows[0].keys())
    write_csv(audit_path, fieldnames, enriched_rows)


def write_profile_summary(
    path: Path,
    *,
    valid_row_count: int,
    column_count: int,
    file_size_mib: float,
    release_min: date | None,
    release_max: date | None,
    duplicate_app_id_rows: int,
    exact_duplicate_rows: int,
    missing_rows: list[dict[str, Any]],
    ownership_rows: list[dict[str, Any]],
    non_game_rows: list[dict[str, Any]],
    peak_memory_mib: float,
) -> None:
    """Write a concise engineering summary of the Phase 2 findings."""
    top_missing = [row for row in missing_rows if row["missing_count"]][:6]
    ownership_lookup = {
        row["ownership_range"]: row for row in ownership_rows
    }
    indicator_union = non_game_rows[0]
    text = f"""# Phase 2 data profile summary

This is an engineering audit record, not text for direct inclusion in the submitted report.

## Dataset scope

- Raw file size: {file_size_mib:.1f} MiB.
- Parsed shape: {valid_row_count:,} rows and {column_count} columns.
- Release-date coverage: {release_min.isoformat() if release_min else 'not available'} to {release_max.isoformat() if release_max else 'not available'}.
- Exact duplicate rows: {exact_duplicate_rows:,}.
- Duplicate Steam AppID rows: {duplicate_app_id_rows:,}.
- Peak Python allocation measured during the streaming profile: {peak_memory_mib:.1f} MiB.

## Highest missingness

| Column | Missing rows | Missing percent |
|---|---:|---:|
"""
    for row in top_missing:
        text += f"| {row['column']} | {row['missing_count']:,} | {100 * row['missing_pct']:.2f}% |\n"

    zero_zero = ownership_lookup.get("0 - 0", {"count": 0, "pct": 0})
    broad_zero = ownership_lookup.get("0 - 20000", {"count": 0, "pct": 0})
    text += f"""
## Target-relevant observations

- Ownership is interval-coded. The `0 - 20000` range contains {broad_zero['count']:,} rows ({100 * broad_zero['pct']:.2f}%).
- The separate `0 - 0` range contains {zero_zero['count']:,} rows ({100 * zero_zero['pct']:.2f}%) and needs explicit interpretation before target construction.
- Review counts, peak CCU, recommendations, scores, and playtime are post-release snapshot outcomes. They are target/EDA candidates, not pre-release predictors.
- The current price field is not documented as launch price. Any price-based commercial measure is only an estimated gross revenue proxy and requires strong limitations.

## Product-scope screening

The CSV has no explicit product-type field. Conservative name/genre/tag rules flag {indicator_union['matching_rows']:,} rows ({100 * indicator_union['matching_pct']:.2f}%) with at least one possible demo, soundtrack, playtest, DLC, server, artbook, software, or tool indicator. These rules overlap and can produce false positives. Phase 3 must inspect examples before defining exclusions.

## Phase boundary

No target threshold, temporal split, cleaning exclusion, or model was selected in Phase 2. Those decisions belong to Phase 3 after the target candidates and product-scope flags are reviewed.
"""
    path.write_text(text, encoding="utf-8")
