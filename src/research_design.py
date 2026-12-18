"""Phase 3 research-design analysis without model training."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

from src.config import (
    FINAL_TEST_YEAR,
    PRIMARY_ANALYSIS_START_YEAR,
    PRIMARY_TARGET_THRESHOLD,
    TRAIN_END_YEAR,
    VALIDATION_YEAR,
)
from src.data_loading import open_csv_rows
from src.data_profiling import (
    RELEASE_DATE_FORMAT,
    exact_quantile,
    non_game_indicators,
    parse_ownership_range,
    write_csv,
)


@dataclass(frozen=True, slots=True)
class DesignRecord:
    """Small in-memory record containing only research-design fields."""

    app_id: str
    name: str
    release_date: date
    owner_lower: int
    owner_upper: int
    total_reviews: int
    peak_ccu: int
    current_price: float
    revenue_proxy: float
    free_to_play_genre: bool
    possible_non_game: bool
    dedicated_server: bool

    @property
    def owner_midpoint(self) -> float:
        return (self.owner_lower + self.owner_upper) / 2


@dataclass(frozen=True, slots=True)
class TargetDefinition:
    definition_id: str
    measure: str
    operator: str
    threshold: float
    threshold_source: str
    intended_role: str
    business_interpretation: str

    def is_hit(self, record: DesignRecord) -> bool:
        value = measure_value(record, self.measure)
        if self.operator == ">=":
            return value >= self.threshold
        if self.operator == ">":
            return value > self.threshold
        raise ValueError(f"Unsupported target operator: {self.operator}")


def measure_value(record: DesignRecord, measure: str) -> float:
    mapping = {
        "owner_lower": record.owner_lower,
        "owner_midpoint": record.owner_midpoint,
        "total_reviews": record.total_reviews,
        "peak_ccu": record.peak_ccu,
        "revenue_proxy": record.revenue_proxy,
    }
    return float(mapping[measure])


def split_name(record: DesignRecord) -> str | None:
    if PRIMARY_ANALYSIS_START_YEAR <= record.release_date.year <= TRAIN_END_YEAR:
        return "train"
    if record.release_date.year == VALIDATION_YEAR:
        return "validation"
    if record.release_date.year == FINAL_TEST_YEAR:
        return "final_test"
    return None


def is_primary_population(record: DesignRecord) -> bool:
    return (
        PRIMARY_ANALYSIS_START_YEAR
        <= record.release_date.year
        <= FINAL_TEST_YEAR
        and not record.dedicated_server
    )


def load_design_records(csv_path: Path) -> list[DesignRecord]:
    """Stream the raw CSV and retain only compact Phase 3 fields."""
    records: list[DesignRecord] = []
    with open_csv_rows(csv_path) as source:
        header = source.header
        for raw_row in source:
            values = dict(zip(header, raw_row))
            release_date = datetime.strptime(
                values["Release date"], RELEASE_DATE_FORMAT
            ).date()
            ownership = parse_ownership_range(values["Estimated owners"])
            if ownership is None:
                raise ValueError(
                    f"Invalid ownership range for AppID {values['AppID']}: "
                    f"{values['Estimated owners']}"
                )
            owner_lower, owner_upper = ownership
            price = float(values["Price"])
            total_reviews = int(values["Positive"]) + int(values["Negative"])
            genre_values = {
                item.strip() for item in values["Genres"].split(",") if item.strip()
            }
            indicators = non_game_indicators(values)
            records.append(
                DesignRecord(
                    app_id=values["AppID"],
                    name=values["Name"],
                    release_date=release_date,
                    owner_lower=owner_lower,
                    owner_upper=owner_upper,
                    total_reviews=total_reviews,
                    peak_ccu=int(values["Peak CCU"]),
                    current_price=price,
                    revenue_proxy=price * ((owner_lower + owner_upper) / 2),
                    free_to_play_genre="Free To Play" in genre_values,
                    possible_non_game=bool(indicators),
                    dedicated_server="dedicated server" in values["Name"].casefold(),
                )
            )
    return records


def population_flow_rows(records: list[DesignRecord]) -> list[dict[str, Any]]:
    """Return sequential analysis-population inclusion counts."""
    current = records
    rows = [
        {
            "step": 0,
            "rule": "Raw parsed dataset",
            "starting_count": len(records),
            "removed_count": 0,
            "remaining_count": len(records),
            "reason": "Phase 2 validated rows",
        }
    ]
    rules: list[tuple[str, Callable[[DesignRecord], bool], str]] = [
        (
            f"Release year >= {PRIMARY_ANALYSIS_START_YEAR}",
            lambda record: record.release_date.year >= PRIMARY_ANALYSIS_START_YEAR,
            "Limit major Steam-era ecosystem drift; earlier releases remain available for robustness work",
        ),
        (
            f"Release year <= {FINAL_TEST_YEAR}",
            lambda record: record.release_date.year <= FINAL_TEST_YEAR,
            "Exclude 2025-2026 from primary modeling because outcome accumulation is immature",
        ),
        (
            "Name does not contain 'Dedicated Server'",
            lambda record: not record.dedicated_server,
            "Dedicated server applications are infrastructure rather than player-facing games",
        ),
    ]
    for step, (rule, predicate, reason) in enumerate(rules, start=1):
        starting = len(current)
        current = [record for record in current if predicate(record)]
        rows.append(
            {
                "step": step,
                "rule": rule,
                "starting_count": starting,
                "removed_count": starting - len(current),
                "remaining_count": len(current),
                "reason": reason,
            }
        )
    return rows


def build_target_definitions(train_records: list[DesignRecord]) -> list[TargetDefinition]:
    """Build fixed ownership rules and training-only percentile alternatives."""
    owner_midpoints = sorted(record.owner_midpoint for record in train_records)
    total_reviews = sorted(float(record.total_reviews) for record in train_records)
    peak_ccu = sorted(float(record.peak_ccu) for record in train_records)
    revenue_proxy = sorted(record.revenue_proxy for record in train_records)
    owner_q90 = exact_quantile(owner_midpoints, 0.90)
    review_q90 = exact_quantile(total_reviews, 0.90)
    ccu_q90 = exact_quantile(peak_ccu, 0.90)
    revenue_q90 = exact_quantile(revenue_proxy, 0.90)
    if None in {owner_q90, review_q90, ccu_q90, revenue_q90}:
        raise ValueError("Training target measures must not be empty")

    return [
        TargetDefinition(
            "owner_lower_ge_20k",
            "owner_lower",
            ">=",
            20_000,
            "Fixed ownership-band boundary; chosen without validation/test outcomes",
            "Broad sensitivity target",
            "Estimated ownership lower bound is at least 20,000",
        ),
        TargetDefinition(
            "owner_lower_ge_50k",
            "owner_lower",
            ">=",
            50_000,
            "Fixed ownership-band boundary; chosen without validation/test outcomes",
            "Moderate sensitivity target",
            "Estimated ownership lower bound is at least 50,000",
        ),
        TargetDefinition(
            "owner_lower_ge_100k",
            "owner_lower",
            ">=",
            PRIMARY_TARGET_THRESHOLD,
            "Fixed conservative ownership-band boundary; chosen without validation/test outcomes",
            "Primary target",
            "Estimated ownership lower bound is at least 100,000",
        ),
        TargetDefinition(
            "owner_lower_ge_200k",
            "owner_lower",
            ">=",
            200_000,
            "Fixed ownership-band boundary; chosen without validation/test outcomes",
            "Elite sensitivity target",
            "Estimated ownership lower bound is at least 200,000",
        ),
        TargetDefinition(
            "owner_midpoint_train_q90_ge",
            "owner_midpoint",
            ">=",
            float(owner_q90),
            "90th percentile of training ownership midpoint only",
            "Tie diagnostic",
            "Training-derived top-decile midpoint with boundary ties included",
        ),
        TargetDefinition(
            "owner_midpoint_train_q90_gt",
            "owner_midpoint",
            ">",
            float(owner_q90),
            "90th percentile of training ownership midpoint only",
            "Tie diagnostic",
            "Training-derived top-decile midpoint with boundary ties excluded",
        ),
        TargetDefinition(
            "review_volume_train_q90",
            "total_reviews",
            ">=",
            float(review_q90),
            "90th percentile of training total review count only",
            "Alternative outcome",
            "Top training-decile snapshot user-review volume",
        ),
        TargetDefinition(
            "peak_ccu_train_q90",
            "peak_ccu",
            ">=",
            float(ccu_q90),
            "90th percentile of training Peak CCU only",
            "Alternative outcome",
            "Top training-decile peak concurrent player count",
        ),
        TargetDefinition(
            "revenue_proxy_train_q90",
            "revenue_proxy",
            ">=",
            float(revenue_q90),
            "90th percentile of training current-price x ownership-midpoint proxy only",
            "Commercial-proxy sensitivity only",
            "Top training-decile estimated gross revenue proxy; not actual revenue",
        ),
    ]


def target_analysis_rows(
    definitions: list[TargetDefinition],
    train_records: list[DesignRecord],
    validation_records: list[DesignRecord],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for definition in definitions:
        for split, records in (
            ("train", train_records),
            ("validation", validation_records),
        ):
            hit_count = sum(definition.is_hit(record) for record in records)
            rows.append(
                {
                    "definition_id": definition.definition_id,
                    "measure": definition.measure,
                    "rule": f"{definition.measure} {definition.operator} {definition.threshold:g}",
                    "threshold": definition.threshold,
                    "threshold_source": definition.threshold_source,
                    "intended_role": definition.intended_role,
                    "business_interpretation": definition.business_interpretation,
                    "split": split,
                    "observation_count": len(records),
                    "hit_count": hit_count,
                    "hit_rate": round(hit_count / len(records), 6),
                }
            )
    return rows


def split_summary_rows(records: list[DesignRecord]) -> list[dict[str, Any]]:
    primary_definition = TargetDefinition(
        "owner_lower_ge_100k",
        "owner_lower",
        ">=",
        PRIMARY_TARGET_THRESHOLD,
        "Fixed conservative ownership-band boundary",
        "Primary target",
        "Estimated ownership lower bound is at least 100,000",
    )
    rows = []
    for split in ("train", "validation", "final_test"):
        split_records = [record for record in records if split_name(record) == split]
        dates = [record.release_date for record in split_records]
        disclose_target = split != "final_test"
        hit_count = (
            sum(primary_definition.is_hit(record) for record in split_records)
            if disclose_target
            else ""
        )
        rows.append(
            {
                "split": split,
                "start_date": min(dates).isoformat(),
                "end_date": max(dates).isoformat(),
                "observation_count": len(split_records),
                "primary_target_hits": hit_count,
                "primary_target_rate": (
                    round(hit_count / len(split_records), 6)
                    if disclose_target
                    else ""
                ),
                "target_status": (
                    "Available for research design/model selection"
                    if disclose_target
                    else "Withheld until final evaluation"
                ),
            }
        )
    return rows


def target_agreement_rows(
    definitions: list[TargetDefinition],
    train_records: list[DesignRecord],
    validation_records: list[DesignRecord],
) -> list[dict[str, Any]]:
    primary = next(
        definition
        for definition in definitions
        if definition.definition_id == "owner_lower_ge_100k"
    )
    rows = []
    for split, records in (
        ("train", train_records),
        ("validation", validation_records),
    ):
        for alternative in definitions:
            if alternative.definition_id == primary.definition_id:
                continue
            both_positive = primary_only = alternative_only = both_negative = 0
            for record in records:
                primary_hit = primary.is_hit(record)
                alternative_hit = alternative.is_hit(record)
                if primary_hit and alternative_hit:
                    both_positive += 1
                elif primary_hit:
                    primary_only += 1
                elif alternative_hit:
                    alternative_only += 1
                else:
                    both_negative += 1
            union_positive = both_positive + primary_only + alternative_only
            rows.append(
                {
                    "split": split,
                    "primary_definition": primary.definition_id,
                    "alternative_definition": alternative.definition_id,
                    "both_positive": both_positive,
                    "primary_only": primary_only,
                    "alternative_only": alternative_only,
                    "both_negative": both_negative,
                    "overall_agreement": round(
                        (both_positive + both_negative) / len(records), 6
                    ),
                    "positive_jaccard": round(
                        both_positive / union_positive, 6
                    )
                    if union_positive
                    else "",
                }
            )
    return rows


def prevalence_by_year_rows(records: list[DesignRecord]) -> list[dict[str, Any]]:
    """Summarize primary target through validation only; never inspect test labels."""
    eligible = [
        record
        for record in records
        if is_primary_population(record) and record.release_date.year <= VALIDATION_YEAR
    ]
    counts: dict[int, Counter[str]] = {}
    for record in eligible:
        year = record.release_date.year
        if year not in counts:
            counts[year] = Counter()
        counts[year]["n"] += 1
        counts[year]["hits"] += record.owner_lower >= PRIMARY_TARGET_THRESHOLD
    return [
        {
            "release_year": year,
            "observation_count": values["n"],
            "hit_count": values["hits"],
            "hit_rate": round(values["hits"] / values["n"], 6),
        }
        for year, values in sorted(counts.items())
    ]


def population_sensitivity_rows(
    train_records: list[DesignRecord], validation_records: list[DesignRecord]
) -> list[dict[str, Any]]:
    filters: list[tuple[str, Callable[[DesignRecord], bool], str]] = [
        ("primary_population", lambda record: True, "Primary eligible population"),
        (
            "exclude_owner_zero_zero",
            lambda record: not (record.owner_lower == 0 and record.owner_upper == 0),
            "Treat the 0-0 ownership range as unknown and omit it",
        ),
        (
            "exclude_all_possible_non_game_flags",
            lambda record: not record.possible_non_game,
            "Conservative robustness filter; expected to include false positives",
        ),
        (
            "release_year_2015_or_later",
            lambda record: record.release_date.year >= 2015,
            "Reduce historical Steam-market regime differences",
        ),
        (
            "exclude_explicit_free_to_play_genre",
            lambda record: not record.free_to_play_genre,
            "Paid-oriented robustness subset using genre, not current price",
        ),
    ]
    rows = []
    for split, records in (
        ("train", train_records),
        ("validation", validation_records),
    ):
        for sensitivity_id, predicate, reason in filters:
            selected = [record for record in records if predicate(record)]
            hits = sum(
                record.owner_lower >= PRIMARY_TARGET_THRESHOLD for record in selected
            )
            rows.append(
                {
                    "split": split,
                    "sensitivity_id": sensitivity_id,
                    "observation_count": len(selected),
                    "primary_target_hits": hits,
                    "primary_target_rate": round(hits / len(selected), 6),
                    "purpose": reason,
                }
            )
    return rows


def temporal_cv_rows(records: list[DesignRecord]) -> list[dict[str, Any]]:
    rows = []
    for fold, validation_year in enumerate(range(2019, 2023), start=1):
        training = [
            record
            for record in records
            if PRIMARY_ANALYSIS_START_YEAR
            <= record.release_date.year
            < validation_year
        ]
        validation = [
            record for record in records if record.release_date.year == validation_year
        ]
        rows.append(
            {
                "fold": fold,
                "training_start_year": PRIMARY_ANALYSIS_START_YEAR,
                "training_end_year": validation_year - 1,
                "validation_year": validation_year,
                "training_count": len(training),
                "validation_count": len(validation),
                "purpose": "Expanding-window tuning inside the training period",
            }
        )
    return rows


def feature_plan_rows() -> list[dict[str, str]]:
    """Return the frozen Phase 3 source-column feature plan."""
    plans = {
        "AppID": ("identifier only", "Join/deduplication key", "Never enter model input"),
        "Name": ("include derived", "Title length, word count, punctuation/digit indicators", "Known at release; raw title identity excluded"),
        "Release date": ("include derived", "Year, month, quarter, cyclical month", "Known at release and required for temporal split"),
        "Estimated owners": ("target only", "Lower/upper bounds and primary hit label", "Post-release success outcome"),
        "Peak CCU": ("alternative target only", "Alternative success label", "Post-release popularity outcome"),
        "Required age": ("include", "Numeric age requirement with validation", "Plausibly known at release"),
        "Price": ("exclude from prediction", "EDA and commercial-proxy sensitivity only", "Current price is not launch price"),
        "Discount": ("exclude", "None", "Time-varying current promotion"),
        "DLC count": ("exclude", "None", "Accumulates after release and may proxy success"),
        "About the game": ("include derived; optional text augmentation", "Length/word count in core; training-fitted bounded TF-IDF as validation-tested augmentation", "Usually available at release but editable in snapshot"),
        "Supported languages": ("include derived", "Count and training-selected common-language indicators", "Usually available at release; snapshot limitation documented"),
        "Full audio languages": ("include derived", "Count and training-selected common-language indicators", "Usually available at release; snapshot limitation documented"),
        "Reviews": ("exclude", "None", "Post-release editorial quotes/accolades"),
        "Header image": ("exclude", "None", "Raw URL is an identifier; image modeling outside scope"),
        "Website": ("include derived", "Presence indicator", "Plausibly known at release; raw URL excluded"),
        "Support url": ("include derived", "Presence indicator", "Plausibly known at release; raw URL excluded"),
        "Support email": ("include derived", "Presence indicator", "Plausibly known at release; raw address excluded"),
        "Windows": ("include", "Boolean flag", "Platform support is plausibly release-time metadata"),
        "Mac": ("include", "Boolean flag", "Platform support is plausibly release-time metadata"),
        "Linux": ("include", "Boolean flag", "Platform support is plausibly release-time metadata"),
        "Metacritic score": ("exclude", "None", "Post-release critical outcome"),
        "Metacritic url": ("exclude", "None", "Post-release review-coverage indicator"),
        "User score": ("exclude", "None", "Post-release reception outcome"),
        "Positive": ("alternative target only", "Total review volume", "Post-release outcome"),
        "Negative": ("alternative target only", "Total review volume", "Post-release outcome"),
        "Achievements": ("exclude", "None", "Snapshot count can change after release"),
        "Recommendations": ("descriptive outcome only", "None", "Post-release outcome"),
        "Notes": ("include derived", "Presence, length, and content-warning indicators", "Often present at release but editable in snapshot"),
        "Average playtime forever": ("exclude", "None", "Post-release engagement outcome"),
        "Average playtime two weeks": ("exclude", "None", "Current engagement leakage"),
        "Median playtime forever": ("exclude", "None", "Post-release engagement outcome"),
        "Median playtime two weeks": ("exclude", "None", "Current engagement leakage"),
        "Developers": ("include bounded categorical", "Training-fitted rare grouping/top categories on raw combinations", "Known at release; comma parsing remains ambiguous"),
        "Publishers": ("include bounded categorical", "Training-fitted rare grouping/top categories on raw combinations", "Known at release; comma parsing remains ambiguous"),
        "Categories": ("include multi-hot", "Training-selected common category indicators and count", "Plausible release metadata; snapshot limitation documented"),
        "Genres": ("include multi-hot", "Training-selected common genre indicators and count, including Free To Play", "Plausible release metadata; snapshot limitation documented"),
        "Tags": ("exclude", "None", "Community/store tags can accumulate after release"),
        "Screenshots": ("include derived", "Screenshot count only", "Usually present at release; raw URLs excluded and snapshot limitation documented"),
    }
    return [
        {
            "source_column": column,
            "phase3_decision": decision,
            "planned_features_or_use": features,
            "reason": reason,
            "fit_rule": (
                "Fit/select on training folds only"
                if "include" in decision
                else "Not fitted as a predictor"
            ),
        }
        for column, (decision, features, reason) in plans.items()
    ]


def update_leakage_audit(
    audit_path: Path, feature_rows: list[dict[str, str]]
) -> None:
    """Add the frozen Phase 3 decision to the Phase 2 leakage audit."""
    if not audit_path.exists():
        raise FileNotFoundError(
            f"Phase 2 leakage audit is required before Phase 3: {audit_path}"
        )

    with audit_path.open("r", encoding="utf-8-sig", newline="") as handle:
        audit_rows = list(csv.DictReader(handle))
    plan_by_column = {row["source_column"]: row for row in feature_rows}
    audit_columns = {row["column"] for row in audit_rows}
    if audit_columns != set(plan_by_column):
        missing = audit_columns.symmetric_difference(plan_by_column)
        raise ValueError(f"Leakage audit and feature plan differ: {sorted(missing)}")

    enriched_rows = []
    for row in audit_rows:
        plan = plan_by_column[row["column"]]
        enriched_rows.append(
            {
                **row,
                "phase3_decision": plan["phase3_decision"],
                "planned_features_or_use": plan["planned_features_or_use"],
                "phase3_reason": plan["reason"],
                "fit_rule": plan["fit_rule"],
            }
        )
    write_csv(audit_path, list(enriched_rows[0].keys()), enriched_rows)


def run_research_design(csv_path: Path, output_dir: Path) -> dict[str, Any]:
    """Create Phase 3 research-design tables without reading final-test labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_design_records(csv_path)
    eligible = [record for record in records if is_primary_population(record)]
    train_records = [record for record in eligible if split_name(record) == "train"]
    validation_records = [
        record for record in eligible if split_name(record) == "validation"
    ]
    final_test_records = [
        record for record in eligible if split_name(record) == "final_test"
    ]
    definitions = build_target_definitions(train_records)

    population_rows = population_flow_rows(records)
    target_rows = target_analysis_rows(
        definitions, train_records, validation_records
    )
    split_rows = split_summary_rows(eligible)
    agreement_rows = target_agreement_rows(
        definitions, train_records, validation_records
    )
    prevalence_rows = prevalence_by_year_rows(eligible)
    sensitivity_rows = population_sensitivity_rows(
        train_records, validation_records
    )
    cv_rows = temporal_cv_rows(eligible)
    features = feature_plan_rows()

    write_csv(
        output_dir / "analysis_population_flow.csv",
        ["step", "rule", "starting_count", "removed_count", "remaining_count", "reason"],
        population_rows,
    )
    write_csv(
        output_dir / "hit_definition_analysis.csv",
        list(target_rows[0].keys()),
        target_rows,
    )
    write_csv(
        output_dir / "temporal_split_summary.csv",
        list(split_rows[0].keys()),
        split_rows,
    )
    write_csv(
        output_dir / "target_definition_agreement.csv",
        list(agreement_rows[0].keys()),
        agreement_rows,
    )
    write_csv(
        output_dir / "target_prevalence_by_year_pretest.csv",
        list(prevalence_rows[0].keys()),
        prevalence_rows,
    )
    write_csv(
        output_dir / "population_sensitivity_pretest.csv",
        list(sensitivity_rows[0].keys()),
        sensitivity_rows,
    )
    write_csv(
        output_dir / "temporal_cv_folds.csv",
        list(cv_rows[0].keys()),
        cv_rows,
    )
    write_csv(
        output_dir / "predictive_feature_plan.csv",
        list(features[0].keys()),
        features,
    )
    update_leakage_audit(output_dir.parent / "data_leakage_audit.csv", features)

    primary_train = next(
        row
        for row in target_rows
        if row["definition_id"] == "owner_lower_ge_100k"
        and row["split"] == "train"
    )
    primary_validation = next(
        row
        for row in target_rows
        if row["definition_id"] == "owner_lower_ge_100k"
        and row["split"] == "validation"
    )
    return {
        "raw_count": len(records),
        "eligible_count": len(eligible),
        "train_count": len(train_records),
        "validation_count": len(validation_records),
        "final_test_count": len(final_test_records),
        "primary_train_hit_count": primary_train["hit_count"],
        "primary_train_hit_rate": primary_train["hit_rate"],
        "primary_validation_hit_count": primary_validation["hit_count"],
        "primary_validation_hit_rate": primary_validation["hit_rate"],
        "definitions": definitions,
    }
