"""Phase 5 target-focused EDA using development-period outcomes only."""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

MPL_CONFIG_DIR = Path(__file__).resolve().parents[1] / "tmp" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data_profiling import write_csv
from src.data_preparation import TARGET_COLUMN


TRAIN_COLOR = "#2563EB"
VALIDATION_COLOR = "#F97316"
POSITIVE_COLOR = "#0F766E"
NEGATIVE_COLOR = "#B91C1C"
GRID_COLOR = "#D1D5DB"

FEATURE_SPECS: tuple[tuple[str, str, Callable[[float], float]], ...] = (
    ("title_word_count", "Title words", math.log1p),
    ("about_word_count", "Description words", math.log1p),
    ("supported_language_count", "Supported languages", math.log1p),
    ("full_audio_language_count", "Full-audio languages", math.log1p),
    ("category_count", "Category count", math.log1p),
    ("genre_count", "Genre count", math.log1p),
    ("screenshot_count", "Screenshot count", math.log1p),
    ("required_age", "Required age", lambda value: value),
    ("website_present", "Website present", lambda value: value),
)


@dataclass(slots=True)
class RunningStats:
    count: int = 0
    total: float = 0.0
    total_squared: float = 0.0

    def add(self, value: float) -> None:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite EDA value: {value}")
        self.count += 1
        self.total += value
        self.total_squared += value * value

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else math.nan

    @property
    def variance(self) -> float:
        if self.count < 2:
            return math.nan
        numerator = self.total_squared - self.total * self.total / self.count
        return max(0.0, numerator / (self.count - 1))


def wilson_interval(hits: int, count: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a Wilson score interval for a binomial proportion."""
    if count <= 0 or not 0 <= hits <= count:
        raise ValueError("Wilson interval requires 0 <= hits <= count and count > 0")
    proportion = hits / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / count + z * z / (4 * count * count)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def rate_row(
    *, split: str, group: str, value: str | int, count: int, hits: int
) -> dict[str, Any]:
    lower, upper = wilson_interval(hits, count)
    return {
        "split": split,
        "group": group,
        "value": value,
        "observation_count": count,
        "hit_count": hits,
        "hit_rate": round(hits / count, 6),
        "wilson_95_lower": round(lower, 6),
        "wilson_95_upper": round(upper, 6),
    }


def parse_json_list(value: str, column: str) -> list[str]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"Prepared {column} is not a JSON string list")
    return parsed


class EdaAggregator:
    """Aggregate compact EDA evidence without retaining row-level text."""

    def __init__(self) -> None:
        self.split_counts: Counter[tuple[str, str]] = Counter()
        self.year_counts: Counter[tuple[str, int, str]] = Counter()
        self.month_counts: Counter[tuple[str, int, str]] = Counter()
        self.genre_counts: Counter[tuple[str, str, str]] = Counter()
        self.category_counts: Counter[tuple[str, str, str]] = Counter()
        self.f2p_counts: Counter[tuple[str, str, str]] = Counter()
        self.platform_counts: Counter[tuple[str, str, str, str]] = Counter()
        self.numeric_raw: dict[tuple[str, str, int], RunningStats] = {}
        self.numeric_transformed: dict[tuple[str, str, int], RunningStats] = {}

    @staticmethod
    def _increment(
        counter: Counter[Any], base_key: tuple[Any, ...], hit: int
    ) -> None:
        counter[(*base_key, "n")] += 1
        counter[(*base_key, "hits")] += hit

    def add(self, row: dict[str, str], expected_split: str) -> None:
        split = row["split"]
        if split != expected_split or split not in {"train", "validation"}:
            raise ValueError(f"Unexpected EDA split {split!r} in {expected_split} file")
        hit = int(row[TARGET_COLUMN])
        if hit not in {0, 1}:
            raise ValueError(f"Invalid binary target: {hit}")
        release_year = int(row["release_year"])
        release_month = int(row["release_month"])
        genres = parse_json_list(row["genres_raw"], "genres_raw")
        categories = parse_json_list(row["categories_raw"], "categories_raw")

        self.split_counts[(split, "n")] += 1
        self.split_counts[(split, "hits")] += hit
        self._increment(self.year_counts, (split, release_year), hit)
        self._increment(self.month_counts, (split, release_month), hit)
        for genre in set(genres):
            self._increment(self.genre_counts, (split, genre), hit)
        for category in set(categories):
            self._increment(self.category_counts, (split, category), hit)
        f2p_value = "Explicit Free To Play genre" if "Free To Play" in genres else "Other genres"
        self._increment(self.f2p_counts, (split, f2p_value), hit)
        for platform, column in (("Windows", "windows"), ("Mac", "mac"), ("Linux", "linux")):
            status = "Supported" if int(row[column]) else "Not supported"
            self._increment(self.platform_counts, (split, platform, status), hit)

        for feature, _label, transform in FEATURE_SPECS:
            raw_value = float(row[feature])
            key = (split, feature, hit)
            self.numeric_raw.setdefault(key, RunningStats()).add(raw_value)
            self.numeric_transformed.setdefault(key, RunningStats()).add(
                transform(raw_value)
            )

    def load_file(self, path: Path, split: str) -> None:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or TARGET_COLUMN not in reader.fieldnames:
                raise AssertionError(f"EDA development file lacks target: {path}")
            for row in reader:
                self.add(row, split)

    def class_balance_rows(self) -> list[dict[str, Any]]:
        return [
            rate_row(
                split=split,
                group="split",
                value=split,
                count=self.split_counts[(split, "n")],
                hits=self.split_counts[(split, "hits")],
            )
            for split in ("train", "validation")
        ]

    @staticmethod
    def grouped_rows(
        counter: Counter[Any], key_length: int
    ) -> list[dict[str, Any]]:
        base_keys = sorted(
            {key[:key_length] for key in counter},
            key=lambda key: tuple(str(value).casefold() for value in key),
        )
        rows = []
        for base_key in base_keys:
            split = str(base_key[0])
            values = base_key[1:]
            group = " / ".join(str(value) for value in values[:-1]) if len(values) > 1 else "group"
            value = values[-1]
            rows.append(
                rate_row(
                    split=split,
                    group=group,
                    value=value,
                    count=counter[(*base_key, "n")],
                    hits=counter[(*base_key, "hits")],
                )
            )
        return rows

    def numeric_rows(self) -> list[dict[str, Any]]:
        rows = []
        for split in ("train", "validation"):
            for feature, label, transform in FEATURE_SPECS:
                non_hit_raw = self.numeric_raw[(split, feature, 0)]
                hit_raw = self.numeric_raw[(split, feature, 1)]
                non_hit = self.numeric_transformed[(split, feature, 0)]
                hit = self.numeric_transformed[(split, feature, 1)]
                pooled_numerator = (
                    (non_hit.count - 1) * non_hit.variance
                    + (hit.count - 1) * hit.variance
                )
                pooled_denominator = non_hit.count + hit.count - 2
                pooled_sd = math.sqrt(pooled_numerator / pooled_denominator)
                standardized_difference = (
                    (hit.mean - non_hit.mean) / pooled_sd if pooled_sd else 0.0
                )
                rows.append(
                    {
                        "split": split,
                        "feature": feature,
                        "display_label": label,
                        "comparison_scale": "raw" if transform(1.0) == 1.0 else "log1p",
                        "non_hit_count": non_hit.count,
                        "hit_count": hit.count,
                        "non_hit_raw_mean": round(non_hit_raw.mean, 6),
                        "hit_raw_mean": round(hit_raw.mean, 6),
                        "standardized_mean_difference_hit_minus_non_hit": round(
                            standardized_difference, 6
                        ),
                    }
                )
        return rows


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#374151",
            "axes.labelcolor": "#111827",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "font.size": 10,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.65,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_release_trend(rows: list[dict[str, Any]], path: Path) -> None:
    ordered = sorted(rows, key=lambda row: int(row["value"]))
    years = [int(row["value"]) for row in ordered]
    counts = [int(row["observation_count"]) for row in ordered]
    rates = [100 * float(row["hit_rate"]) for row in ordered]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    colors = [VALIDATION_COLOR if year == 2023 else TRAIN_COLOR for year in years]
    top.bar(years, counts, color=colors, width=0.78)
    top.set_title("Release volume grows while fixed-threshold hit prevalence falls")
    top.set_ylabel("Number of releases")
    top.grid(axis="y")
    bottom.plot(years, rates, marker="o", color=POSITIVE_COLOR, linewidth=2)
    bottom.axvspan(2022.5, 2023.5, color=VALIDATION_COLOR, alpha=0.12)
    bottom.set_ylabel("Hit rate (%)")
    bottom.set_xlabel("Release year")
    bottom.set_xticks(years)
    bottom.tick_params(axis="x", rotation=45)
    bottom.grid(axis="y")
    bottom.text(
        0.01,
        0.04,
        "2023 is validation; 2024 outcomes remain withheld.",
        transform=bottom.transAxes,
        color="#4B5563",
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, path)


def plot_genres(rows: list[dict[str, Any]], path: Path) -> list[str]:
    train = [row for row in rows if row["split"] == "train"]
    selected = sorted(train, key=lambda row: int(row["observation_count"]), reverse=True)[:12]
    selected_names = [str(row["value"]) for row in selected]
    lookup = {(row["split"], str(row["value"])): row for row in rows}
    selected_names.sort(key=lambda name: float(lookup[("train", name)]["hit_rate"]))
    positions = list(range(len(selected_names)))
    width = 0.38
    fig, axis = plt.subplots(figsize=(9, 6.5))
    for offset, split, color in (
        (-width / 2, "train", TRAIN_COLOR),
        (width / 2, "validation", VALIDATION_COLOR),
    ):
        rates = [100 * float(lookup[(split, name)]["hit_rate"]) for name in selected_names]
        axis.barh(
            [position + offset for position in positions],
            rates,
            height=width,
            label=split.title(),
            color=color,
        )
    axis.set_yticks(positions, selected_names)
    axis.set_xlabel("Hit rate (%)")
    axis.set_title("Hit rates vary across the highest-volume genre labels")
    axis.grid(axis="x")
    axis.legend(loc="lower right")
    axis.text(
        0.01,
        -0.10,
        "Multi-label groups overlap; selection is by training frequency, not hit rate.",
        transform=axis.transAxes,
        color="#4B5563",
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, path)
    return selected_names


def plot_months(rows: list[dict[str, Any]], path: Path) -> None:
    lookup = {(row["split"], int(row["value"])): row for row in rows}
    months = list(range(1, 13))
    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    positions = list(range(12))
    width = 0.4
    fig, axis = plt.subplots(figsize=(9, 5))
    for offset, split, color in (
        (-width / 2, "train", TRAIN_COLOR),
        (width / 2, "validation", VALIDATION_COLOR),
    ):
        rates = [100 * float(lookup[(split, month)]["hit_rate"]) for month in months]
        axis.bar(
            [position + offset for position in positions],
            rates,
            width=width,
            label=split.title(),
            color=color,
        )
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Hit rate (%)")
    axis.set_xlabel("Release month")
    axis.set_title("Release-month differences are smaller than the temporal cohort shift")
    axis.grid(axis="y")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, path)


def plot_numeric_associations(rows: list[dict[str, Any]], path: Path) -> None:
    selected = [row for row in rows if row["split"] == "train"]
    selected.sort(
        key=lambda row: abs(
            float(row["standardized_mean_difference_hit_minus_non_hit"])
        )
    )
    labels = [str(row["display_label"]) for row in selected]
    values = [
        float(row["standardized_mean_difference_hit_minus_non_hit"])
        for row in selected
    ]
    colors = [POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR for value in values]
    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.barh(labels, values, color=colors)
    axis.axvline(0, color="#111827", linewidth=1)
    axis.set_xlabel("Standardized mean difference (hit minus non-hit)")
    axis.set_title("Selected metadata quantities differ between training hits and non-hits")
    axis.grid(axis="x")
    axis.text(
        0.01,
        -0.12,
        "Count-like variables use log1p before standardization; associations are not causal effects.",
        transform=axis.transAxes,
        color="#4B5563",
        fontsize=9,
    )
    fig.tight_layout()
    save_figure(fig, path)


def plot_scope_comparisons(
    f2p_rows: list[dict[str, Any]], platform_rows: list[dict[str, Any]], path: Path
) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    f2p_values = ["Other genres", "Explicit Free To Play genre"]
    f2p_lookup = {(row["split"], row["value"]): row for row in f2p_rows}
    positions = [0, 1]
    width = 0.36
    for offset, split, color in (
        (-width / 2, "train", TRAIN_COLOR),
        (width / 2, "validation", VALIDATION_COLOR),
    ):
        left.bar(
            [position + offset for position in positions],
            [100 * float(f2p_lookup[(split, value)]["hit_rate"]) for value in f2p_values],
            width=width,
            color=color,
            label=split.title(),
        )
    left.set_xticks(positions, ["Other", "Explicit F2P"], rotation=10)
    left.set_ylabel("Hit rate (%)")
    left.set_title("Ownership-based hit rate by F2P genre")
    left.grid(axis="y")
    left.legend()

    platform_lookup = {
        (row["split"], row["group"], row["value"]): row for row in platform_rows
    }
    platforms = ["Windows", "Mac", "Linux"]
    positions = list(range(3))
    for offset, split, color in (
        (-width / 2, "train", TRAIN_COLOR),
        (width / 2, "validation", VALIDATION_COLOR),
    ):
        right.bar(
            [position + offset for position in positions],
            [
                100
                * float(platform_lookup[(split, platform, "Supported")]["hit_rate"])
                for platform in platforms
            ],
            width=width,
            color=color,
            label=split.title(),
        )
    right.set_xticks(positions, platforms)
    right.set_ylabel("Hit rate (%)")
    right.set_title("Hit rate among releases supporting each platform")
    right.grid(axis="y")
    fig.suptitle("Scope and platform comparisons use overlapping observational groups", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, path)


def write_eda_summary(
    path: Path,
    class_rows: list[dict[str, Any]],
    genre_rows: list[dict[str, Any]],
    selected_genres: list[str],
    f2p_rows: list[dict[str, Any]],
    numeric_rows: list[dict[str, Any]],
) -> None:
    class_lookup = {row["split"]: row for row in class_rows}
    genre_lookup = {(row["split"], row["value"]): row for row in genre_rows}
    highest_train_genre = max(
        selected_genres, key=lambda genre: float(genre_lookup[("train", genre)]["hit_rate"])
    )
    f2p_lookup = {(row["split"], row["value"]): row for row in f2p_rows}
    strongest = max(
        (row for row in numeric_rows if row["split"] == "train"),
        key=lambda row: abs(float(row["standardized_mean_difference_hit_minus_non_hit"])),
    )
    text = f"""# Phase 5 EDA summary

This is a reproducible engineering summary, not submission-ready report prose. It uses training and 2023 validation outcomes only; no 2024 target was read or reconstructed.

## Central evidence

- Hit prevalence is {100 * float(class_lookup['train']['hit_rate']):.2f}% in training ({int(class_lookup['train']['hit_count']):,}/{int(class_lookup['train']['observation_count']):,}) and {100 * float(class_lookup['validation']['hit_rate']):.2f}% in validation ({int(class_lookup['validation']['hit_count']):,}/{int(class_lookup['validation']['observation_count']):,}). This temporal shift is larger than most within-period feature-group differences and remains the primary validity risk.
- Among the 12 genre labels selected by training volume, `{highest_train_genre}` has the highest training hit rate at {100 * float(genre_lookup[('train', highest_train_genre)]['hit_rate']):.2f}% (n={int(genre_lookup[('train', highest_train_genre)]['observation_count']):,}). Genre labels overlap, and the comparison is associative.
- The explicit Free To Play genre has hit rates of {100 * float(f2p_lookup[('train', 'Explicit Free To Play genre')]['hit_rate']):.2f}% in training (n={int(f2p_lookup[('train', 'Explicit Free To Play genre')]['observation_count']):,}) and {100 * float(f2p_lookup[('validation', 'Explicit Free To Play genre')]['hit_rate']):.2f}% in validation (n={int(f2p_lookup[('validation', 'Explicit Free To Play genre')]['observation_count']):,}). Its association with the target reverses relative to other genres across periods, reinforcing the need for a paid-oriented robustness analysis and explicit temporal interpretation.
- The largest absolute training standardized difference among the selected numeric metadata is `{strongest['display_label']}` ({float(strongest['standardized_mean_difference_hit_minus_non_hit']):.3f}, hit minus non-hit). This is a predictive association, not evidence that changing the feature would cause success.

## Reading constraints

- Current snapshot metadata may not equal metadata at launch.
- Older games have had more time to accumulate ownership and arose in a smaller Steam catalogue.
- Multi-label genre/category groups overlap; rates are not mutually exclusive market shares.
- Wilson intervals quantify binomial sampling uncertainty only. They do not capture ownership-estimate error, selection bias, snapshot timing, or multiple comparisons.
- Current price is deliberately omitted from predictive EDA because it is not launch price. Post-release outcomes remain available in the Phase 2 retrospective tables but do not enter Phase 5 predictor comparisons.

Machine-readable results are in `reports/tables/eda_*.csv`; figures are in `reports/figures/` at 300 DPI.
"""
    path.write_text(text, encoding="utf-8")


def run_eda(processed_dir: Path, tables_dir: Path, figures_dir: Path, summary_path: Path) -> dict[str, Any]:
    """Generate Phase 5 EDA tables and figures without loading final-test data."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    aggregator = EdaAggregator()
    aggregator.load_file(processed_dir / "train_prepared.csv", "train")
    aggregator.load_file(processed_dir / "validation_prepared.csv", "validation")

    class_rows = aggregator.class_balance_rows()
    year_rows = aggregator.grouped_rows(aggregator.year_counts, 2)
    month_rows = aggregator.grouped_rows(aggregator.month_counts, 2)
    genre_rows = aggregator.grouped_rows(aggregator.genre_counts, 2)
    category_rows = aggregator.grouped_rows(aggregator.category_counts, 2)
    f2p_rows = aggregator.grouped_rows(aggregator.f2p_counts, 2)
    platform_rows = aggregator.grouped_rows(aggregator.platform_counts, 3)
    numeric_rows = aggregator.numeric_rows()

    outputs = {
        "eda_class_balance.csv": class_rows,
        "eda_release_year.csv": year_rows,
        "eda_release_month.csv": month_rows,
        "eda_genre_hit_rates.csv": genre_rows,
        "eda_category_hit_rates.csv": category_rows,
        "eda_free_to_play.csv": f2p_rows,
        "eda_platform_support.csv": platform_rows,
        "eda_numeric_associations.csv": numeric_rows,
    }
    for filename, rows in outputs.items():
        write_csv(tables_dir / filename, list(rows[0].keys()), rows)

    configure_style()
    figure_paths = {
        "release_volume_hit_rate.png": figures_dir / "release_volume_hit_rate.png",
        "genre_hit_rates.png": figures_dir / "genre_hit_rates.png",
        "release_month_hit_rates.png": figures_dir / "release_month_hit_rates.png",
        "numeric_feature_associations.png": figures_dir / "numeric_feature_associations.png",
        "scope_platform_hit_rates.png": figures_dir / "scope_platform_hit_rates.png",
    }
    plot_release_trend(year_rows, figure_paths["release_volume_hit_rate.png"])
    selected_genres = plot_genres(genre_rows, figure_paths["genre_hit_rates.png"])
    plot_months(month_rows, figure_paths["release_month_hit_rates.png"])
    plot_numeric_associations(
        numeric_rows, figure_paths["numeric_feature_associations.png"]
    )
    plot_scope_comparisons(
        f2p_rows, platform_rows, figure_paths["scope_platform_hit_rates.png"]
    )
    manifest_rows = [
        {
            "figure": name,
            "research_question": question,
            "source_table": source,
            "scope": "Training and 2023 validation only; no 2024 outcomes",
            "dpi": 300,
        }
        for name, question, source in (
            (
                "release_volume_hit_rate.png",
                "How do market volume and fixed-threshold hit prevalence change over time?",
                "eda_release_year.csv",
            ),
            (
                "genre_hit_rates.png",
                "Do high-volume genre labels show different hit rates and temporal stability?",
                "eda_genre_hit_rates.csv",
            ),
            (
                "release_month_hit_rates.png",
                "Is release-month seasonality large relative to temporal shift?",
                "eda_release_month.csv",
            ),
            (
                "numeric_feature_associations.png",
                "Which selected release-time metadata quantities differ between hits and non-hits?",
                "eda_numeric_associations.csv",
            ),
            (
                "scope_platform_hit_rates.png",
                "How do explicit F2P scope and supported platforms relate to hit prevalence?",
                "eda_free_to_play.csv; eda_platform_support.csv",
            ),
        )
    ]
    write_csv(
        tables_dir / "eda_figure_manifest.csv",
        list(manifest_rows[0].keys()),
        manifest_rows,
    )
    write_eda_summary(
        summary_path,
        class_rows,
        genre_rows,
        selected_genres,
        f2p_rows,
        numeric_rows,
    )
    return {
        "train_count": aggregator.split_counts[("train", "n")],
        "validation_count": aggregator.split_counts[("validation", "n")],
        "table_count": len(outputs) + 1,
        "figure_count": len(figure_paths),
    }
