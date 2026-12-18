"""Validate Phase 5 EDA tables, figures, scope, and reported counts."""

import csv
import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import REPORTS_DIR, TABLES_DIR  # noqa: E402


EXPECTED_TABLES = (
    "eda_class_balance.csv",
    "eda_release_year.csv",
    "eda_release_month.csv",
    "eda_genre_hit_rates.csv",
    "eda_category_hit_rates.csv",
    "eda_free_to_play.csv",
    "eda_platform_support.csv",
    "eda_numeric_associations.csv",
    "eda_figure_manifest.csv",
)
EXPECTED_COUNTS = {"train": (60_430, 6_911), "validation": (13_286, 627)}


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 5 output: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"Empty Phase 5 table: {path}")
    return rows


def main() -> None:
    tables = {name: read_rows(TABLES_DIR / name) for name in EXPECTED_TABLES}
    for name, rows in tables.items():
        if name == "eda_figure_manifest.csv":
            continue
        assert {row["split"] for row in rows}.issubset({"train", "validation"})
        assert all("final_test" not in row.values() for row in rows)

    class_rows = {row["split"]: row for row in tables["eda_class_balance.csv"]}
    assert set(class_rows) == set(EXPECTED_COUNTS)
    for split, (count, hits) in EXPECTED_COUNTS.items():
        assert int(class_rows[split]["observation_count"]) == count
        assert int(class_rows[split]["hit_count"]) == hits

    years = tables["eda_release_year.csv"]
    assert min(int(row["value"]) for row in years) == 2010
    assert max(int(row["value"]) for row in years) == 2023
    assert sum(int(row["observation_count"]) for row in years) == 73_716

    months = tables["eda_release_month.csv"]
    assert {(row["split"], int(row["value"])) for row in months} == {
        (split, month)
        for split in ("train", "validation")
        for month in range(1, 13)
    }

    numeric = tables["eda_numeric_associations.csv"]
    assert len(numeric) == 18
    assert all(row["comparison_scale"] in {"raw", "log1p"} for row in numeric)

    manifest = tables["eda_figure_manifest.csv"]
    assert len(manifest) == 5
    for row in manifest:
        assert row["scope"] == "Training and 2023 validation only; no 2024 outcomes"
        assert int(row["dpi"]) == 300
        figure_path = REPORTS_DIR / "figures" / row["figure"]
        if not figure_path.exists() or figure_path.stat().st_size < 20_000:
            raise AssertionError(f"Missing or implausibly small figure: {figure_path}")
        with Image.open(figure_path) as image:
            assert image.width >= 1_800 and image.height >= 1_200
            dpi = image.info.get("dpi", (0, 0))
            assert 295 <= dpi[0] <= 305 and 295 <= dpi[1] <= 305

    summary_path = REPORTS_DIR / "eda_summary.md"
    summary = summary_path.read_text(encoding="utf-8")
    assert "no 2024 target was read or reconstructed" in summary
    assert "11.44%" in summary and "4.72%" in summary
    print(
        "Phase 5 outputs validated: development-only scope, counts, rates, "
        "machine-readable tables, and five 300-DPI figures."
    )


if __name__ == "__main__":
    main()
