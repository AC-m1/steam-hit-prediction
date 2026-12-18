"""Run Phase 5 development-period exploratory analysis."""

import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.eda import run_eda  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_eda(
        PROCESSED_DATA_DIR,
        TABLES_DIR,
        REPORTS_DIR / "figures",
        REPORTS_DIR / "eda_summary.md",
    )
    logging.info(
        "Phase 5 EDA complete: train=%s, validation=%s, tables=%s, figures=%s",
        f"{result['train_count']:,}",
        f"{result['validation_count']:,}",
        result["table_count"],
        result["figure_count"],
    )
    logging.info("No final-test cache or 2024 target was read.")


if __name__ == "__main__":
    main()
