"""Run Phase 6 model tuning and validation without final-test access."""

import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.modeling import run_model_development  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_model_development(
        PROCESSED_DATA_DIR,
        TABLES_DIR,
        REPORTS_DIR / "figures",
        PROJECT_ROOT / "models",
        REPORTS_DIR / "model_development_summary.md",
    )
    logging.info(
        "Phase 6 complete: selected=%s (%s), validation threshold=%.2f",
        result["selected_family"],
        result["selected_candidate_id"],
        result["selected_threshold"],
    )
    logging.info("No final-test cache or 2024 outcome was loaded.")


if __name__ == "__main__":
    main()
