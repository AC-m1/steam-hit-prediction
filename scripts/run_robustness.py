"""Run Phase 8 analyses secondary to the locked final evaluation."""

import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.data_loading import resolve_raw_csv  # noqa: E402
from src.robustness import run_robustness_analysis  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_robustness_analysis(
        resolve_raw_csv(),
        PROCESSED_DATA_DIR,
        TABLES_DIR,
        REPORTS_DIR / "figures",
        PROJECT_ROOT / "models",
        REPORTS_DIR,
    )
    logging.info(
        "Phase 8 complete: targets=%s, outcomes=%s, populations=%s; "
        "locked primary PR-AUC remains %.4f",
        result["target_variants"],
        result["alternative_outcomes"],
        result["population_variants"],
        result["primary_pr_auc"],
    )


if __name__ == "__main__":
    main()
