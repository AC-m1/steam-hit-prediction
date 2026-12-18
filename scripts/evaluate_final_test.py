"""Run the one-time Phase 7 evaluation of frozen models on 2024."""

import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.data_loading import resolve_raw_csv  # noqa: E402
from src.final_evaluation import run_final_evaluation  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_final_evaluation(
        resolve_raw_csv(),
        PROCESSED_DATA_DIR,
        TABLES_DIR,
        REPORTS_DIR / "figures",
        PROJECT_ROOT / "models",
        REPORTS_DIR,
    )
    logging.info(
        "Final test evaluated: rows=%s, hits=%s (%.2f%%), selected PR-AUC=%.4f",
        f"{result['observation_count']:,}",
        f"{result['hit_count']:,}",
        100 * result["hit_rate"],
        result["selected_pr_auc"],
    )
    logging.info(
        "Frozen selected model and threshold %.2f were not retuned.",
        result["selected_threshold"],
    )


if __name__ == "__main__":
    main()
