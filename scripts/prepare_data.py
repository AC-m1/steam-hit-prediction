"""Run Phase 4 streaming data preparation."""

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR  # noqa: E402
from src.data_loading import resolve_raw_csv  # noqa: E402
from src.data_preparation import (  # noqa: E402
    run_data_preparation,
    validate_prepared_headers,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare leakage-safe temporal data.")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    result = run_data_preparation(
        resolve_raw_csv(args.csv), args.output_dir, REPORTS_DIR
    )
    validate_prepared_headers(args.output_dir)
    logging.info(
        "Prepared %s eligible rows: train=%s, validation=%s, final_test=%s",
        f"{result['eligible_count']:,}",
        f"{result['train_count']:,}",
        f"{result['validation_count']:,}",
        f"{result['final_test_count']:,}",
    )
    logging.info("The final-test cache contains features only; its target is absent.")


if __name__ == "__main__":
    main()
