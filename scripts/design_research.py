"""Run Phase 3 research-design analysis without training models."""

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TABLES_DIR  # noqa: E402
from src.data_loading import resolve_raw_csv  # noqa: E402
from src.research_design import run_research_design  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the Phase 3 research design.")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=TABLES_DIR)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    csv_path = resolve_raw_csv(args.csv)
    summary = run_research_design(csv_path, args.output_dir)
    logging.info(
        "Phase 3 design complete: eligible=%s, train=%s, validation=%s, final_test=%s",
        f"{summary['eligible_count']:,}",
        f"{summary['train_count']:,}",
        f"{summary['validation_count']:,}",
        f"{summary['final_test_count']:,}",
    )
    logging.info("Final-test target labels were not summarized or compared.")


if __name__ == "__main__":
    main()

