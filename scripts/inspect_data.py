"""Run the Phase 2 data-understanding audit."""

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TABLES_DIR  # noqa: E402
from src.data_loading import resolve_raw_csv  # noqa: E402
from src.data_profiling import profile_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile the raw Steam dataset without loading it fully into memory."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to the raw Steam CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory for machine-readable profile tables.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    csv_path = resolve_raw_csv(args.csv)
    summary = profile_dataset(csv_path, args.output_dir)
    logging.info(
        "Profiled %s rows and %s columns from %s",
        f"{summary['row_count']:,}",
        summary["column_count"],
        csv_path.name,
    )
    logging.info("Profile tables written to %s", args.output_dir.resolve())


if __name__ == "__main__":
    main()

