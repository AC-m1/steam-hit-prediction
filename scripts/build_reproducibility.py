"""Build Phase 9 environment, command, artifact, and technical manifests."""

import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loading import resolve_raw_csv  # noqa: E402
from src.reproducibility import run_reproducibility_build  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_reproducibility_build(PROJECT_ROOT, resolve_raw_csv())
    if result["environment_mismatch_count"]:
        raise AssertionError(
            f"Environment has {result['environment_mismatch_count']} mismatch(es)"
        )
    logging.info(
        "Phase 9 manifests built: artifacts=%s, environment_items=%s, commands=%s",
        result["artifact_count"],
        result["environment_item_count"],
        result["command_count"],
    )


if __name__ == "__main__":
    main()
