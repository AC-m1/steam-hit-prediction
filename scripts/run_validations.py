"""Run the complete unit and Phase 2-9 validation suite."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(arguments: list[str]) -> None:
    print(f"\n>>> {' '.join([sys.executable, '-B', *arguments])}", flush=True)
    subprocess.run(
        [sys.executable, "-B", *arguments], cwd=PROJECT_ROOT, check=True
    )


def main() -> None:
    run(["-m", "unittest", "discover", "-s", "tests", "-v"])
    for phase in range(2, 10):
        run([f"scripts/validate_phase{phase}_outputs.py"])
    run(["-m", "pip", "check"])
    print("\nAll unit, phase, and dependency validations passed.")


if __name__ == "__main__":
    main()
