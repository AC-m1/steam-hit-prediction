"""Run project phases in order with an explicit final-evaluation boundary."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE_SCRIPTS = {
    2: ("scripts/inspect_data.py",),
    3: ("scripts/design_research.py",),
    4: ("scripts/prepare_data.py", "scripts/fit_preprocessor.py"),
    5: ("scripts/run_eda.py",),
    6: ("scripts/train_models.py",),
    7: ("scripts/evaluate_final_test.py",),
    8: ("scripts/run_robustness.py",),
    9: ("scripts/build_reproducibility.py",),
}


def run_command(arguments: list[str]) -> None:
    command = [sys.executable, "-B", *arguments]
    print(f"\n>>> {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce project phases in order. Phase 7+ requires explicit acknowledgment."
    )
    parser.add_argument("--from-phase", type=int, choices=range(2, 10), default=2)
    parser.add_argument("--through-phase", type=int, choices=range(2, 10), default=6)
    parser.add_argument(
        "--include-final-evaluation",
        action="store_true",
        help="Acknowledge that Phase 7 opens/reuses the final temporal test.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip each phase validator; intended only for diagnosis.",
    )
    args = parser.parse_args()
    if args.from_phase > args.through_phase:
        parser.error("--from-phase cannot exceed --through-phase")
    if args.through_phase >= 7 and not args.include_final_evaluation:
        parser.error(
            "Phase 7+ requires --include-final-evaluation to acknowledge the locked test boundary"
        )
    selected_phases = set(range(args.from_phase, args.through_phase + 1))
    locked_generated_inputs = (
        PROJECT_ROOT / "data" / "processed" / "final_test_features.csv",
        PROJECT_ROOT / "models" / "dummy_pipeline.joblib",
        PROJECT_ROOT / "models" / "logistic_pipeline.joblib",
        PROJECT_ROOT / "models" / "hist_gradient_boosting_pipeline.joblib",
        PROJECT_ROOT / "models" / "selected_model_pipeline.joblib",
    )
    if (
        (PROJECT_ROOT / "reports" / "final_test_evaluation_lock.json").exists()
        and any(path.exists() for path in locked_generated_inputs)
        and selected_phases.intersection({4, 6})
    ):
        parser.error(
            "Refusing to overwrite existing Phase 7-locked features/models. "
            "Rebuild Phases 4/6 only in a clean workspace, or run validations here."
        )
    for phase in range(args.from_phase, args.through_phase + 1):
        for script in PHASE_SCRIPTS[phase]:
            run_command([script])
        if not args.skip_validation:
            run_command([f"scripts/validate_phase{phase}_outputs.py"])
    if not args.skip_validation:
        run_command(["-m", "unittest", "discover", "-s", "tests", "-v"])


if __name__ == "__main__":
    main()
