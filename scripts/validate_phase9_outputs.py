"""Validate the Phase 9 reproducibility handoff and artifact manifest."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import REPORTS_DIR, TABLES_DIR  # noqa: E402
from src.reproducibility import (  # noqa: E402
    MANIFEST_NAME,
    parse_requirements,
    sha256_file,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise AssertionError(f"Missing Phase 9 output: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"Empty Phase 9 output: {path}")
    return rows


def main() -> None:
    required_directories = ("src", "scripts", "tests", "docs", "reports", "data", "models")
    for directory in required_directories:
        assert (PROJECT_ROOT / directory).is_dir()

    requirements = parse_requirements(PROJECT_ROOT / "requirements.txt")
    assert len(requirements) >= 10
    environment = read_rows(TABLES_DIR / "reproducibility_environment.csv")
    package_rows = [row for row in environment if row["item_type"] == "package"]
    assert len(package_rows) == len(requirements)
    assert all(row["status"] == "match" for row in package_rows)
    assert not [row for row in environment if row["status"] == "mismatch"]

    lock = json.loads(
        (REPORTS_DIR / "final_test_evaluation_lock.json").read_text(encoding="utf-8")
    )
    raw_hash_row = next(row for row in environment if row["item"] == "raw_csv_sha256")
    assert raw_hash_row["observed"] == lock["frozen_input_sha256"]["raw_csv"]

    commands = read_rows(TABLES_DIR / "reproducibility_commands.csv")
    assert len(commands) == 9
    assert {int(row["phase"]) for row in commands} == set(range(2, 10))
    for row in commands:
        scripts = [token for token in row["command"].split() if token.startswith("scripts/")]
        assert len(scripts) == 1 and (PROJECT_ROOT / scripts[0]).exists()
        validator = row["validator"].split()[-1]
        assert (PROJECT_ROOT / validator).exists()

    manifest_path = TABLES_DIR / MANIFEST_NAME
    manifest = read_rows(manifest_path)
    assert len({row["relative_path"] for row in manifest}) == len(manifest)
    current_files = {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in REPORTS_DIR.rglob("*")
        if path.is_file() and path != manifest_path
    }
    assert {row["relative_path"] for row in manifest} == current_files
    for row in manifest:
        path = PROJECT_ROOT / row["relative_path"]
        assert path.stat().st_size == int(row["size_bytes"])
        assert sha256_file(path) == row["sha256"]
        if row["category"] == "machine-readable table":
            read_rows(path)
        if row["category"] == "figure":
            with Image.open(path) as image:
                assert row["pixel_dimensions"] == f"{image.width}x{image.height}"
                assert image.width >= 1_500 and image.height >= 1_200
                dpi = image.info.get("dpi", (0, 0))
                assert 295 <= dpi[0] <= 305 and 295 <= dpi[1] <= 305

    summary = (REPORTS_DIR / "technical_summary.md").read_text(encoding="utf-8")
    assert "not submission-ready report prose" in summary
    assert "No test-set retuning was performed" in summary
    assert "must independently write the submitted report" in summary

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts\\run_pipeline.py" in readme
    assert "scripts\\run_validations.py" in readme
    assert "--include-final-evaluation" in readme

    guard = subprocess.run(
        [
            sys.executable,
            "-B",
            "scripts/run_pipeline.py",
            "--through-phase",
            "7",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert guard.returncode != 0
    assert "--include-final-evaluation" in guard.stderr

    overwrite_guard = subprocess.run(
        [
            sys.executable,
            "-B",
            "scripts/run_pipeline.py",
            "--through-phase",
            "7",
            "--include-final-evaluation",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert overwrite_guard.returncode != 0
    assert "Refusing to overwrite existing Phase 7-locked" in overwrite_guard.stderr

    ignored = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("steam_cleaned_2026.csv", "data/processed/*", "models/*", ".venv/", "tmp/"):
        assert pattern in ignored
    print(
        f"Phase 9 outputs validated: {len(manifest)} hashed report artifacts, "
        f"{len(requirements)} exact packages, guarded pipeline, complete commands, "
        "technical summary, and clean project contract."
    )


if __name__ == "__main__":
    main()
