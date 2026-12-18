"""Tests for Phase 9 reproducibility metadata helpers."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.reproducibility import (
    MANIFEST_NAME,
    artifact_manifest_rows,
    command_rows,
    parse_requirements,
    phase_for_artifact,
)


class PhaseClassificationTests(unittest.TestCase):
    def test_known_artifacts_map_to_phases(self) -> None:
        cases = {
            "reports/tables/dataset_overview.csv": "2",
            "reports/tables/temporal_cv_folds.csv": "3",
            "reports/tables/preprocessing_validation_core.csv": "4",
            "reports/tables/eda_release_year.csv": "5",
            "reports/tables/model_selection.csv": "6",
            "reports/tables/final_test_model_metrics.csv": "7",
            "reports/tables/robustness_target_thresholds.csv": "8",
            "reports/technical_summary.md": "9",
        }
        for path, phase in cases.items():
            self.assertEqual(phase_for_artifact(path), phase)

    def test_commands_cover_every_executable_phase(self) -> None:
        rows = command_rows()
        self.assertEqual({int(row["phase"]) for row in rows}, set(range(2, 10)))
        self.assertTrue(all("validate_phase" in row["validator"] for row in rows))


class RequirementTests(unittest.TestCase):
    def test_exact_pins_are_parsed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requirements.txt"
            path.write_text("# comment\nnumpy==2.5.3\nscipy==1.18.1\n", encoding="utf-8")
            self.assertEqual(
                parse_requirements(path),
                [("numpy", "2.5.3"), ("scipy", "1.18.1")],
            )

    def test_unpinned_requirement_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requirements.txt"
            path.write_text("numpy>=2\n", encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "not exactly pinned"):
                parse_requirements(path)


class ArtifactManifestTests(unittest.TestCase):
    def test_manifest_hashes_reports_and_excludes_itself(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tables = root / "reports" / "tables"
            figures = root / "reports" / "figures"
            tables.mkdir(parents=True)
            figures.mkdir(parents=True)
            (root / "reports" / "technical_summary.md").write_text(
                "summary", encoding="utf-8"
            )
            (tables / "sample.csv").write_text("a\n1\n2\n", encoding="utf-8")
            (tables / MANIFEST_NAME).write_text("excluded", encoding="utf-8")
            Image.new("RGB", (20, 10), "white").save(
                figures / "sample.png", dpi=(300, 300)
            )
            rows = artifact_manifest_rows(root)
            paths = {row["relative_path"] for row in rows}
            self.assertEqual(
                paths,
                {
                    "reports/figures/sample.png",
                    "reports/tables/sample.csv",
                    "reports/technical_summary.md",
                },
            )
            csv_row = next(row for row in rows if row["relative_path"].endswith("sample.csv"))
            self.assertEqual(csv_row["record_count"], 2)
            self.assertEqual(len(csv_row["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
