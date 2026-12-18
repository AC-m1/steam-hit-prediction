"""Fit and validate Phase 4 preprocessing on training data only."""

import argparse
import logging
import sys
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, TABLES_DIR  # noqa: E402
from src.data_profiling import write_csv  # noqa: E402
from src.preprocessing import (  # noqa: E402
    build_preprocessor,
    read_prepared_split,
    transformed_matrix_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit leakage-safe preprocessing using training rows only."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=INTERIM_DATA_DIR)
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Fit the optional bounded description TF-IDF augmentation.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = read_prepared_split(
        args.processed_dir / "train_prepared.csv", include_text=args.include_text
    )
    if train.y is None:
        raise AssertionError("Training target is required")
    preprocessor = build_preprocessor(include_text=args.include_text)
    train_matrix = preprocessor.fit_transform(train.X, train.y)

    validation = read_prepared_split(
        args.processed_dir / "validation_prepared.csv",
        include_text=args.include_text,
    )
    validation_matrix = preprocessor.transform(validation.X)
    final_test = read_prepared_split(
        args.processed_dir / "final_test_features.csv",
        include_text=args.include_text,
    )
    if final_test.y is not None:
        raise AssertionError("Final-test target must be unavailable during preprocessing")
    final_test_matrix = preprocessor.transform(final_test.X)

    feature_names = preprocessor.get_feature_names_out(train.input_columns)
    mode = "with_text" if args.include_text else "core"
    artifact_path = args.output_dir / f"preprocessor_{mode}.joblib"
    joblib.dump(preprocessor, artifact_path)

    summary_rows = []
    for split, prepared, matrix, action in (
        ("train", train, train_matrix, "fit_transform"),
        ("validation", validation, validation_matrix, "transform_only"),
        ("final_test", final_test, final_test_matrix, "transform_only_features_no_target"),
    ):
        output_columns, nonzero, density = transformed_matrix_summary(matrix)
        summary_rows.append(
            {
                "preprocessor": mode,
                "split": split,
                "action": action,
                "input_rows": len(prepared.app_ids),
                "raw_model_input_columns": len(prepared.input_columns),
                "output_feature_count": output_columns,
                "nonzero_values": nonzero,
                "matrix_density": round(density, 8),
                "target_loaded": "yes" if prepared.y is not None else "no",
            }
        )
    write_csv(
        TABLES_DIR / f"preprocessing_validation_{mode}.csv",
        list(summary_rows[0].keys()),
        summary_rows,
    )
    write_csv(
        TABLES_DIR / f"preprocessor_feature_names_{mode}.csv",
        ["feature_index", "feature_name"],
        [
            {"feature_index": index, "feature_name": name}
            for index, name in enumerate(feature_names)
        ],
    )
    logging.info(
        "Fitted %s preprocessor on %s training rows only; output features=%s",
        mode,
        f"{len(train.app_ids):,}",
        f"{len(feature_names):,}",
    )
    logging.info("Validation and final-test features were transform-only.")


if __name__ == "__main__":
    main()
