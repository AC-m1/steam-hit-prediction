# Steam hit prediction

University Business Data Analytics project investigating which characteristics distinguish successful Steam games and how well release-time information can predict a later hit.

The analytical implementation is complete through Phase 9: requirements review, data understanding, frozen research design, leakage-safe preparation, development-only EDA, temporal model selection, the one-time 2024 final evaluation, secondary robustness analysis, and reproducibility consolidation.

## Environment setup

Python 3.11 or newer is required by the pinned scikit-learn release. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data placement

The profiler checks these locations in order:

1. `data/raw/steam_cleaned_2026.csv`
2. `steam_cleaned_2026.csv` at the project root

The raw CSV is excluded from Git because of its size. Do not modify the raw file.

## Reproduce and validate

In a clean workspace, reproduce development phases through model selection without opening the final-test boundary:

```powershell
.\.venv\Scripts\python.exe -B scripts\run_pipeline.py --through-phase 6
```

From a clean workspace, reproduce all generated phases only when the final-evaluation boundary is intentionally acknowledged:

```powershell
.\.venv\Scripts\python.exe -B scripts\run_pipeline.py --through-phase 9 --include-final-evaluation
```

The runner refuses to overwrite existing locked Phase 4/6 features or models in a completed workspace. The Phase 7 lock also prevents silent changes to the raw CSV, target-free final features, selected-model record, or fitted model artifacts. For this completed workspace, use the verification suite:

```powershell
.\.venv\Scripts\python.exe -B scripts\run_validations.py
```

The consolidated command runs 46 unit tests, every Phase 2-9 validator, and `pip check`.

## Project structure

- `src/`: reusable profiling, preparation, modeling, evaluation, robustness, and reproducibility logic.
- `scripts/`: ordered executable workflows and validators.
- `tests/`: deterministic unit tests for critical parsing, leakage, metrics, locking, sensitivity, and manifest behavior.
- `docs/`: requirements, target design, assumptions, and methodology records.
- `reports/`: generated engineering summaries, machine-readable tables, and static figures.
- `data/`: ignored derived caches; the final-test feature cache remains target-free.
- `models/`: ignored fitted pipelines protected by the Phase 7 hash lock.

## Run the Phase 2 profile

The profiler itself uses only the standard library.

```powershell
.\.venv\Scripts\python.exe -B scripts\inspect_data.py
```

To specify another source or output directory:

```powershell
.\.venv\Scripts\python.exe -B scripts\inspect_data.py --csv data/raw/steam_cleaned_2026.csv --output-dir reports/tables
```

Run validation tests:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts\validate_phase2_outputs.py
```

## Run the Phase 3 research design

```powershell
.\.venv\Scripts\python.exe -B scripts\design_research.py
.\.venv\Scripts\python.exe -B scripts\validate_phase3_outputs.py
```

Phase 3 freezes the primary population, ownership-based hit target, temporal train/validation/test design, sensitivity definitions, eligible source columns, and leakage blacklist. The rationale is in `docs/target_definition.md`; the generated evidence is summarized in `reports/research_design_summary.md` and stored in `reports/tables/`.

## Run Phase 4 data preparation

```powershell
.\.venv\Scripts\python.exe -B scripts\prepare_data.py
.\.venv\Scripts\python.exe -B scripts\fit_preprocessor.py
.\.venv\Scripts\python.exe -B scripts\validate_phase4_outputs.py
```

The preparation script streams the raw file once and creates split-specific caches under ignored `data/processed/`. The core scikit-learn preprocessor is fitted on training only and stored under ignored `data/interim/`. Add `--include-text` to `fit_preprocessor.py` only when explicitly evaluating the optional description TF-IDF feature set.

## Run Phase 5 EDA

```powershell
.\.venv\Scripts\python.exe -B scripts\run_eda.py
.\.venv\Scripts\python.exe -B scripts\validate_phase5_outputs.py
```

The EDA reads only training and 2023 validation caches. It creates machine-readable group-rate and association tables plus five static 300-DPI PNG figures. It does not read the final-test cache or inspect 2024 outcomes.

## Run Phase 6 model development

```powershell
.\.venv\Scripts\python.exe -B scripts\train_models.py
.\.venv\Scripts\python.exe -B scripts\validate_phase6_outputs.py
```

Phase 6 tunes a prior baseline, logistic regression, and histogram gradient boosting inside the frozen expanding-window folds. Family winners are compared on 2023 validation using PR-AUC as the primary metric. It does not load the final-test cache or inspect 2024 outcomes.

## Run Phase 7 final evaluation

```powershell
.\.venv\Scripts\python.exe -B scripts\evaluate_final_test.py
.\.venv\Scripts\python.exe -B scripts\validate_phase7_outputs.py
```

The first completed run created `reports/final_test_evaluation_lock.json` before constructing any 2024 labels. That lock records SHA-256 hashes of the raw data, feature cache, model-selection record, and frozen pipelines. Later runs fail if any locked input changes. The evaluation uses the unchanged 31-leaf histogram model and validation-selected 0.25 threshold; it must not be used for further tuning.

## Run Phase 8 robustness analysis

```powershell
.\.venv\Scripts\python.exe -B scripts\run_robustness.py
.\.venv\Scripts\python.exe -B scripts\validate_phase8_outputs.py
```

Phase 8 reuses the selected 31-leaf architecture without new tuning. It evaluates prespecified ownership thresholds, alternative post-release outcomes, population-scope variants, a 2015+ training window, and a secondary stratified random holdout. Every result remains subordinate to the locked temporal Phase 7 evaluation.

## Phase 2 outputs

- `reports/data_profile_summary.md`: concise engineering findings.
- `reports/data_leakage_audit.csv`: preliminary feature/outcome decisions enriched with observed evidence.
- `reports/tables/dataset_overview.csv`: file, shape, date coverage, and profiler memory.
- `reports/tables/column_profile.csv`: types, missingness, cardinality, ranges, and examples for all 38 columns.
- `reports/tables/missing_values.csv`: missingness summary.
- `reports/tables/descriptive_statistics.csv`: numeric field checks and basic statistics.
- `reports/tables/success_measure_summary.csv`: exact quantiles for potential outcome measures.
- `reports/tables/ownership_range_distribution.csv`: ownership intervals and bounds.
- `reports/tables/categorical_cardinality.csv`: multi-value parsing and cardinality.
- `reports/tables/multi_value_frequencies_top50.csv`: leading values for multi-value fields.
- `reports/tables/release_year_distribution.csv`: temporal coverage.
- `reports/tables/data_quality_issues.csv`: explicit validation results and review flags.
- `reports/tables/duplicate_names.csv`: repeated titles with distinct records.
- `reports/tables/non_game_indicators.csv` and `non_game_indicator_examples.csv`: possible non-game screening signals, not exclusions.
- `reports/tables/free_to_play_snapshot_summary.csv`: current zero-price versus explicit Free To Play evidence.
- `reports/tables/potential_target_assessment.csv`: candidate outcome comparison for Phase 3.

## Phase 3 outputs

- `reports/tables/analysis_population_flow.csv`: sequential population rules and counts.
- `reports/tables/hit_definition_analysis.csv`: training/validation prevalence for candidate definitions.
- `reports/tables/target_definition_agreement.csv`: primary-versus-alternative agreement.
- `reports/tables/target_prevalence_by_year_pretest.csv`: annual prevalence through validation only.
- `reports/tables/population_sensitivity_pretest.csv`: scope and `0 - 0` sensitivity results.
- `reports/tables/temporal_split_summary.csv`: split dates/sizes with final-test outcomes withheld.
- `reports/tables/temporal_cv_folds.csv`: expanding-window tuning folds.
- `reports/tables/predictive_feature_plan.csv`: frozen source-column decisions and fitting rules.

## Phase 4 outputs

- `reports/data_cleaning_log.csv`: sequential exclusions, counts, and reasons.
- `reports/data_preparation_summary.md`: concise engineering summary.
- `reports/tables/prepared_feature_manifest.csv`: prepared field, source, transformation, and modeling role.
- `reports/tables/prepared_split_summary.csv`: cache sizes and target-isolation status.
- `reports/tables/preparation_quality_summary.csv`: parser fallback counts and handling.
- `reports/tables/preprocessing_validation_core.csv`: fit/transform scope, dimensions, and sparsity.
- `reports/tables/preprocessor_feature_names_core.csv`: the 295 training-fitted output feature names.

## Phase 5 outputs

- `reports/eda_summary.md`: computed findings and interpretation constraints.
- `reports/tables/eda_class_balance.csv` and `eda_release_year.csv`: class and temporal drift evidence.
- `reports/tables/eda_release_month.csv`: release-month prevalence with sample sizes and intervals.
- `reports/tables/eda_genre_hit_rates.csv` and `eda_category_hit_rates.csv`: overlapping multi-label comparisons.
- `reports/tables/eda_free_to_play.csv` and `eda_platform_support.csv`: scope and platform comparisons.
- `reports/tables/eda_numeric_associations.csv`: raw means and standardized descriptive differences.
- `reports/tables/eda_figure_manifest.csv`: figure questions, source tables, scope, and DPI.
- `reports/figures/*.png`: five visually verified, thesis-quality static figures.

## Phase 6 outputs

- `reports/model_development_summary.md`: selection protocol, validation results, and limitations.
- `reports/tables/model_candidate_cv.csv` and `model_candidate_cv_summary.csv`: fold-level and aggregate temporal tuning evidence.
- `reports/tables/validation_model_metrics.csv`: dummy, logistic, and nonlinear validation metrics.
- `reports/tables/validation_threshold_sweep.csv`: validation-only precision/recall/F1 trade-off.
- `reports/tables/validation_calibration_bins.csv`: quantile calibration evidence.
- `reports/tables/logistic_coefficients.csv`: transformed-feature coefficients and conditional-association warning.
- `reports/tables/model_selection.csv`: frozen selected family, configuration, and 0.25 threshold.
- `reports/tables/modeling_figure_manifest.csv`: validation figure scope and DPI.
- `reports/figures/validation_*.png`: precision-recall, ROC, and calibration figures.
- `models/*.joblib`: ignored fitted development pipelines, including `selected_model_pipeline.joblib`.

## Phase 7 outputs

- `reports/final_test_evaluation_lock.json`: immutable pre-unlock input hashes and evaluation contract.
- `reports/final_evaluation_summary.md`: concise held-out results and interpretation limits.
- `reports/tables/final_test_model_metrics.csv`: complete dummy, logistic, and nonlinear model comparison.
- `reports/tables/final_test_selected_threshold_metrics.csv`: default and frozen 0.25 threshold behavior.
- `reports/tables/final_test_ranking_metrics.csv`: tie-aware ranking metrics at 5%, 10%, and 20% capacity.
- `reports/tables/final_test_calibration_bins.csv` and `final_test_bootstrap_intervals.csv`: probability quality and uncertainty.
- `reports/tables/final_test_validation_comparison.csv`: 2023-to-2024 metric changes.
- `reports/tables/final_test_permutation_importance.csv`: model-agnostic predictive importance with non-causal warnings.
- `reports/tables/final_test_predictions.csv`: auditable held-out probabilities and frozen-threshold decisions.
- `reports/tables/final_test_figure_manifest.csv` and `reports/figures/final_test_*.png`: six visually checked 300-DPI figures.

## Phase 8 outputs

- `reports/robustness_summary.md`: computed secondary findings and interpretation boundaries.
- `reports/tables/robustness_target_thresholds.csv`: fixed-architecture results for 20k, 50k, 100k, and 200k ownership boundaries.
- `reports/tables/robustness_alternative_outcomes.csv`: review-volume, Peak-CCU, and estimated gross-revenue-proxy variants.
- `reports/tables/robustness_population_subsets.csv`: `0 - 0`, broad product-scope, recent-training, and paid-oriented checks.
- `reports/tables/robustness_validation_design.csv`: temporal versus random validation, including prevalence-adjusted PR-AUC skill.
- `reports/tables/robustness_figure_manifest.csv` and `reports/figures/robustness_*.png`: four visually checked 300-DPI figures.

## Phase 9 outputs

- `reports/technical_summary.md`: concise engineering handoff with primary results, limitations, and reproduction contract.
- `reports/tables/reproducibility_environment.csv`: Python, input, random-state, and exact installed-package evidence.
- `reports/tables/reproducibility_commands.csv`: ordered phase commands, validators, and boundary notes.
- `reports/tables/project_artifact_manifest.csv`: SHA-256 hashes, sizes, row counts, and figure metadata for every generated report artifact.
- `scripts/run_pipeline.py`: guarded ordered reproduction entry point.
- `scripts/run_validations.py`: complete unit, phase, and dependency verification entry point.

## Academic-use boundary

AI assistance is permitted for coding under the supplied university rules when its use is comprehensively documented and disclosed. The student must independently write the submitted report. Repository documentation and assistant-generated text must not be copied or paraphrased into the report.
