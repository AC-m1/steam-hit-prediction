# Phase 3 research-design summary

The primary analysis contains 91,760 releases from 2010–2024 after excluding 13 clearly named dedicated-server applications. Releases from 2025–2026 are excluded for outcome maturity. Broader possible-non-game flags are reserved for sensitivity analysis because Phase 2 inspection found false positives.

The frozen primary hit target is an estimated-ownership lower bound of at least 100,000. Training prevalence is 11.44% (6,911/60,430), while 2023 validation prevalence is 4.72% (627/13,286). The drop is treated as temporal distribution shift and a snapshot/maturity limitation, not removed by retuning the threshold.

Training covers 2010–2022, validation is 2023, and the untouched final test is 2024 with 18,044 records. No final-test target count, prevalence, threshold comparison, or target-agreement result was generated during Phase 3.

The full rationale is in `docs/target_definition.md`. Reproducible evidence is in `reports/tables/analysis_population_flow.csv`, `hit_definition_analysis.csv`, `temporal_split_summary.csv`, `target_definition_agreement.csv`, `target_prevalence_by_year_pretest.csv`, `population_sensitivity_pretest.csv`, `temporal_cv_folds.csv`, and `predictive_feature_plan.csv`.
