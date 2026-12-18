# Phase 4 data-preparation summary

This is an engineering record, not submission-ready report prose.

The raw CSV remains unchanged. One streaming pass produced 91,760 eligible prepared rows using the Phase 3 population rules: 60,430 training rows, 13,286 validation rows, and 18,044 final-test rows. The sequential removals are recorded in `reports/data_cleaning_log.csv`.

Training and validation caches contain the fixed binary target. The final-test cache contains features only and has no target column. Its ownership value is not parsed or copied during preparation. Raw outcome, engagement, reception, price/promotion, identifier-like, and community-tag columns are absent from all prepared model inputs.

The prepared representation contains 29 deterministic numeric features, two bounded categorical fields, four parsed multi-value fields, and one optional description-text field. The default core preprocessor excludes description TF-IDF, fits median imputation/scaling, bounded developer/publisher one-hot categories, and top multi-value vocabularies on training only. It creates 295 features. Validation and final-test rows are transformed without refitting.

No eligible row was removed for malformed list syntax. The documented fallback parser handled 1,451 supported-language rows and 1,032 full-audio-language rows in the eligible population. These counts are saved in `reports/tables/preparation_quality_summary.csv`.

Generated prepared data and the fitted preprocessor are stored under ignored `data/processed/` and `data/interim/` paths. Machine-readable feature definitions and validation evidence are under `reports/tables/`.
