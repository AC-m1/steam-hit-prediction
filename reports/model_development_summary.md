# Phase 6 model-development summary

This is a reproducible engineering record, not submission-ready report prose. Models use 2010-2022 training outcomes and 2023 validation outcomes only. No final-test feature cache or 2024 outcome was read.

## Selection protocol

- Candidate hyperparameters were compared by mean PR-AUC across four expanding-window folds ending in 2019-2022.
- The family winners were refitted on all 60,430 training rows and evaluated on 13,286 validation rows.
- The selected family is `hist_gradient_boosting`. Validation PR-AUC exceeds logistic by 0.058102, at least the predeclared 0.005 parsimony margin.
- The validation-selected F1 threshold is 0.25. This threshold is frozen before final-test evaluation.

## Validation evidence

- Logistic regression: PR-AUC 0.3536, ROC-AUC 0.8325, Brier score 0.0380, Precision@10% 0.2634, Recall@10% 0.5582, lift@10% 5.58.
- Histogram gradient boosting: PR-AUC 0.4117, ROC-AUC 0.8615, Brier score 0.0354, Precision@10% 0.2882, Recall@10% 0.6108, lift@10% 6.11.
- Selected model at the default 0.50 threshold: precision 0.5492, recall 0.2584, and F1 0.3514. Ranking and probability metrics are more informative than accuracy under the observed class imbalance.

## Interpretation constraints

- Validation performance is model-selection evidence, not the final unbiased estimate. The 2024 test remains unopened.
- The temporal prevalence shift can degrade calibration even when ranking remains useful. Calibration curves and Brier scores must be carried into Phase 7.
- Logistic coefficients are conditional predictive associations in the transformed feature space. They are not causal effects or standalone business prescriptions.
- Hyperparameter search was deliberately small. No result was discarded for being unfavorable.

Candidate, fold, metric, coefficient, calibration, threshold, and selection evidence is stored in `reports/tables/model_*.csv` and `reports/tables/validation_*.csv`.
