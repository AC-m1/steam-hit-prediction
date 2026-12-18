# Phase 7 final temporal evaluation

This is a reproducible engineering record, not submission-ready report prose. The frozen models and 0.25 threshold were evaluated once on 18,044 releases from 2024. No model, feature, target, or threshold was changed after unlocking the labels.

## Held-out population

- The 2024 test contains 628 hits among 18,044 releases, a prevalence of 3.48%.
- The target remains the estimated-ownership lower bound of at least 100,000. It is estimated reach, not exact ownership or sales.

## Frozen model results

- Histogram gradient boosting: PR-AUC 0.3261 (bootstrap 95% interval 0.2885-0.3669), ROC-AUC 0.8487, and Brier score 0.0291.
- Logistic regression: PR-AUC 0.2703, ROC-AUC 0.8086, and Brier score 0.0316.
- At the top 10% review capacity, the selected model has precision 0.2017, recall 0.5796, and lift 5.79 over random ranking.
- At the frozen 0.25 threshold, precision is 0.3406, recall is 0.4490, and F1 is 0.3874. The threshold was not optimized on 2024.

## Interpretation boundary

- These results are the final unbiased temporal evaluation for the frozen primary pipeline. Phase 8 robustness analyses may examine prespecified alternative targets/subsets, but must not replace or retune the primary result.
- Bootstrap intervals represent sampling variability conditional on this dataset and frozen model. They do not include ownership-estimation error, snapshot timing, or broader market-regime uncertainty.
- Permutation importance describes dependence of this model's test ranking on prepared inputs. It is sensitive to correlated features and is not causal.
- The snapshot design still approximates a launch-time forecasting problem; several metadata fields may have changed after release.

Detailed metrics, ranking capacities, calibration bins, predictions, uncertainty intervals, validation-to-test changes, and importance results are stored under `reports/tables/`.
