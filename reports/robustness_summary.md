# Phase 8 robustness analysis

This is a reproducible engineering record, not submission-ready report prose. Every analysis is secondary to the locked Phase 7 primary result. The selected 31-leaf architecture was reused without hyperparameter or threshold tuning.

## Alternative ownership thresholds

- Final-test PR-AUC is 0.3953 for the 20,000 lower-bound target, 0.3574 at 50,000, 0.3261 at the primary 100,000 boundary, and 0.2898 at 200,000.
- Each non-primary target refits the fixed architecture on 2010-2022 labels defined before final evaluation. Different targets have different prevalence and business meaning, so their PR-AUC values are not directly interchangeable.

## Alternative outcomes

- Final-test PR-AUC is 0.4472 for the training-derived high-review target and 0.5077 for the high-Peak-CCU target.
- The estimated gross-revenue proxy variant has PR-AUC 0.3587. It combines current snapshot price with an ownership midpoint and is not actual revenue.

## Population and time-window checks

- Primary final-test PR-AUC/lift are 0.3261/5.79. Excluding `0 - 0` records gives 0.3480/5.67; the broad possible-non-game filter gives 0.3316/5.88; and the paid-oriented subset gives 0.3433/5.82.
- Training only on 2015-2022 gives final-test PR-AUC 0.3292 and lift 5.91.

## Validation-design diagnostic

- The fixed temporal 2023 validation has PR-AUC 0.4117 at 4.72% prevalence (prevalence-adjusted PR-AUC skill 0.3826). The stratified random holdout has PR-AUC 0.6241 at 10.23% prevalence (skill 0.5813).
- The random result is a secondary diagnostic that mixes release eras. Its higher positive prevalence also raises the no-skill PR-AUC baseline; even the adjusted skill and ROC-AUC remain more optimistic. It cannot replace the temporal estimate and may obscure deployment-time distribution shift.

## Interpretation boundary

- Robustness does not mean invariance: target definitions, subset membership, and outcome maturity change the estimand and prevalence.
- Scope filters use snapshot metadata and the broad non-game rule is known to include false positives. The `0 - 0` exclusion is an outcome-quality sensitivity, not a deployable pre-release filter.
- No Phase 8 result changes the frozen Phase 7 model or primary test result. All generated outcomes, including unfavorable ones, are retained under `reports/tables/`.
