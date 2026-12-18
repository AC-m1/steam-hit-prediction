# Phase 5 EDA summary

This is a reproducible engineering summary, not submission-ready report prose. It uses training and 2023 validation outcomes only; no 2024 target was read or reconstructed.

## Central evidence

- Hit prevalence is 11.44% in training (6,911/60,430) and 4.72% in validation (627/13,286). This temporal shift is larger than most within-period feature-group differences and remains the primary validity risk.
- Among the 12 genre labels selected by training volume, `Massively Multiplayer` has the highest training hit rate at 28.04% (n=1,405). Genre labels overlap, and the comparison is associative.
- The explicit Free To Play genre has hit rates of 20.33% in training (n=5,056) and 2.85% in validation (n=1,263). Its association with the target reverses relative to other genres across periods, reinforcing the need for a paid-oriented robustness analysis and explicit temporal interpretation.
- The largest absolute training standardized difference among the selected numeric metadata is `Category count` (0.784, hit minus non-hit). This is a predictive association, not evidence that changing the feature would cause success.

## Reading constraints

- Current snapshot metadata may not equal metadata at launch.
- Older games have had more time to accumulate ownership and arose in a smaller Steam catalogue.
- Multi-label genre/category groups overlap; rates are not mutually exclusive market shares.
- Wilson intervals quantify binomial sampling uncertainty only. They do not capture ownership-estimate error, selection bias, snapshot timing, or multiple comparisons.
- Current price is deliberately omitted from predictive EDA because it is not launch price. Post-release outcomes remain available in the Phase 2 retrospective tables but do not enter Phase 5 predictor comparisons.

Machine-readable results are in `reports/tables/eda_*.csv`; figures are in `reports/figures/` at 300 DPI.
