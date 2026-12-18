# Phase 3 target and validation design

This file freezes the research design before cleaning, feature fitting, or model training. It is an engineering record, not submission-ready report prose.

## Primary population

- Include releases dated from 2010 through 2024.
- Exclude only applications whose title contains `Dedicated Server` (13 otherwise eligible records). This narrow rule removes clear infrastructure while avoiding the false positives found in broader text-based non-game flags.
- Keep ambiguous demos, DLC-like titles, software/tool genres, soundtracks, and repeated names in the primary population. Evaluate the broad non-game screen only as a sensitivity analysis.
- Exclude 2025 and partial 2026 from primary modeling because snapshot outcomes have had too little time to accumulate.
- Keep free-to-play games in the primary population. Use the explicit `Free To Play` genre for a paid-oriented sensitivity subset; do not infer permanent free-to-play status from current price.

The resulting eligible population is 91,760 records.

## Primary hit target

The binary target is `owner_lower_ge_100k`:

```text
hit = 1 if the lower bound of Estimated owners is at least 100,000
hit = 0 otherwise
```

This definition represents broad market reach, uses an observed ownership-band boundary, and is conservative: every positive record's full reported interval starts at 100,000 owners or more. It avoids treating interval midpoints as exact observations. The threshold was fixed without final-test outcomes.

The training-only 90th percentile of ownership midpoint is 150,000. Because ownership is coarsely banded, including ties at that midpoint produces exactly the same labels as the primary target (11.44% training prevalence); excluding ties lowers training prevalence to 7.03%. This tie sensitivity is a reason to prefer the interpretable lower-bound rule over a nominal percentile label.

The `0 - 0` range is retained as a non-hit in the primary analysis because its lower bound does not meet the threshold. Since it may encode unknown or extremely low reach, a sensitivity analysis excludes those records. This leaves every hit unchanged and changes prevalence from 11.44% to 11.86% in training and from 4.72% to 5.38% in validation.

## Alternative outcomes and thresholds

Alternative definitions are diagnostic or sensitivity targets, not interchangeable measurements:

- ownership lower bound at 20,000, 50,000, and 200,000;
- training 90th percentile of total review volume: at least 813 reviews;
- training 90th percentile of Peak CCU: at least 3;
- training 90th percentile of estimated gross revenue proxy: at least 374,250 in source-price units.

The review-volume definition has the strongest non-identical agreement with the primary target (positive-class Jaccard 0.610 in training and 0.584 in validation). Peak CCU and the commercial proxy capture meaningfully different notions of success. `Price * ownership midpoint` is only an estimated gross revenue proxy, never actual revenue.

All percentile thresholds were derived from the training partition only. Candidate definitions were compared on training and validation records only. Final-test target counts and rates were deliberately withheld until the locked Phase 7 evaluation.

## Temporal design

| Role | Release dates | Records | Primary hit information |
|---|---:|---:|---|
| Training/model development | 2010–2022 | 60,430 | 6,911 hits; 11.44% |
| Model-selection validation | 2023 | 13,286 | 627 hits; 4.72% |
| Final test | 2024 | 18,044 | Opened once in Phase 7: 628 hits; 3.48% |

Model tuning within the training period uses expanding windows: 2010–2018/2019, 2010–2019/2020, 2010–2020/2021, and 2010–2021/2022. Learned preprocessing, category selection, feature selection, calibration, hyperparameters, and decision thresholds must be fitted inside these training folds.

The primary target rate falls substantially across release cohorts, from unusually high rates in early Steam years to 5.22% in 2022 and 4.72% in 2023. This is not corrected by redefining the target after seeing validation. It is treated as a central distribution-shift and outcome-maturity limitation. Release year is retained as a predictor, evaluation must report cohort prevalence and calibration, and a 2015-or-later training sensitivity is required. Tree-model temporal extrapolation should not be assumed.

Phase 7 confirmed a further decline to 3.48% in 2024. The primary model, target, feature set, and 0.25 threshold remain frozen; this test result is not a new tuning input.

Phase 8 retained this target as primary. Fixed-architecture 2024 sensitivity results were PR-AUC 0.3953 at the 20,000 ownership lower-bound threshold, 0.3574 at 50,000, and 0.2898 at 200,000, compared with 0.3261 at 100,000. Because prevalence ranges from 12.24% to 1.83%, these values describe different estimands and are not direct evidence that one threshold is superior.

## Frozen predictor policy

The source-column-level plan is in `reports/tables/predictive_feature_plan.csv`; the same decisions enrich `reports/data_leakage_audit.csv`. The eligible sources are:

`Name`, `Release date`, `Required age`, `About the game`, `Supported languages`, `Full audio languages`, `Website`, `Support url`, `Support email`, `Windows`, `Mac`, `Linux`, `Notes`, `Developers`, `Publishers`, `Categories`, `Genres`, and `Screenshots`.

Only documented derived features enter models. Raw titles, URLs, email addresses, and screenshot URLs do not. High-cardinality and multi-value selections are learned from training folds only.

The programmatic leakage blacklist is defined in `src/config.py`. It excludes the identifier, target/outcome measures, current price and discount, DLC/achievement counts, reviews and scores, playtime, recommendations, community tags, and other snapshot signals that may reveal post-release success.

## Reproducible evidence

Run `python -B scripts/design_research.py` to regenerate the Phase 3 tables, then `python -B scripts/validate_phase3_outputs.py`. Detailed counts are stored under `reports/tables/`; do not replace these records with manually calculated values.
