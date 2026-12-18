# Methodology notes

This file records implementation decisions and evidence for the coding project. It is not submission-ready report prose.

## Phase 1: requirements audit

- The three supplied university PDFs were extracted and reviewed before analytical implementation.
- The handbook is treated as the definitive source where wording differs.
- The detailed requirements matrix and conflicts are recorded in `docs/project_requirements.md`.
- AI may support coding, but the submitted report must not contain AI-generated or AI-paraphrased prose. AI interactions and contributions must be disclosed as required by the handbook.

## Phase 2: data understanding

### Input and execution strategy

- Source file: `steam_cleaned_2026.csv`.
- Observed size: 381,345,410 bytes (363.7 MiB).
- Observed shape: 114,172 data rows and 38 columns.
- The profiler streams the raw CSV once and leaves it unchanged.
- The profiling run used 56.9 MiB of peak Python-tracked allocation. This is the profiler's allocation footprint, not an estimate of a pandas DataFrame.
- Exact sets/counters are used where academically important and memory-safe, including AppID, names, ownership bands, booleans, and bounded numeric fields.
- High-cardinality distinct counts use HyperLogLog with 4,096 registers. Outputs label these values as estimates.
- Exact row-duplicate detection uses a 128-bit BLAKE2b digest. No exact duplicate row was found. Hash collision risk is negligible but not mathematically zero.

### Observed integrity and coverage

- All 114,172 rows have the expected 38 fields.
- All AppIDs are nonblank and unique.
- There are 113,157 unique names. A total of 1,015 rows repeat a name used by an earlier AppID. These are not treated as duplicate games automatically.
- All release dates parse with the observed `%b %d, %Y` format.
- Release dates range from 1997-06-30 to 2026-01-05.
- Fourteen dates precede Steam's public launch date. They may refer to an original release or back-catalog date and are flagged for review rather than removed.
- The 2026 data contains only 84 releases through 2026-01-05. It is a partial period and should not be used mechanically as the final test period.

### Missingness and special encodings

- Highest missingness: Metacritic URL 96.33%, editorial review quotes 89.46%, notes 80.36%, website 56.65%, support URL 52.73%, and tags 27.15%.
- The numeric score/count fields contain no blanks, but zeros can encode either a genuine zero or absence. For example, Metacritic score is zero for 96.33% of rows and User score is zero for 99.965%.
- Windows support is true for 99.962% of rows and is near-constant.
- Language fields use Python-list-like strings. `literal_eval` fails for 1,935 supported-language rows and 1,120 full-audio-language rows. A bracket-bounded comma fallback is used, affected rows are flagged, and examples are retained.
- Developer and publisher values are not split on commas because company names such as `KOEI TECMO GAMES CO., LTD.` contain commas. Raw combinations are retained until the source's escaping/provenance is established.

### Outcome and target candidates

- Estimated owners is present for all rows as a coarse lower-upper interval. All intervals parse and have ordered bounds.
- The `0 - 20000` band contains 75,283 rows (65.94%). The separate `0 - 0` band contains 13,409 rows (11.74%). The meaning of `0 - 0` must be resolved or handled explicitly during target construction.
- Estimated owners is the leading primary target candidate because it represents reach, but its interval uncertainty and snapshot nature must be acknowledged.
- Total user reviews (`Positive + Negative`) and Peak CCU are alternative post-release success measures for sensitivity analysis.
- Recommendations, scores, and playtime are descriptive outcomes. They are not eligible pre-release predictors.
- A current-price-times-owner-midpoint calculation is retained only as an estimated gross revenue proxy. It is not actual revenue.
- Phase 2 does not choose a target threshold. Thresholds must be determined in Phase 3 without using the final test distribution.

### Price and free-to-play evidence

- The dataset labels the field `Price`, not launch price. It is treated as current snapshot price.
- A total of 40,608 rows (35.57%) have a nonzero discount, which confirms that price-related fields are time-varying.
- Current price is zero for 17,891 rows (15.67%). The explicit `Free To Play` genre occurs in 12,100 rows (10.60%).
- Both signals agree for 11,971 rows. There are 5,920 zero-price rows without the Free To Play genre and 129 Free To Play rows with nonzero current price.
- Free-to-play status will therefore not be inferred from current price alone. The explicit genre and other metadata will be reviewed together in Phase 3.

### Product scope

- No explicit app/product-type column exists.
- Conservative name/genre/tag rules flag 2,712 rows (2.38%) with at least one possible soundtrack, demo, playtest, dedicated server, explicit DLC, artbook, software, or tool indicator.
- Indicator examples show false-positive risk. For example, a title can contain `DLC` while being a standalone game, and software-related genres can be attached to game-like products.
- No row is excluded in Phase 2. Product-scope rules require inspection and a documented decision in Phase 3/4.

### Leakage position after profiling

- Definite post-release outcomes remain excluded from prediction: owners, CCU, scores, positive/negative reviews, recommendations, and all playtime fields.
- Community tags remain excluded because they can accumulate after release.
- Discount and DLC count remain excluded because they reflect the current snapshot and can reveal post-release history.
- Price remains excluded pending a defensible research-design decision. If later used, it must be labeled current price and evaluated with a sensitivity analysis.
- Release date is eligible for temporal splitting and derived calendar features.
- Other store metadata remains conditional because the dataset is a current snapshot rather than a historical launch archive.

## Phase 3: research design

### Population and product scope

- The primary population is releases from 2010 through 2024. The lower boundary limits the most severe early-platform regime mismatch; 2025 and partial 2026 are excluded because post-release outcomes are immature.
- Only titles containing `Dedicated Server` are excluded as clear infrastructure (13 otherwise eligible records). Broader name/genre/tag non-game indicators are not reliable enough for primary exclusions and are retained as a sensitivity filter.
- Free-to-play games remain in scope. A paid-oriented sensitivity excludes the explicit `Free To Play` genre, not all current zero-price records.
- The flow from 114,172 raw records to 91,760 eligible records is saved in `reports/tables/analysis_population_flow.csv`.

### Target decision

- The primary target is an estimated-ownership lower bound of at least 100,000. The rule measures substantial reach, respects the coarse interval representation, and does not claim exact ownership or sales.
- `0 - 0` is a primary non-hit because its lower bound is below the threshold. An exclusion sensitivity handles the possibility that it means unknown rather than observed zero.
- Fixed ownership thresholds and training-only 90th-percentile review, CCU, ownership-midpoint, and commercial-proxy definitions were compared without final-test labels.
- A midpoint percentile is not primary because the large boundary tie makes the nominal top decile either 11.44% (`>=`) or 7.03% (`>`). The lower-bound rule is clearer and reproducible.
- Full definitions and rationale are in `docs/target_definition.md`; computed comparisons are in `reports/tables/hit_definition_analysis.csv` and `target_definition_agreement.csv`.

### Temporal validation and distribution shift

- Training is 2010–2022 (60,430 rows); validation is 2023 (13,286); final test is 2024 (18,044). Final-test target summaries are withheld until final evaluation.
- Four expanding-window folds ending in 2019–2022 support tuning within training. No random split may replace the primary temporal design.
- Primary hit prevalence declines from 11.44% across training to 4.72% in 2023 validation, with strong release-year variation. This is recorded as genuine distribution shift and probable outcome-maturity/platform-growth bias rather than concealed through validation-driven target changes.
- Phase 4/5 must preserve release year, report prevalence and calibration by cohort, and include a 2015-or-later training sensitivity. Learned preprocessing and category selection must remain inside training folds.

### Feature availability freeze

- Eighteen source columns are eligible for documented release-time derived features. Raw identifier-like values (title, URLs, email, screenshot URLs) are not passed through directly.
- Outcome, engagement, reception, current-price/promotion, DLC/achievement, and community-tag fields are excluded. The exact plan is in `reports/tables/predictive_feature_plan.csv`, mirrored in `reports/data_leakage_audit.csv`, and enforced by constants/tests in `src/config.py`.
- Categories, genres, descriptions, notes, and language metadata remain snapshot approximations: their historical launch values are not available. Results therefore remain predictive associations under an approximated forecasting design.

## Phase 4: data preparation

### Cleaning and split caches

- `scripts/prepare_data.py` streams the raw CSV once and leaves it unchanged. It fails on malformed row shape, invalid dates, invalid booleans, invalid age values, invalid ownership targets, or duplicate/blank eligible AppIDs instead of silently deleting those records.
- The cleaning flow reproduces the frozen population: 635 pre-2010 records, 21,764 post-2024 records, and 13 dedicated-server records are excluded, leaving 91,760.
- Train and validation are written to separate prepared caches with the fixed target. The 2024 cache is feature-only and does not contain or construct the target.
- No eligible row is removed because of list syntax. The Phase 2 flagged fallback is retained and its eligible-population usage is counted in `reports/tables/preparation_quality_summary.csv`.

### Deterministic features

- Raw title identity is discarded after deriving length, word count, punctuation count, and digit presence.
- Release date produces year, month, quarter, and cyclical month terms. The original date remains metadata for audit/splitting, not model input.
- Description, notes, language, category, genre, screenshot, contact, platform, developer, and publisher fields produce only the features recorded in `reports/tables/prepared_feature_manifest.csv`.
- Raw URLs, email addresses, screenshot URLs, and title identity are never exposed to the model. Description text is retained only for an optional bounded TF-IDF augmentation; the core feature set uses its length and word count.

### Training-fitted preprocessing

- `src/preprocessing.py` defines the scikit-learn `ColumnTransformer`. Numeric fields use training-fitted median imputation and scaling.
- Developer and publisher combinations use bounded one-hot encoding with training-only rare grouping (`min_frequency=50`, at most 101 categories per source). Commas remain unparsed because entity delimiters are ambiguous.
- Languages, categories, and genres use a custom multi-hot encoder selecting at most 50 values per source with training frequency of at least 50. Unseen later-period values are ignored, not used to expand the vocabulary.
- The optional description transformer uses training-fitted TF-IDF capped at 2,000 features; it is not part of the core preprocessor and must be evaluated as an explicit augmentation later.
- The validated core preprocessor was fitted on 60,430 training rows and produced 295 output features. Validation and final test were transform-only. The sparse-matrix densities are recorded in `reports/tables/preprocessing_validation_core.csv`.

### Leakage controls

- A programmatic guard permits only the frozen derived inputs and rejects the target, metadata, raw leakage sources, or unknown columns.
- Final-test target isolation is structural: `data/processed/final_test_features.csv` has no target column. It cannot be accidentally loaded by the preprocessing reader.
- The fitted preprocessor is saved to `data/interim/preprocessor_core.joblib`; its named output features are saved separately for inspection. No classifier or predictive model is trained in Phase 4.

## Phase 5: research-focused EDA

### Scope and method

- EDA reads only the training and 2023 validation caches. It does not open the final-test cache or reconstruct any 2024 outcome.
- The analysis is organized around five questions: temporal market/target change, high-volume genre differences, release-month seasonality, selected numeric metadata associations, and free-to-play/platform scope.
- Every group-rate table includes observation count, hit count, rate, and a 95% Wilson interval. Intervals represent binomial sampling uncertainty only; they do not cover ownership-estimate error, snapshot timing, selection bias, or multiple comparisons.
- Count-like numeric features use `log1p` before standardized mean differences. The raw group means remain in the machine-readable table. These descriptive differences are screening evidence, not model selection and not causal effects.
- Genre and category values are multi-label. Their groups overlap and must not be interpreted as mutually exclusive market shares. The genre figure selects the 12 labels with the largest training counts, not the largest hit rates.

### Main evidence carried into modeling

- Hit prevalence is 11.44% in training and 4.72% in 2023 validation. The release-year figure shows catalogue growth alongside the fixed-threshold prevalence decline, making temporal drift the dominant validity issue.
- Among selected numeric metadata, category count has the largest absolute training standardized difference (0.784), followed by supported-language count (0.748). These variables also differ in validation, but snapshot editing and omitted game scope can contribute.
- Explicit Free To Play releases have a 20.33% training hit rate (n=5,056) but only 2.85% validation hit rate (n=1,263), compared with 10.62% and 4.92% for other genres. This association reverses across periods and must not be presented as stable.
- Release-month differences are modest relative to the train-validation prevalence shift. Calendar features remain eligible, but there is no basis for strong causal or seasonal business claims.
- Mac/Linux-support groups show higher training hit rates than the near-universal Windows group, but groups overlap and support metadata may be edited after launch. Treat these as predictive associations only.

### Outputs

- Eight machine-readable evidence tables and a five-row figure manifest are stored as `reports/tables/eda_*.csv`.
- Five static 300-DPI figures are stored under `reports/figures/` and were visually checked for clipping and readability.
- `reports/eda_summary.md` records the central computed findings and interpretation constraints. It is an engineering record, not report prose.

## Phase 6: model development

### Temporal tuning protocol

- Five bounded candidates were evaluated: a prior-only dummy baseline, logistic regression with `C` equal to 0.1 or 1.0, and histogram gradient boosting with 15 or 31 maximum leaf nodes.
- Candidate comparison used the four frozen expanding-window folds with validation years 2019-2022. Each fold fitted a new preprocessor only on the older portion. Dense conversion for histogram boosting occurred only after leakage-safe preprocessing.
- Mean fold PR-AUC was the primary hyperparameter criterion. The winning logistic setting was `C=0.1`; the winning nonlinear setting used learning rate 0.05, 160 iterations, 31 maximum leaf nodes, minimum leaf size 30, and L2 regularization 1.
- The dummy, winning logistic, and winning nonlinear pipelines were then refitted on 2010-2022 and evaluated on 2023 validation. The 2024 cache was not opened.

### Model selection and validation evidence

- Histogram gradient boosting was selected. Its validation PR-AUC is 0.4117 versus 0.3536 for logistic regression and 0.0472 for the prior baseline.
- The nonlinear validation ROC-AUC is 0.8615 and Brier score is 0.0354. At the highest-ranked 10% of validation releases, precision is 0.2882, recall is 0.6108, and lift over prevalence is 6.11.
- The nonlinear PR-AUC improvement over logistic is 0.0581, exceeding the predeclared 0.005 parsimony margin. Added complexity is therefore retained for final evaluation rather than selected merely because it is available.
- At probability 0.50, the selected model has precision 0.5492, recall 0.2584, and F1 0.3514. A coarse validation sweep selects 0.25 as the F1 threshold, with precision 0.4215, recall 0.4450, and F1 0.4329. The threshold is frozen before test evaluation.
- Capacity-focused ranking uses tie-aware fractional allocation at the cutoff. This makes the constant prior baseline's expected lift exactly 1.0 instead of depending on arbitrary row order.

### Probability quality and interpretation

- Precision-recall, ROC, and quantile calibration plots are generated from 2023 validation only. The cohort prevalence shift remains a calibration risk despite useful ranking performance.
- Logistic coefficients are saved for all transformed features as conditional predictive associations. Odds ratios refer to one transformed unit and should not be treated as isolated or causal effects.
- Histogram boosting interpretation is deferred to model-agnostic importance in the held-out evaluation workflow. No feature was removed because its observed association was unfavorable.
- All three fitted family pipelines and the selected pipeline are stored under ignored `models/`. Fold-level results, aggregate tuning results, metrics, threshold sweep, calibration bins, coefficients, and the frozen selection decision are machine-readable under `reports/tables/`.

## Phase 7: one-time final temporal evaluation

### Evaluation lock and execution

- Before reading or constructing any 2024 outcome, the workflow wrote `reports/final_test_evaluation_lock.json`. It records SHA-256 hashes of the raw CSV, target-free 2024 feature cache, Phase 6 selection record, and all four frozen pipeline artifacts.
- The lock fixes the 31-leaf histogram gradient boosting pipeline, the ownership-lower-bound target, the 2024 cohort, PR-AUC as the primary metric, and the validation-selected 0.25 threshold. A rerun fails if a frozen input has changed.
- The raw CSV was then streamed to construct labels only for the 18,044 AppIDs already present in the target-free final cache. Exact AppID equality and uniqueness were asserted before evaluation.
- The 2024 cohort contains 628 hits (3.48%), below the 2023 validation prevalence of 4.72%. All dummy, logistic, and nonlinear results were retained without post-test selection or retuning.

### Held-out performance and uncertainty

- The selected histogram model achieved PR-AUC 0.3261 (500-replicate percentile bootstrap 95% interval 0.2885–0.3669), ROC-AUC 0.8487, and Brier score 0.0291. Logistic regression achieved PR-AUC 0.2703, ROC-AUC 0.8086, and Brier score 0.0316; the prevalence-only baseline PR-AUC is 0.0348.
- At 10% review capacity, the selected model identified an expected 364 of 628 hits: precision 0.2017, recall 0.5796, and lift 5.79. Tie-aware fractional allocation remains the ranking convention.
- At the frozen 0.25 threshold, the confusion counts are 16,870 true negatives, 546 false positives, 346 false negatives, and 282 true positives. Precision is 0.3406, recall 0.4490, and F1 is 0.3874. The threshold was not optimized on 2024.
- Selected-model PR-AUC fell by 0.0856 from 2023 validation, while ROC-AUC fell by 0.0129 and top-decile lift by 0.31. The lower prevalence and temporal shift therefore remain material even though the nonlinear model continues to outperform the frozen comparators.

### Interpretation

- Three-repeat model-agnostic permutation importance uses test PR-AUC only after all predictive evaluation is frozen. The largest observed decreases are for category metadata, supported-language count, genre metadata, and supported-language values.
- Importance is a property of the fitted model and held-out sample, can be shared across correlated fields, and is not evidence of causality. The snapshot-at-launch approximation and estimated-ownership uncertainty remain unresolved design limitations.
- Phase 8 may run prespecified robustness analyses, but those analyses must remain secondary and may not replace, recalibrate, or retune this primary held-out result.

## Phase 8: robustness analysis

### Fixed analysis protocol

- Every variant uses the Phase 6-selected 31-leaf histogram gradient boosting architecture and the same approved feature pipeline. No Phase 8 hyperparameter, feature, calibration, or decision-threshold search is performed.
- The locked Phase 7 pipeline supplies the primary-reference rows. Non-primary targets and population variants refit the fixed architecture on 2010-2022 data only, except the explicitly labeled 2015-2022 training-window analysis.
- Phase 3 target thresholds and subset rules are reused directly. Before execution, the Phase 7 raw-data, feature-cache, selection-record, and model hashes are revalidated.

### Target and outcome sensitivity

- On 2024, ownership-threshold PR-AUC is 0.3953 at a 20,000 lower bound, 0.3574 at 50,000, 0.3261 at the primary 100,000 boundary, and 0.2898 at 200,000. Corresponding prevalence is 12.24%, 5.95%, 3.48%, and 1.83%, so raw PR-AUC values are not directly interchangeable.
- The rarer ownership targets have lower PR-AUC but higher ROC-AUC and lift: at 200,000, ROC-AUC is 0.8911 and top-decile lift is 6.88. This illustrates why both prevalence-sensitive and prevalence-insensitive ranking measures are retained.
- Training-derived alternative outcomes produce 2024 PR-AUC of 0.4472 for high review volume and 0.5077 for high Peak CCU. The estimated gross-revenue-proxy target produces 0.3587; it remains a current-price-times-ownership-midpoint proxy, not actual revenue.

### Population and time sensitivity

- Primary 2024 PR-AUC/lift are 0.3261/5.79. Excluding `0 - 0` ownership records yields 0.3480/5.67; excluding all broad possible-non-game flags yields 0.3316/5.88; and excluding explicit Free To Play genres yields 0.3433/5.82.
- Fitting on 2015-2022 only gives 2024 PR-AUC 0.3292 and lift 5.91. The small change suggests the final ranking result is not driven solely by the earliest training years, but it does not eliminate snapshot or maturity bias.
- The close population-variant results support ranking stability within these prespecified scopes. They do not validate the broad product flag as truth, and the ownership-unknown filter is not deployable before the outcome is observed.

### Random-versus-temporal diagnostic

- The temporal 2023 validation has PR-AUC 0.4117 at 4.72% prevalence, prevalence-adjusted PR-AUC skill 0.3826, and ROC-AUC 0.8615.
- A same-size stratified random holdout from pooled 2010-2023 data has PR-AUC 0.6241 at 10.23% prevalence, adjusted skill 0.5813, and ROC-AUC 0.8966. Its top-decile lift is 5.67 versus 6.11 temporally.
- Random splitting mixes release eras and changes prevalence. Its more favorable discrimination/skill estimate demonstrates why it remains a secondary diagnostic and cannot replace the release-ordered design.

## Phase 9: reproducibility consolidation

- `requirements.txt` contains exact versions for the complete open-source runtime. Phase 9 records each expected and installed version, the Python runtime, random state, raw-file size/hash, and requirements hash in `reports/tables/reproducibility_environment.csv`.
- `scripts/run_pipeline.py` provides ordered Phase 2-9 execution for a clean workspace. It stops before Phase 7 by default, requires `--include-final-evaluation` for any run reaching the final-outcome boundary, and refuses to overwrite existing locked Phase 4/6 artifacts in the completed workspace.
- `scripts/run_validations.py` runs all unit tests, Phase 2-9 validators, and dependency consistency checks through the active interpreter.
- `reports/tables/reproducibility_commands.csv` records every generator, validator, execution order, and methodological boundary. `project_artifact_manifest.csv` hashes all generated report artifacts and records CSV row counts plus PNG dimensions/DPI.
- `reports/technical_summary.md` consolidates the engineering outcome and points to detailed evidence rather than duplicating every phase report. It remains explicitly outside the student's submission prose.
- Phase 9 changes no analytical model, target, feature, threshold, split, or reported result. It packages and verifies the already-completed workflow.
