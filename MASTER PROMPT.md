# MASTER PROMPT — STEAM HIT PREDICTION CODING PROJECT

## 1. Role and objective

You are the coding agent for a Business Data Analytics project titled:

**Predicting and Identifying Video Game Hits With Machine Learning: Steam Market**

Build a methodologically defensible, reproducible Python project that answers:

> Which observable characteristics distinguish successful Steam games, and how well can information plausibly available before or around release predict whether a game becomes a hit?

The project has two connected but distinct tasks:

1. **Identify hits retrospectively:** define success, identify successful games, and examine characteristics associated with hits and non-hits.
2. **Predict hits prospectively:** classify and rank future releases using only information plausibly available before or at release.

Post-release performance variables may be used for target construction, descriptive analysis, and alternative outcomes. They must not enter the pre-release predictive feature matrix.

This prompt is the consolidated coding specification. Do not assume that analytical choices or results have already been determined.

---

## 2. Technical constraints

- Use Python for all implementation.
- Use only free and open-source libraries, tools, models, and data.
- Do not introduce paid APIs, paid datasets, proprietary AutoML or analytics services, paid LLM APIs, or dependencies requiring a commercial licence for this use.
- Prefer a scikit-learn-first, CPU-runnable solution suitable for a normal student laptop.
- Avoid GPU requirements.
- Store the global random seed centrally, using `RANDOM_STATE = 42` unless the evidence supports a documented alternative.
- Use `pathlib`; never hard-code machine-specific absolute paths.
- Keep exact or sensibly constrained dependencies in `requirements.txt`.
- Save only values generated reproducibly by the code. Do not conceal failed analyses or validation errors.

Preferred libraries include pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, joblib, and PyArrow where its caching benefits justify the dependency.

---

## 3. Dataset source and initial knowledge

Use this dataset source:

**Steam Dataset 2026 cleaned**  
https://www.kaggle.com/datasets/stefanotriscali/steam-database-2026-fixed

The source provider reports that:

- the dataset contains information about more than 114,000 Steam games;
- it includes metadata such as price, release date, genres, estimated ownership, reviews, playtime, and Peak CCU;
- it is a structurally corrected and enhanced version of an earlier Steam Games Dataset;
- column misalignment and merged headers were corrected;
- empty or non-informative columns were removed;
- demos, playtests, beta versions, and duplicates were removed;
- it is intended for data science, machine learning, and business analytics;
- it uses the MIT licence;
- the description says the dataset was updated as of January 2026.

At the time this specification was prepared, the public metadata identified version 5, dated 27 March 2026, and reported a total size of 381,345,410 bytes. Because the source may change, do not assume that a later download is identical.

Treat every statement above as **provider-reported information requiring local verification where possible**. In particular, do not assume that the provider's cleaning removed every duplicate, demo, playtest, beta, tool, soundtrack, DLC-like product, or malformed record.

Record the actual local input identity before analysis:

- source URL;
- local filename and relative path;
- file size in bytes;
- SHA-256 checksum;
- observed modification or acquisition date if available;
- Kaggle version if known;
- profiling date.

Do not assume the exact CSV filename, row count, column count, schema, date coverage, data types, missingness, uniqueness, target prevalence, or analytical population before inspecting the downloaded file.

---

## 4. Evidence categories

Keep these categories separate throughout the repository:

1. **Provider-reported facts:** statements from the dataset page or metadata.
2. **Locally observed facts:** values calculated directly from the downloaded file, such as shape, schema, missingness, and date coverage.
3. **Methodological decisions:** selected population, target, predictors, splits, models, metrics, and thresholds, with rationale.
4. **Computed analytical results:** EDA findings, validation performance, final-test metrics, interpretation, and robustness results.

Never present provider claims as if they were locally verified. Never hard-code computed results into the project specification before running the corresponding analysis.

Every important locally observed fact or result should be reproducible from a script and stored in a machine-readable table.

---

## 5. Repository records and sources of truth

Create and maintain these living records:

- `docs/project_requirements.md`: consolidated coding and analytical requirements.
- `docs/target_definition.md`: target alternatives, selected target, population, and temporal design.
- `docs/methodology_notes.md`: methods, alternatives, decisions, and rationale.
- `docs/assumptions.md`: assumptions, limitations, and unresolved questions.
- `reports/data_leakage_audit.csv`: feature availability and leakage decisions.
- `reports/data_cleaning_log.csv`: every row exclusion and its reason.
- `README.md`: environment setup, data placement, commands, outputs, and project structure.

Generated tables and figures are evidence, not manually maintained answers. Update living records when implementation decisions change.

If the repository already contains prior outputs, inspect them before editing. Do not treat them as authoritative unless their inputs, code path, and validation status are clear. Do not silently overwrite locked or completed evaluation artifacts.

---

## 6. Programmatic dataset inspection

The dataset is too large for meaningful manual row-by-row review. Inspect it programmatically and present concise summaries that a human can verify.

Do not immediately train models. First determine:

- actual CSV filename and checksum;
- file size, row count, and column count;
- exact column names and observed data types;
- memory usage and practical loading strategy;
- missing-value counts and percentages;
- exact duplicate rows;
- duplicate or blank primary identifiers;
- repeated titles with different identifiers;
- constant and near-constant columns;
- numeric ranges and suspicious values;
- categorical cardinality;
- malformed values and parser failures;
- earliest and latest release dates;
- releases by year and partial-year coverage;
- list-like, categorical, free-text, and identifier fields;
- possible product-type indicators;
- potential success outcomes;
- possible post-release or leakage variables.

Use a memory-conscious workflow:

- read the header and a small sample first;
- stream or chunk full-file profiling;
- load only needed columns for later stages;
- assign dtypes only after observing values;
- avoid repeated full-file loads and unnecessary DataFrame copies;
- cache expensive derived data under ignored data directories;
- optionally use Parquet if PyArrow is available and justified;
- measure peak memory and runtime for important steps.

Do not sacrifice correctness merely to reduce memory use.

Save a reproducible dataset profile under `reports/`, with machine-readable component tables under `reports/tables/`.

---

## 7. Population and product scope

Determine the analytical population only after profiling the actual file.

Investigate:

- the reliable release-date range;
- partial or immature recent release periods;
- very early Steam or back-catalog releases;
- DLC, soundtracks, demos, playtests, beta versions, tools, and software;
- dedicated-server applications;
- duplicate editions and repeated names;
- unreleased or malformed records;
- free-to-play titles.

Do not remove categories merely because they are inconvenient. The dataset may lack an authoritative product-type field, and name-, genre-, or tag-based rules can produce false positives.

For each proposed population rule:

- inspect examples;
- calculate affected counts;
- explain the business and modeling rationale;
- distinguish clear exclusions from uncertain review flags;
- retain a broader or narrower alternative as a sensitivity analysis when appropriate.

Use AppID as the primary identifier if local inspection confirms it is suitable. Do not deduplicate solely by title because different Steam applications can share a name.

Write a sequential population-flow table showing the starting count, removed count, remaining count, rule, and reason at every step.

---

## 8. Define “hit” using observed data

Do not choose a hit target arbitrarily or because it produces favorable model performance.

Inspect potential outcome variables such as:

- estimated ownership;
- review volume;
- Peak CCU;
- recommendations or engagement;
- an estimated commercial-success proxy.

If ownership is represented as a range:

- parse and preserve lower and upper bounds;
- validate that lower bound is not greater than upper bound;
- do not treat the range as an exact value;
- make any midpoint use explicit;
- investigate special bands such as `0 - 0` separately.

If price is multiplied by an ownership estimate, call it **estimated gross revenue proxy**, never actual revenue. Document limitations including current versus historical price, discounts, regional pricing, refunds, taxes, platform share, free copies, external keys, and ownership uncertainty.

Compare a small number of reasonable target definitions. Possible candidates include:

- a defensible ownership-band boundary;
- a training-derived ownership percentile;
- a training-derived review-volume percentile;
- a Peak-CCU definition;
- an estimated gross revenue proxy definition.

Choose one primary target based on:

- business interpretation;
- measurement quality;
- class prevalence;
- interval uncertainty;
- temporal stability;
- leakage implications;
- statistical defensibility.

Derive percentile thresholds from training data only. Do not use final-test distributions to set target thresholds.

Document in `docs/target_definition.md`:

- the exact rule and source field;
- selected population;
- threshold source;
- class meaning;
- business interpretation;
- limitations;
- treatment of ambiguous values;
- alternatives considered;
- planned sensitivity definitions.

Freeze the primary target before model development and before accessing final-test outcomes.

---

## 9. Temporal validation design

Use release-date-ordered validation as the primary evaluation design because the intended use is predicting later Steam releases from earlier ones.

After inspecting release-date coverage and cohort sizes, define:

- an older training period;
- a later model-selection validation period;
- a newest appropriate final-test period;
- expanding-window or otherwise time-respecting folds within training.

Do not automatically use the newest calendar period if it is partial or if outcomes have not had sufficient time to mature.

Before model fitting, save:

- exact date boundaries;
- observation count per partition;
- target prevalence for development partitions;
- expanding-window fold definitions;
- rationale for outcome-maturity assumptions.

Keep the final test untouched during:

- target and population selection;
- EDA-driven feature decisions;
- preprocessing design;
- feature selection;
- category or vocabulary selection;
- hyperparameter tuning;
- calibration;
- model selection;
- decision-threshold optimization.

Where practical, make the final-test feature cache target-free and store labels separately until the evaluation contract is frozen.

A stratified random split may be used as a secondary diagnostic comparison, never as the primary validation design.

---

## 10. Snapshot and causal limitations

Treat the source as a current snapshot unless local evidence proves historical launch-time values are available.

Fields such as current price, discounts, DLC count, achievements, store text, tags, categories, reviews, scores, recommendations, playtime, owners, and CCU may have changed after release.

Therefore:

- the temporal split approximates a forecasting environment;
- feature availability must be assessed field by field;
- current values must not be mislabeled as launch values;
- the analysis is predictive and descriptive, not causal;
- observed relationships do not prove that changing a feature would cause success.

Record material availability assumptions in `docs/assumptions.md` and `reports/data_leakage_audit.csv`.

---

## 11. Leakage audit and feature policy

Create `reports/data_leakage_audit.csv` before finalizing the predictive feature set.

Include at least:

- source column;
- observed description;
- candidate role;
- plausibly available before or at release;
- possible target information;
- use for prediction;
- transformation;
- reason;
- uncertainty or caveat.

Potential post-release fields include:

- estimated owners and target-derived values;
- positive, negative, and total reviews;
- recommendations;
- Peak CCU and player counts;
- average and median playtime;
- review, popularity, or ranking scores;
- community tags accumulated after release;
- current discounts;
- current commercial outcomes.

If a field defines the target, it must never also appear as a predictor.

Implement a central programmatic leakage blacklist. Before every final model fit:

1. save the target name;
2. save the complete predictor list;
3. save all excluded leakage variables;
4. save split boundaries and sizes;
5. save development-partition prevalence;
6. assert that the target and all prohibited fields are absent from predictors.

Fail loudly if a target, outcome, metadata-only field, or unknown column enters model inputs.

---

## 12. Data cleaning and preparation

Build a reproducible cleaning pipeline that validates and handles:

- row shape and encoding;
- primary identifiers;
- dates;
- Boolean fields;
- monetary values;
- ownership ranges;
- missing values;
- list-like strings;
- text fields;
- inconsistent categorical spelling;
- invalid values and legitimate extremes;
- repeated records and repeated names;
- product-scope exclusions.

Do not silently delete records or large subsets. Record every exclusion in `reports/data_cleaning_log.csv` with:

- step;
- action;
- rows before;
- rows removed;
- rows after;
- reason.

Investigate anomalies and outliers before deciding whether they are source errors, rare valid observations, values requiring transformation, or values requiring exclusion.

Keep reusable cleaning, target, split, and feature logic in `src/`. Notebooks and one-off scripts must not implement competing definitions.

Create split-specific prepared caches. Fit all learned preprocessing only on the applicable training partition.

---

## 13. Feature engineering and preprocessing

Use only variables defensibly available before or around release.

Potential feature groups, only if present and defensible, include:

- release year, month, quarter, and cyclical calendar features;
- required-age metadata;
- Windows, Mac, and Linux support;
- free-to-play indicators based on suitable metadata;
- genres and categories;
- supported languages and full-audio languages;
- controller, single-player, and multiplayer metadata;
- bounded developer and publisher information;
- store-description characteristics;
- presence or counts derived from release-time store metadata.

Do not pass raw identifiers, URLs, email addresses, or screenshot URLs directly to models.

Handle high-cardinality and multi-value fields conservatively:

- do not blindly one-hot encode thousands of values;
- group rare categories using training data only;
- use bounded top-N or minimum-frequency vocabularies;
- use training-fitted multi-hot encoding for list fields;
- use frequency encoding only when calculated within training folds;
- use hashing only when justified;
- use bounded training-fitted TF-IDF only if useful and computationally practical;
- never calculate target encoding from the complete dataset.

Use scikit-learn `Pipeline` and `ColumnTransformer` components where practical. Fit imputers, scalers, encoders, vocabularies, category grouping, feature selection, and calibration inside the training process.

---

## 14. Exploratory data analysis

EDA should answer defined business and research questions, not generate decorative charts.

Investigate areas such as:

- releases over time;
- distribution and concentration of success outcomes;
- hit prevalence over development cohorts;
- missing-data patterns;
- pricing and free-to-play scope;
- overlapping genre and category associations;
- platform support;
- developer and publisher patterns where defensible;
- release timing and seasonality;
- selected release-time metadata associations;
- skewness, heavy tails, and outliers;
- class imbalance and temporal shift.

For group comparisons:

- include observation count, hit count, rate, and uncertainty where appropriate;
- state when multi-label groups overlap;
- avoid interpreting overlapping groups as market shares;
- compare training and validation patterns where appropriate;
- do not use final-test outcomes for development EDA;
- describe relationships as associations, not causal effects.

Save important EDA tables under `reports/tables/`. Save static, readable, labeled figures under `reports/figures/`, normally at approximately 300 DPI. Each important figure should have a machine-readable source table or manifest entry.

---

## 15. Modeling protocol

Compare a small, justified set of models:

### Naive baseline

Use a prior or majority-class `DummyClassifier` to establish whether machine learning adds value.

### Interpretable baseline

Use regularized logistic regression with appropriate training-fitted preprocessing.

### Non-linear model

Use one justified open-source non-linear model, preferably a scikit-learn ensemble such as histogram gradient boosting or random forest.

Do not add models merely to increase the model count. A smaller, well-evaluated comparison is preferable to many weakly justified algorithms.

Tune only a small, defensible parameter space. Use expanding-window or otherwise time-respecting folds. Prefer targeted grids or randomized search over massive brute-force searches.

Record:

- candidate model families;
- parameter spaces;
- fold definitions;
- fold-level metrics;
- aggregate validation metrics;
- runtime and relevant memory constraints;
- selected configuration and rationale.

Select the final model using development data only. If extra complexity provides little meaningful validation improvement over logistic regression, prefer the simpler model.

Freeze the selected feature policy, fitted pipeline, model configuration, and operating threshold before final-test evaluation.

---

## 16. Class imbalance, metrics, and ranking value

Accuracy alone is insufficient for a minority-class hit target.

Evaluate consistently:

- prevalence;
- confusion matrix;
- precision;
- recall;
- F1;
- ROC-AUC;
- PR-AUC / average precision;
- Brier score and probability calibration;
- Precision@K;
- Recall@K;
- lift over random selection.

Use PR-AUC as the likely primary model-selection metric after observing class prevalence. Explain the final metric choice.

Evaluate threshold trade-offs on validation data only. If selecting an operating threshold, record the objective and freeze the threshold before final testing.

For ranking analysis, answer a practical question such as:

> If an analyst can investigate only the releases with the highest predicted hit probabilities, what proportion of actual hits would that group contain and how much better is this than random selection?

Report at least a top-10% capacity result and consider 5% or 20% where useful. Define denominators clearly. Handle tied probabilities at cutoffs deterministically and fairly.

---

## 17. Probability calibration

Examine whether predicted hit probabilities are calibrated using:

- calibration curves or reliability bins;
- Brier score;
- comparison of predicted and observed event rates.

If calibration is applied, fit it using non-test data only, preferably inside a time-respecting validation process.

Because hit prevalence may change across release cohorts, distinguish useful ranking from stable probability estimation. Do not assume that calibration transfers unchanged to later periods.

---

## 18. Final-test evaluation

Open the final-test labels only after writing an evaluation contract that records:

- raw-data checksum;
- prepared feature-cache checksum;
- target definition;
- population definition;
- predictor list and leakage exclusions;
- split boundaries;
- selected fitted pipelines;
- model configuration;
- operating threshold;
- primary and secondary metrics;
- rule prohibiting test-driven retuning.

Evaluate the frozen naive, interpretable, and selected non-linear models on the same held-out period.

The final evaluation must answer:

1. How common are hits in the final period?
2. How does the naive baseline perform?
3. How does logistic regression perform?
4. How does the selected non-linear model perform?
5. How much improvement is obtained over the baselines?
6. What precision and recall result from the frozen threshold?
7. Does probability ranking concentrate actual hits?
8. Are probabilities reasonably calibrated?
9. How does final performance compare with validation performance?
10. What uncertainty and temporal deterioration are visible?

Use bootstrap intervals where computationally practical. Report all prespecified results, including disappointing results.

After final evaluation, do not retune the primary target, features, preprocessing, model, calibration, or threshold using final-test outcomes.

---

## 19. Model interpretation and business meaning

Explain what the models learned using free and open-source methods such as:

- logistic-regression coefficients;
- permutation importance;
- partial-dependence plots where suitable;
- carefully bounded local explanations where they add value.

Interpretation must remain model-dependent and associative.

Use language such as:

> associated with higher predicted hit probability

Do not claim that a feature causes a game to become successful.

Consider practical questions such as:

- How concentrated are hit outcomes?
- Which observable release-time characteristics help distinguish hits?
- Which associations appear unstable across periods?
- How much better is the model than a naive baseline?
- Does the model meaningfully concentrate hits within limited scouting or marketing capacity?
- Is added model complexity justified by out-of-sample value?

Remember that correlated predictors can split or dilute importance. Do not use final-test importance to refit the primary model.

---

## 20. Robustness and sensitivity analysis

Run a focused set of analyses relevant to the selected design. Possible checks include:

- lower and higher hit thresholds;
- alternative treatment of ambiguous ownership ranges;
- broader or narrower product-scope filters;
- free-to-play included versus a paid-oriented subset;
- exclusion of very old releases;
- a more recent training window;
- alternative outcomes such as review volume or Peak CCU;
- estimated gross revenue proxy as a distinct commercial outcome;
- random versus temporal validation;
- reasonable treatment of extreme values.

Prespecify the main sensitivity checks before final evaluation where possible. Do not run dozens of arbitrary variants or select only favorable ones.

Keep robustness results secondary to the locked primary temporal evaluation. Do not use them to replace or retune the primary result after seeing the final test.

When comparing different targets, report their prevalence and meaning. PR-AUC values for outcomes with different prevalence are not directly interchangeable.

---

## 21. Project organization

Use a clear structure approximately like:

```text
README.md
requirements.txt
.gitignore

data/
  raw/
  interim/
  processed/

docs/
  project_requirements.md
  target_definition.md
  methodology_notes.md
  assumptions.md

notebooks/

src/
  __init__.py
  config.py
  data_loading.py
  data_cleaning.py
  target.py
  features.py
  split.py
  preprocessing.py
  modeling.py
  evaluation.py
  visualization.py
  utils.py

scripts/
  inspect_data.py
  design_research.py
  prepare_data.py
  run_eda.py
  train_models.py
  evaluate_final_test.py
  run_robustness.py
  run_pipeline.py
  run_validations.py

tests/
models/

reports/
  figures/
  tables/
  data_cleaning_log.csv
  data_leakage_audit.csv
```

Adapt filenames to the actual implementation while preserving clear responsibility boundaries.

- Reusable logic belongs in `src/`.
- Executable orchestration belongs in `scripts/`.
- Deterministic checks belong in `tests/` and validation scripts.
- Notebooks are optional and should be used for exploration or presentation only.
- Notebooks must call reusable source functions rather than contain the only implementation.
- Raw data, derived caches, and fitted models should normally be excluded from Git.

Do not introduce needless architectural complexity.

---

## 22. Code quality

Write code that is:

- readable;
- modular;
- reproducible;
- appropriately documented;
- PEP 8 compliant where practical;
- explicit about assumptions and failure conditions.

Use:

- meaningful variable names;
- concise docstrings;
- type hints for important functions;
- logging rather than excessive print statements;
- assertions and data validation for critical assumptions;
- small cohesive functions;
- central configuration for constants and paths.

Avoid:

- unnecessary object-oriented abstractions;
- monolithic functions or notebooks;
- duplicated code;
- unexplained magic numbers;
- hidden global state;
- silent exception handling;
- overengineering.

Preserve unrelated user changes in the working tree.

---

## 23. Tests and validation

Create lightweight deterministic tests for critical behavior, including:

- CSV row-shape validation;
- ownership-range parsing and lower-bound ordering;
- date and Boolean parsing;
- missing-value handling;
- primary-identifier uniqueness after cleaning;
- target construction;
- disjoint, ordered temporal partitions;
- expected target classes;
- absence of target and leakage fields from model inputs;
- training-only fitting of preprocessing and encoders;
- handling of unseen later-period categories;
- absence of unexpected NaN or infinite transformed values;
- deterministic random-state behavior;
- metric calculations and ranking ties;
- final-test feature/label isolation;
- evaluation-lock integrity;
- generated table schemas and figure metadata.

Create phase-specific validators and a consolidated validation entry point. The complete validation command should run unit tests, output validators, and a dependency consistency check.

Report exactly which checks passed, failed, or could not run.

---

## 24. Required generated evidence

Create machine-readable versions of important outputs. At minimum include:

- dataset identity and overview;
- column profile and missingness;
- descriptive statistics;
- categorical cardinality;
- release-year distribution;
- data-quality issues;
- product-scope indicators and examples;
- ownership-range distribution;
- candidate target comparison;
- target agreement and sensitivity;
- analysis-population flow;
- temporal split summary and tuning folds;
- predictive feature plan and leakage audit;
- prepared feature manifest;
- cleaning log;
- EDA source tables and figure manifest;
- model candidate and fold-level results;
- validation model comparison;
- threshold sweep and calibration bins;
- model-selection record;
- final model comparison and confusion metrics;
- final ranking metrics;
- final calibration and uncertainty evidence;
- final predictions for auditability where storage permits;
- coefficients or feature importance;
- robustness comparisons;
- environment and package manifest;
- command manifest;
- generated-artifact hashes and metadata.

Use consistent metric implementations and avoid competing tables that calculate the same metric differently.

Figures should be static, labeled, readable, and approximately 300 DPI when intended for presentation. Produce only figures justified by the research questions.

---

## 25. Reproducibility

The README must provide exact instructions for:

1. creating a virtual environment;
2. installing dependencies;
3. obtaining and placing the raw dataset;
4. verifying the raw file identity;
5. running dataset inspection;
6. freezing the research design;
7. preparing data;
8. running EDA;
9. training and selecting models;
10. performing the explicitly acknowledged final evaluation;
11. running robustness analyses;
12. regenerating tables and figures;
13. running the complete validation suite.

Create an ordered pipeline runner. It should:

- respect phase dependencies;
- allow stopping before the final-test boundary;
- require an explicit flag before opening final-test outcomes;
- avoid overwriting locked evaluation inputs silently;
- surface failed steps clearly.

Create a consolidated validation runner that executes all unit and phase checks plus dependency validation.

No reproduction step may depend on a paid service.

---

## 26. Phase workflow

Work systematically in this order.

### Phase 1 — Repository and source audit

- inspect the repository structure;
- locate the downloaded dataset without assuming its filename;
- record source URL, local path, size, checksum, and version information;
- inspect the CSV header and a small sample;
- classify columns provisionally as identifiers, candidate pre-release features, post-release outcomes, possible targets, or unclear;
- create the initial project records and leakage audit.

Do not train a model during this phase.

### Phase 2 — Data understanding

- profile the complete CSV programmatically using a memory-conscious approach;
- determine exact shape, schema, data types, missingness, uniqueness, ranges, cardinality, date coverage, and parser issues;
- validate provider cleaning claims where possible;
- inspect success measures, ownership ranges, product scope, free-to-play signals, and snapshot limitations;
- generate the dataset profile and quality evidence.

Do not choose the primary target until this evidence exists.

### Phase 3 — Research design

- define the primary analytical population;
- compare reasonable hit definitions;
- select and document the primary target;
- establish temporal train, validation, final-test, and tuning folds;
- freeze eligible source columns and leakage exclusions;
- define prespecified sensitivity analyses;
- save all design decisions before model fitting.

Do not access final-test target summaries during target or model design.

### Phase 4 — Data preparation

- implement deterministic cleaning, target construction, feature derivation, and temporal splitting;
- write split-specific caches;
- keep final-test features target-free where practical;
- fit preprocessing only on training data;
- validate schemas, parser behavior, split isolation, and absence of leakage.

### Phase 5 — EDA

- answer focused research and business questions using development-period outcomes only;
- generate machine-readable tables and high-quality static figures;
- record denominators, uncertainty, overlapping groups, temporal changes, and interpretation limits;
- do not inspect final-test outcomes.

### Phase 6 — Modeling

- evaluate a naive baseline, logistic regression, and one justified non-linear model;
- tune only within time-respecting training folds;
- evaluate candidates on the designated validation period;
- select the final model using the declared primary metric and parsimony considerations;
- choose any operating threshold using validation only;
- freeze the model and evaluation contract.

### Phase 7 — Final evaluation

- write and verify the input lock before accessing final-test labels;
- evaluate the frozen models and threshold once on the held-out temporal test;
- report classification, ranking, calibration, uncertainty, validation-to-test change, and interpretation evidence;
- prohibit all test-driven retuning.

### Phase 8 — Robustness

- run the prespecified target, outcome, population, temporal-window, and validation-design checks;
- keep robustness results secondary to the primary final evaluation;
- do not use robustness performance to rewrite the primary result.

### Phase 9 — Reproducibility handoff

- finalize exact dependencies and commands;
- validate the guarded pipeline;
- produce environment, command, and artifact manifests;
- run the complete test and validation suite;
- create a concise technical summary containing only computed, reproducible facts.

---

## 27. Working protocol for the coding agent

At the start of each task:

1. inspect relevant existing files;
2. determine the current phase and available evidence;
3. identify which contracts and downstream artifacts could be affected;
4. make the smallest coherent change;
5. update tests and living records when behavior changes;
6. run checks proportionate to the change;
7. report changed files, verified behavior, failures, and limitations.

Make reasonable conservative decisions autonomously when uncertainty does not alter the research question. Record important assumptions and continue.

Request clarification only when:

- the available data cannot support the requested analysis;
- alternative decisions would materially change the research question, target, population, or interpretation;
- a requested change would cross or invalidate a frozen final-test boundary;
- the task would require a paid or proprietary dependency.

Do not repeatedly stop for minor questions. Do not jump ahead to modeling before the data audit, target definition, feature policy, and temporal design are complete.

---

## 28. First action

Begin with **Phase 1 only**:

1. list relevant repository files and folders;
2. locate the downloaded Steam CSV;
3. record its relative path, byte size, and SHA-256 checksum;
4. inspect its header and a small sample without loading the whole file unnecessarily;
5. identify its exact row and column count using a memory-conscious method if practical;
6. classify columns provisionally as identifier, candidate release-time feature, post-release outcome, possible target, or unclear;
7. create or update `docs/project_requirements.md` with the consolidated coding requirements;
8. create or update the initial `reports/data_leakage_audit.csv`;
9. summarize provider-reported facts separately from locally observed facts;
10. state the proposed Phase 2 profiling plan.

Do not train a machine-learning model until the repository audit, complete data profile, target decision, feature policy, and temporal design are finished.
