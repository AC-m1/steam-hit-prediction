# Phase 2 data profile summary

This is an engineering audit record, not text for direct inclusion in the submitted report.

## Dataset scope

- Raw file size: 363.7 MiB.
- Parsed shape: 114,172 rows and 38 columns.
- Release-date coverage: 1997-06-30 to 2026-01-05.
- Exact duplicate rows: 0.
- Duplicate Steam AppID rows: 0.
- Peak Python allocation measured during the streaming profile: 56.6 MiB.

## Highest missingness

| Column | Missing rows | Missing percent |
|---|---:|---:|
| Metacritic url | 109,980 | 96.33% |
| Reviews | 102,143 | 89.46% |
| Notes | 91,752 | 80.36% |
| Website | 64,681 | 56.65% |
| Support url | 60,198 | 52.73% |
| Tags | 31,003 | 27.15% |

## Target-relevant observations

- Ownership is interval-coded. The `0 - 20000` range contains 75,283 rows (65.94%).
- The separate `0 - 0` range contains 13,409 rows (11.74%) and needs explicit interpretation before target construction.
- Review counts, peak CCU, recommendations, scores, and playtime are post-release snapshot outcomes. They are target/EDA candidates, not pre-release predictors.
- The current price field is not documented as launch price. Any price-based commercial measure is only an estimated gross revenue proxy and requires strong limitations.

## Product-scope screening

The CSV has no explicit product-type field. Conservative name/genre/tag rules flag 2,712 rows (2.38%) with at least one possible demo, soundtrack, playtest, DLC, server, artbook, software, or tool indicator. These rules overlap and can produce false positives. Phase 3 must inspect examples before defining exclusions.

## Phase boundary

No target threshold, temporal split, cleaning exclusion, or model was selected in Phase 2. Those decisions belong to Phase 3 after the target candidates and product-scope flags are reviewed.
