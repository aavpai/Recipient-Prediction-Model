# 2026 Q4 Unified Attendance Forecast Check

## Purpose

This is a limited chronological evaluation of the unified attendance components using the updated Guest Visit export through 2026-12-08. It is not a new independent holdout for all model-development decisions, because earlier 2026 outcomes have already informed feature development.

## Method

- Model A (returning recipients): the existing pretrained gradient-boosting artifact, frozen at its training cutoff of 2026-09-26. Recipient history/features were advanced with observed drives as each new drive arrived.
- Model B (first-observed recipients): the Ridge count model (alpha=20), selected using 2025 chronological validation and evaluated on 2026; refit before each test drive using only earlier drive-level first-observed counts.
- Model B benchmark: prior-year same-month/same-position count where available; otherwise the trailing mean of up to six previous drives with the same position. This benchmark also uses only information available before the forecast drive.
- Total forecast: Model A expected returning households plus Model B expected first-observed households.
- Actual total reconciliation: returning plus first-observed actuals equaled the observed unique Guest ID count for every test drive.
- “First-observed” means first appearance in the available export on a core distribution date, not necessarily first-ever attendance at Seva.

## Drive-level results

| Drive | Returning predicted | Returning actual | New predicted (Ridge) | New seasonal benchmark | New actual | Total predicted (Ridge) | Total predicted (benchmark) | Total actual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-10-10 | 372.5 | 356 | 50.4 | 48 | 33 | 422.9 | 420.5 | 389 |
| 2026-10-24 | 382.5 | 247 | 54.0 | 46 | 49 | 436.5 | 428.5 | 296 |
| 2026-11-07 | 349.5 | 385 | 62.1 | 103 | 56 | 411.6 | 452.5 | 441 |
| 2026-11-21 | 423.4 | 469 | 90.6 | 144 | 132 | 514.0 | 567.4 | 601 |
| 2026-12-05 | 395.2 | 350 | 37.6 | 53 | 31 | 432.9 | 448.2 | 381 |

## Metrics

| Component / method | MAE | RMSE | Mean bias |
|---|---:|---:|---:|
| Returning-recipient model | 55.65 | 69.29 | +23.2 |
| New-recipient Ridge (alpha=20) | 15.32 | 20.61 | -1.2 |
| New-recipient seasonal benchmark | 19.80 | 24.78 | +18.6 |
| Combined total with Ridge | 68.53 | 80.02 | +22.0 |
| Combined total with seasonal benchmark | 55.26 | 69.74 | +41.8 |

The seasonal benchmark had a higher new-recipient component MAE than Ridge on these five drives (19.80 versus 15.32), but it produced a lower combined total MAE (55.26 versus 68.53). This happens because total attendance error is dominated by the returning-recipient component and the two new-recipient forecasts offset those returner errors differently. This is a small five-drive sample and should not be generalized as a stable performance difference.

## Interpretation of October 24

The user reports that Seva's usual messaging system was unavailable the day before the October 24 drive, so the usual reminder was not sent. The returning-recipient model predicted 382.5 returns against 247 actual returns, an overprediction of 135.5. The first-observed cohort was 49, close to the preceding October second-drive values.

This pattern is consistent with reminders affecting realized attendance among established recipients. It does not identify the causal effect of reminders: only one documented outage is available, and other drive-level differences may contribute.

## Interpretation of Thanksgiving 2026

The Ridge first-observed model predicted 90.6 for November 21, while 132 were observed. The prior-year seasonal benchmark predicted 144. The user reports that the November 2025 Thanksgiving distribution was affected by ICE activity. The 2025 count is retained as an observed data point but annotated as a disruption; neither model currently estimates an ICE-related or reminder-related causal effect.

## Decisions

1. Keep operational disruptions as event annotations, not model predictors, until there are repeated, consistently recorded events.
2. Retain the prior-year/same-position benchmark as the current challenger for Model B. Do not select the random forest solely because it is more complex.
3. Improve Model A's response to drive-level communication conditions only after collecting systematic reminder-send and delivery data across multiple drives.
4. Continue evaluating the unified total forecast prospectively, with component and total errors reported separately.
5. Do not deploy the unified artifact to the live dashboard until the full backtest, calibration, and large-file deployment checks are complete.


## New-recipient model selection update

The first-observed recipient model was compared using chronological selection:

- Ridge alpha candidates were compared using 2025 drives only (2026 outcomes had already been inspected during development). Alpha=20 had the lowest 2025 MAE among the tested candidates (24.59).
- With alpha fixed at 20, the 2026 chronological test MAE was 19.88, compared with 22.85 for the prior-year/same-position baseline and 25.85 for the random forest.
- Across all 45 test drives in 2025–2026, Ridge MAE was 22.18, the seasonal baseline MAE was 24.77, and random forest MAE was 27.85.

This supports Ridge as the current new-recipient component candidate. It does not mean the unified total-attendance model is ready: on the five Q4 drives, total MAE was 68.53 with Ridge, compared with 55.26 using the seasonal new-recipient baseline. The returner component's large October 24 error and other Q4 errors dominate total accuracy. Keep the component and total model-selection decisions separate.
