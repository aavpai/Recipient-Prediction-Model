# Returning-recipient accuracy: development comparison

## Scope and design

This research-only comparison uses the same 45 chronological core-drive forecasts (January 11, 2025 through December 5, 2026) as the unified development-period backtest. The export and all row-level material remain private. Each forecast uses only earlier visits and drives. Calendar overrides are required, with June 2025 omitted pending calendar verification as in the existing backtest. Observed returner and first-observed counts are checked independently against the normalized visit export; all candidate dates, actuals and training cutoffs must match the incumbent.

The returning-recipient winner is selected using the 22 drives in 2025, then evaluated on the 23 drives in 2026. The latter is **not a genuinely untouched holdout**: those outcomes were inspected in previous development and this is an iterative research comparison. Deployment is not authorized by these comparisons.

Fixed candidate definitions:

- Incumbent: existing gradient boosting with expanding training history.
- Seasonal: prior-year same-month/same-position returning count; otherwise mean of up to six previous same-position drives.
- Same-position mean: mean of up to six prior drives in the same position.
- Blend: 50% incumbent forecast and 50% same-position mean.
- Recent bias correction: subtract the mean of the last six available out-of-time incumbent residuals, with three zero-error pseudo-observations for shrinkage. Use only previously observed residuals. Clamp the forecast at zero.
- Position bias correction: the same residual correction, restricted to prior drives of the same position.
- Logistic regression: standardized existing features, regularized logistic regression with default L2 penalty, expanding history.
- Recency-weighted logistic and gradient boosting: weight earlier training observations with a 365-day half-life; normalize mean weight to one. Boosting otherwise retains the incumbent specification.
- Previous-drive rate: existing training-only grouped empirical return-rate baseline, using prior core-drive attendance and current drive position.

Report returning MAE (the selection criterion), returning RMSE and bias, and total MAE using both Ridge and seasonal first-observed forecasts. The additive corrections act on aggregate counts, not individual probabilities. These are expanding-window refit results, not evidence that the frozen production model would exhibit the same calibration.

## Reproduce locally

From the app directory, with authorized local data and the unified aggregate drive output:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m seva_model.return_accuracy \
  --data "/private/Guest-Visit-Export.csv" \
  --baseline "/private/unified_walk_forward_drives.csv" \
  --output-dir "/private/return_accuracy"
```

The command trains logistic and recency-weighted challengers unless earlier aggregate challenger CSVs are explicitly supplied. It checks alignment and training cutoffs for supplied files but cannot independently attest that an external CSV came from the stated estimator. Output is aggregate-only. Keep actual export and drive-level outputs outside GitHub.

## Results

MAE and mean bias are in households per drive. Negative bias means underprediction; positive means overprediction.

| Candidate | 2025 return MAE (22) | 2026 return MAE (23) | Pooled return MAE (45) | Pooled return bias | Pooled total MAE (Ridge) | Pooled total MAE (seasonal) |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent gradient boosting | 29.18 | 31.93 | 30.58 | +13.58 | 43.14 | 42.63 |
| Seasonal returner count | 44.36 | 32.87 | 38.49 | -5.38 | 48.65 | 48.01 |
| Same-position mean (6) | 38.68 | 36.30 | 37.46 | +5.89 | 50.42 | 47.20 |
| Incumbent/mean blend | 30.76 | 32.43 | 31.61 | +9.74 | 44.46 | 42.48 |
| Recent bias correction | 28.62 | 33.14 | 30.93 | +5.47 | 42.50 | 39.57 |
| Position bias correction | 29.29 | 32.38 | 30.87 | +6.71 | 42.83 | 39.42 |
| Logistic | 42.13 | 43.20 | 42.68 | +30.84 | 52.59 | 59.91 |
| Logistic (365-day weighting) | 37.82 | 35.77 | 36.77 | +25.47 | 46.60 | 52.53 |
| Gradient boosting (365-day weighting) | 30.75 | 31.26 | 31.01 | +10.95 | 42.14 | 41.02 |
| Previous-drive empirical rate | 109.75 | 111.83 | 110.82 | +109.99 | 115.36 | 129.34 |

## Interpretation

- The 2025-selected challenger, recent bias correction, reduces 2025 returning MAE slightly (29.18 to 28.62), but worsens 2026 returning MAE (31.93 to 33.14). It reduces pooled return bias from +13.58 to +5.47 and pooled return RMSE from 38.74 to 37.91. With the seasonal new-recipient forecast held fixed, pooled total MAE falls from 42.63 to 39.57; 2026 total MAE falls only from 41.75 to 41.12. This is not a clear improvement in returning-recipient MAE.
- Recency-weighted boosting lowers 2026 returning MAE from 31.93 to 31.26, but it was worse in 2025 (30.75 versus 29.18) and pooled MAE (31.01 versus 30.58). It is a later-development challenger, not the selection-period winner.
- The lower pooled total MAE with a position adjustment (39.42) is descriptive, not a selection result. Do not select it using the already observed 2026 or pooled outcomes.
- Neither logistic challenger nor the simpler historical benchmarks improves pooled return MAE. The previous-drive rate baseline overpredicts substantially; the number of known recipients accumulates over time, and a two-feature grouped rate is not a reliable aggregate count forecast.
- The unadjusted incumbent remains the strongest pooled returning-MAE model. No replacement or live correction is justified yet.

## Next validation step

1. Keep the incumbent in production. Freeze recent bias correction (selected on 2025) and recency-weighted boosting as research challengers for one-step-ahead prospective comparison.
2. Log forecasts before each upcoming drive and reconcile actual return and first-observed counts afterward. Monitor both return MAE and total MAE with a common first-observed baseline. Do not apply historical expanding-window residual adjustments to frozen dashboard forecasts without a matching prospective residual history.
3. Record aggregate reminder sends/delivery failures and operational anomalies before each drive; do not fit a reminder-effect parameter from a single outage. Prospectively assess whether repeating operational measurements improve forecasts.
4. No data, fitted artifacts, live model changes or deployments are part of this research PR.
