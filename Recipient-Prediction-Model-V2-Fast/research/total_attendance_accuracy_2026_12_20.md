# Total attendance accuracy: pursuit of MAE below 30 households

## Experimental scope

The target is total unique household/recipient IDs per scheduled drive, not individual people and not a service-allocation decision. The reference is the unified component model (gradient boosting returners + Ridge first-observed), which achieved 43.14 household MAE on 45 expanding-window predictions. The alternatives are evaluated on those same dates, 22 in 2025 and 23 in 2026 through December 5. Candidate selection is based only on 2025 total MAE; 2026 is separately reported. The split is not a fresh holdout because its outcomes were inspected throughout earlier development. The successive candidate families reflect iterative exploration, not a preregistered confirmatory experiment.

The quantity being forecast is realized core-drive attendance, not latent food need. Dates must come from independently supplied calendar overrides; June 2025 remains omitted pending verification. Every evaluated drive is retained, including documented anomalies. Neither the October reminder outage nor any other after-the-fact annotation is used as a predictor.

## Candidate families

1. Existing component forecasts: incumbent returner predictions plus Ridge or seasonal first-observed predictions; the earlier prior-error-adjusted returner count plus seasonal first-observed forecasts.
2. Direct aggregate benchmarks: prior same-position mean (last three), same month/position previous year with recent mean fallback, seasonal trend adjustment from six preceding annual residuals with three zero pseudo-observations, and a seasonal count scaled by active-population growth (90 days, ratio bounded to 0.5–1.5).
3. Direct aggregate models: standardized Ridge on calendar and attendance-history features (alpha 10); calendar/history plus active counts (alpha 10 and 30); median regression with L1 alpha 2; direct Ridge residual from seasonal forecast; Ridge for log attendance relative to prior active90; 365-day weighted variants of history and activity Ridge. First six observed drives excluded from fitting the direct models to reduce early-window incompleteness.
4. Fixed ensembles: equal component/direct blend, equal mixed-new-component/direct blend, and median of four distinct forecasts.
5. Fixed prior-error rules: additively calibrate totals using only up to six earlier out-of-time errors (global or same-position) with three zero pseudo-observations; median and bounded multiplicative-ratio variants. No target-date actual can enter its own forecast.
6. Contextual returning classifier: add prior total attendance, same-position counts and active-population counts to the individual prior-history features, using 15-leaf gradient boosting with L2 regularization 3. Combine with Ridge or seasonal first-observed predictions; blend with the direct aggregate Ridge and test a same-position correction.

The direct feature panel deliberately excludes current-drive attendance, new counts and contemporaneous visit features from the predictor whitelist. Active counts use visits strictly before the target date, including off-core history. Each direct estimator, imputer and scaler refits on earlier drive rows only. Contextual gradient boosting uses only earlier labeled recipient-drive rows. The supplied component aggregate inputs are reconciled to independently counted actuals and the prior-returner-bias formula is rechecked, but externally supplied CSVs are not proof of estimator provenance.

## Reproduction

Run from the app directory using authorized private paths (no raw export or per-recipient outputs in GitHub):

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m seva_model.total_accuracy \
  --data "/private/Guest-Visit-Export.csv" \
  --components "/private/return_accuracy/return_accuracy_drives.csv" \
  --output-dir "/private/total_accuracy"
```

The command emits aggregate per-drive research forecasts, contextual aggregate predictions, aggregate candidate metrics and a summary. It refits the contextual classifier unless the optional aggregate result path is supplied. Never place these private outputs on the public repository or use them as operational eligibility decisions.

## Results (all 29 candidates)

Household MAE, with the final candidate list selected only by the 2025 column. The 2026 and pooled columns are descriptive development results.

| Candidate | 2025 MAE (22) | 2026 MAE (23) | Pooled MAE (45) | Pooled bias |
|---|---:|---:|---:|---:|
| component_ridge | 42.31 | 43.93 | 43.14 | +13.97 |
| component_seasonal | 43.54 | 41.75 | 42.63 | +32.93 |
| component_bias_seasonal | 37.94 | 41.12 | 39.57 | +24.81 |
| same_position_mean3 | 62.26 | 66.91 | 64.64 | +9.04 |
| seasonal_total | 50.59 | 44.87 | 47.67 | +13.62 |
| seasonal_trend | 55.02 | 37.33 | 45.98 | +11.30 |
| seasonal_active_ratio | 47.98 | 36.45 | 42.08 | -9.67 |
| ridge_history10 | 44.21 | 35.68 | 39.85 | +10.15 |
| ridge_active10 | 45.68 | 36.88 | 41.19 | +11.95 |
| ridge_active30 | 39.23 | 39.03 | 39.13 | +15.11 |
| median_active | 45.64 | 57.17 | 51.53 | +6.07 |
| ridge_seasonal_residual | 57.62 | 34.94 | 46.02 | +8.52 |
| ridge_active_rate | 47.14 | 44.53 | 45.81 | -15.43 |
| component_direct_blend | 38.26 | 35.63 | 36.91 | +18.38 |
| ridge_active30_recent365 | 35.07 | 38.49 | 36.82 | +12.10 |
| ridge_history10_recent365 | 38.90 | 34.30 | 36.55 | +10.38 |
| robust_ensemble | 38.23 | 36.10 | 37.14 | +16.05 |
| mixed_new_direct_blend | 36.65 | 35.28 | 35.95 | +13.64 |
| component_ridge_recent_bias | 43.74 | 47.15 | 45.48 | +5.69 |
| component_seasonal_recent_bias | 35.94 | 36.68 | 36.32 | +13.08 |
| direct_blend_recent_bias | 38.13 | 33.75 | 35.89 | +8.40 |
| direct_blend_position_bias | 37.35 | 32.74 | 34.99 | +10.26 |
| direct_blend_median_bias | 38.90 | 35.99 | 37.41 | +14.98 |
| direct_blend_ratio | 38.29 | 34.50 | 36.35 | +9.96 |
| ridge_active30_recent_bias | 39.71 | 36.44 | 38.04 | +8.02 |
| contextual_ridge | 39.86 | 43.52 | 41.73 | +15.94 |
| contextual_seasonal | 42.74 | 46.30 | 44.56 | +34.90 |
| contextual_direct_blend | 41.45 | 38.53 | 39.96 | +23.42 |
| contextual_blend_position_bias | 40.79 | 29.55 | 35.05 | +12.96 |

## Interpretation and decision

- **A sub-30 development-period candidate exists:** contextual returner + seasonal first-observed, blended 50/50 with direct activity Ridge(alpha=10), then adjusted using the last six same-position out-of-time total errors and three zero pseudo-observations. Its 2026 MAE was 29.55 versus 43.93 for the reference, a 32.7% reduction. It beat the reference on 17 of 23 drives and was within 30 on 14 versus 8 drives. All 23 drives, including the October 24 outage, are retained.
- The contextual blend is **not** the 2025 selection winner (2025 MAE 40.79) and its pooled MAE is 35.05, not below 30. It is a promising exploratory challenger, not evidence of a validated sub-30 production model.
- The lowest descriptive pooled MAE is 34.99 (direct blend with position-specific shrinkage), versus 43.14 reference, an 18.9% reduction. Its 2026 MAE is 32.74. No pooled candidate reaches 30.
- The rule selected strictly on 2025 is recency-weighted direct active-count Ridge(alpha=30): 35.07 in 2025, 38.49 in 2026, 36.82 pooled. It improves both development periods versus the reference, but is not a sub-30 candidate.
- Contextual boosting alone with Ridge new-recipient forecasts had 2026 MAE 43.52: the gain came from combining model families and prequential aggregate calibration, not the contextual classifier alone. Individual return probability calibration is a separate task.
- Sensitivity only: the direct position-adjusted blend has 33.28 MAE on 42 drives with no coded anomaly (34.99 on all 45). Removing difficult observations is not a valid means of claiming the target.

The raw contextual fit completed on the 45 dates. The final alignment/correction guards were then exercised on the same aggregate contextual output, with all 87 summary metric rows reproducing numerically. No raw exports or fitted artifacts were saved in the repository.

## Prospective evaluation

Keep deployed scoring unchanged; the unified reference is a research comparator, not the live returning-only dashboard. Freeze the contextual position-adjusted blend and 2025-selected recency-weighted direct Ridge as challengers before genuinely new forecast outcomes are observed. Include the current unified baseline and report all-drive MAE; do not choose a winner on the already observed 2026 or pooled outcomes. Record a prospective forecast timestamp, target drive date and position, training cutoff, model version and aggregate forecast before the drive; after it, record deduplicated observed recipient count and component counts. Collect pre-drive reminder send/delivery counts and other independently documented context consistently. Track 30-household MAE as an explicit operational target on new drives. A pilot of 8–12 drives can assess direction, but uncertainty and seasonality may require substantially more.

The research CLI is retrospective. An authenticated prospective scoring/logging path with real pre-drive event metadata, production-snapshot validation, calibration and deployment checks remains to be implemented. No production promotion, merging or deployment is included in this work.
