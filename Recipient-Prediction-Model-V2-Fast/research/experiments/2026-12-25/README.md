# Forecasting experiment archive — December 25, 2026

Research-only record for Seva's internal planning. The files here contain public county-level economic series, period-level forecast metrics and source code, not individual or drive-level Seva observations. No fitted model or operational deployment is included. No restricted poverty-research data was used.

## Chronology

- December 20: [returning-household comparisons](../../returning_recipient_accuracy_2026_12_20.md) and [total-attendance comparisons](../../total_attendance_accuracy_2026_12_20.md). The associated logistic and recency-weighted challengers are archived here. The planning prototype in the app remains experimental and flag-gated.
- December 25: dynamic household state cohorts, historical and recent return hazards, hybrid and state-augmented histogram gradient boosting. The six states use prior-only history: recently observed, reactivated, long dormant, dormant, consistent, intermittent. Rates are shrunk through state, drive position, ordinary/special event, and specific event; the dynamic ordinary-drive variant further uses six most recent comparable drive rates. The returning-count branch is blended equally with the direct active-count Ridge total forecast after adding the seasonal first-observed count; corrections use the preceding six same-position out-of-time errors with three zero pseudo-observations.
- December 25: [single and combined economic indicator tests](economic_indicators.md), including CalFresh participation, benefits, applications, churn, unemployment, and annual food insecurity; [unemployment plus CalFresh follow-up](economic_combination.md). Release dates are strictly earlier than forecasts; a second run adds a 30-day buffer. Current-vintage rather than true vintage data means the backtests are approximate.
- Prior calendar, special-drive, trend, seasonality, weather/rain and fuel-price explorations were also part of development; exact standalone outputs for every earlier exploration are not present in this archive. Earlier repository documentation is retained; no missing results were invented.

## Comparable held results

46 walk-forward predictions (22 in 2025; 24 in 2026), including the final Christmas drive. MAE is households per drive, lower is better. Economic variants below use the extra 30-day release buffer. All are development scores rather than fresh independent validation.

| Model | 2025 MAE | 2026 MAE | Pooled MAE |
|---|---:|---:|---:|
| Contextual blend baseline | 40.787 | 31.095 | 35.730 |
| Historical cohort-state | 30.362 | 31.997 | 31.215 |
| Dynamic cohort-state | 30.054 | 32.555 | 31.359 |
| Hybrid state/baseline | 34.431 | 31.508 | 32.906 |
| Dynamic state + unemployment | 27.974 | 32.418 | 30.293 |
| Dynamic + unemployment + CalFresh household count | 29.690 | 32.200 | 31.000 |
| Dynamic + unemployment + CalFresh persons | 29.279 | 32.760 | 31.095 |
| Dynamic + unemployment + 3-month CalFresh household change | 29.575 | 31.601 | 30.632 |

The historical cohort script was recovered from the archived state-feature implementation and verified against all 46 saved forecasts: every numeric column matched within 1e-9 (maximum forecast difference about 6e-14). `run_dynamic_cohort.py` regenerates the private cohort file needed for economic runs.

Full period-level metrics: `dynamic_state_metrics.csv`, `economic_indicators_metrics.csv`, `economic_combination_metrics.csv`. No candidate reaches MAE below 30 across the entire 2026 or pooled 46-drive evaluation. The lowest nominal pooled economic result (30.293) deteriorates without the buffer; no change to the incumbent is justified by this experiment. Freeze a candidate and evaluate on genuinely new drives in 2027 before considering deployment.

## Reproduction and privacy

Run from `Recipient-Prediction-Model-V2-Fast/` with the repository dependencies installed; `openpyxl` is additionally required to extract public workbooks. Use `PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python research/experiments/2026-12-25/<script>.py`. The archived scripts reference the original **private sibling directories**, `../private_data/` and `../upload/`, containing authorized visit exports, verified calendar, historical aggregate backtest outputs and Christmas holdout/calibration artifacts. Do not commit those dependencies or generated outputs. Earlier commands in the December 20 reports describe how to regenerate the baseline artifacts. The provided public monthly and annual series may be copied into `../private_data/economic_sources/`; alternatively run `prepare_economics.py` against the official source workbooks there (or set `SEVA_ECONOMIC_SOURCE_DIR` to a private source directory). See the economic report for source URLs and definitions. Scripts preserve the historical experiment settings; these are not self-contained without the private dependencies. Public CSVs are the extracted county aggregates and period-level metrics only.
