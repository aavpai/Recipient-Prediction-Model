# Seva forecasting: household refinements, 2026-12-25
Research-only experiment; no deployed model changed. The reproducible code and **period-level** metrics are included. No recipient or per-drive forecast records or fitted models are included.

## Fixed design before the run
- Confirmed calendar: 80 core drives; the evaluation is exactly 46 one-step-ahead dates (22 in 2025, 24 in 2026). Prior-only household panel: 391,381 rows. All 46 forecast dates and attendance totals were reconciled to the archived prior experiment. All three reference sets reproduced within 1e-8. Individual successes/opportunities exclude target-date labels. Every engagement logistic fit and residual adjustment only uses earlier dates.
- Reference: dynamic six-state cohort return model, seasonal first-observed component and 50/50 direct Ridge blend, prior six same-position raw residual correction with three pseudo-zero errors. Economic context is either omitted, unemployment as originally released, or unemployment with the extra 30-day availability buffer; the same previous archived direct component and release-date rules are reused. Historical current-vintage economic values are approximate, not independently verified contemporaneous vintages.
- Adaptive correction: exponential weights on prior raw residuals (half-life six evaluated drives); global error shrunk by three zero-error observations, position-specific error partially pooled with global error using three pseudo-observations. Only the bias correction changes.
- Bayesian: empirical Bayes Beta-binomial posterior mean (prior effective count 12) centered on dynamic state rate; individual evidence restricted to previous opportunities in same state, drive position and event class. Only returning component changes; previous correction retained.
- Exponential engagement: exponentially decayed prior core-drive outcome rate (six-opportunity half-life) with Beta(0.5,0.5) smoothing, transformed to log odds. Eight predictors: continuous log-odds engagement, drive position, four event indicators, annual sine/cosine; L2 logistic C=0.1, standardized within each training fold; equal total weight 100 per historical drive. Only returning component replaced; previous correction retained.
- Combined: equal blend of Bayesian and exponential returning counts, new adaptive error correction. Other branches and ensemble weights unchanged. No tuning grid, no post-result parameter changes.
- Paired-month bootstrap (10,000 samples with replacement, fixed seed 20261225) compares MAE differences against matched reference. Intervals descriptive only; the years have been reused for development and successive walk-forward errors may be dependent. They are not definitive statistical inference or independent prospective results.

## Main results — unemployment + extra 30-day buffer
| Model | 2025 MAE | 2026 MAE | H2 2026 MAE | Combined MAE | Pooled bias |
|---|---:|---:|---:|---:|---:|
| Dynamic-state reference | 27.974 | 32.418 | 39.613 | 30.293 | 10.733 |
| Adaptive bias | 28.257 | 32.324 | 41.192 | 30.379 | 5.381 |
| Bayesian household | 29.303 | 33.162 | 41.987 | 31.316 | 14.544 |
| Exponential engagement | 50.890 | 36.358 | 51.549 | 43.308 | 8.702 |
| All three combined | 35.550 | 33.528 | 48.169 | 34.495 | 7.059 |

No new model beats the strongest prior reference (30.293 pooled) or reaches a full-year 2026 or pooled MAE below 30 in any of the three contexts. Adaptive bias reduces pooled overprediction from 10.733 to 5.381 at the cost of a very small pooled MAE increase, and reduces MAE slightly in the other two contexts. Its paired pooled difference with 30-day buffer is +0.086 (descriptive 95% interval -2.241, +2.465); both other adaptive pooled intervals also include zero. Bayesian, exponential, and combined challengers worsen pooled MAE against their matched controls. In particular the exponential model has much worse 2025 MAE; all three combined worsen difficult H2 2026 outcomes. This is a negative experiment, not a rationale to hunt for a sub-30 retrospective score. No deployment recommendation. Prioritize first-observed forecasting and prospective operational signals; freeze the evaluation protocol and evaluate new 2027 drives.

## Files
- `run_household_refinements.py`: fixed test code. Run from the repository app root using `PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python /private/path/run_household_refinements.py`. Requires authorized private visit exports, verified Christmas calendar overrides, `dynamic_household_drive_results.csv` and `economic_sources/backtest_drives_extra{0,30}.csv` from earlier experiments under the private sibling directory; earlier scripts are in the forecasting repo December 25 archive. All private outputs go to `../private_data/household_refinements/`; never commit them.
- `aggregate_metrics.csv`: period-level metrics only, all three contexts, 5 models, 7 periods each; positive bias indicates overprediction. `within30` is count not percentage.
- `paired_mae_intervals.csv`: pooled and 2026 paired challenger-minus-reference MAE point differences and descriptive intervals for each context. Negative favors challenger.

Runtime: Python 3.12.16, pandas 2.2.3, numpy 2.3.5, scikit-learn 1.8.0.
