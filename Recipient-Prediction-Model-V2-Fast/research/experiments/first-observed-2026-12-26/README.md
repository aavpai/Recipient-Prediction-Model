# Seva: first-observed household forecasting — 2026-12-26
Research-only, no deployment or GitHub update. Contains source and **period-level** results only, without real visit exports, IDs, historical per-drive forecasts or fitted models.

## Design
Same 80 confirmed core drives and 46 chronological evaluation dates (22 in 2025, 24 in 2026) as the previous dynamic-state experiments. First observed means earliest visit in the available export, including off-core history; not necessarily registration or first-ever use of Seva. Dates and actual attendance reconcile independently. Existing seasonal first-observed branch and all three reconstructed total references matched within 1e-8. All fits, recent counts and corrections strictly precede the forecast date. Returning-household probabilities and direct Ridge forecasts remain unchanged. First-observed replacement changes half the total blend, with prior same-position residual recalibration recomputed for every model. The previous unemployment release rules (none, as released, or additional 30 days) are compared unchanged. Current-vintage public economic estimates remain approximate.

Fixed before observing new model results:
- Seasonal reference: previous-year same month/position, fallback to last-six same-position mean (or earlier overall mean).
- Prior legacy Ridge: existing fitted first-observed specification, included as a comparator, not an additional new tuning choice.
- Seasonal/recent: equal average of seasonal reference and median of six preceding same-position first-observed counts.
- Growth-adjusted seasonal: multiply seasonal reference by square root of ratio of prior-90-day first-observed counts (all visits) at forecast date versus last-year matched drive; ratio clipped to [0.5, 1.5]; fallback to unchanged reference when missing or zero. No parameter estimation or optimization.
- Poisson: standardized prior-only calendar features, gaps, log1p previous-90-day entrants, same-position mean-six and seasonal reference, with fixed L2 alpha=10 and first six core drives excluded from fitting to reduce early history incompleteness. Median imputer and scaler fitted separately on each earlier training fold.
- Equal blend: arithmetic mean of the three new candidates, fixed rather than optimized.

## Results with unemployment and 30-day release buffer
| Model | First-observed pooled MAE | 2025 total MAE | 2026 total MAE | Pooled total MAE | H2 2026 total MAE |
|---|---:|---:|---:|---:|---:|
| Existing seasonal reference | 24.511 | 27.974 | 32.418 | 30.293 | 39.613 |
| Previous Ridge | 22.593 | 26.792 | 35.371 | 31.268 | 47.830 |
| Seasonal/recent blend | 20.114 | 24.934 | 34.810 | 30.086 | 45.606 |
| Growth-adjusted seasonal | 19.482 | 27.903 | 31.393 | 29.724 | 40.794 |
| Regularized Poisson | 19.345 | 28.792 | 32.569 | 30.763 | 42.614 |
| Equal blend of new candidates | 18.139 | 26.693 | 32.724 | 29.840 | 43.005 |

Growth-adjusted seasonal is the best nominal pooled total MAE (29.724 vs 30.293). It improves pooled total MAE relative to corresponding reference in all three economic contexts (30.569 vs 31.359 without unemployment; 31.020 vs 32.072 under original release rule). Only with the additional release buffer does it cross 30. The fixed equal blend also crosses 30 (29.840), and yields the best first-observed count accuracy (18.139 vs 24.511), but not the best aggregate MAE. Growth is the most consistent challenger on the total outcome, yet its 2026 full-year and H2 2026 MAE remain above 30. It worsens H2 vs reference. Paired month-clustered bootstrap intervals use 10,000 resamples with fixed seed; the growth model's first-observed pooled difference is -5.029 (descriptive interval -8.877 to -1.516), but total MAE difference under +30 day buffer is -0.569 (-2.088 to +0.912). This does not establish a reliably lower total error. Reused historical development outcomes and approximate vintage data limit inference; freeze candidate and test truly new drives in 2027. No deployment decision.

## Files
- `run_first_observed.py`: reproduction code; execute from repository app root with `PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python /private/path/run_first_observed.py`. Requires existing private authorized visits, confirmed calendar overrides and archived chronological dynamic, contextual, direct, Christmas and economics intermediate files. Private drive-level outputs remain in `../private_data/first_observed/` and must not be committed or shared publicly.
- `aggregate_metrics.csv`: all six models, three economic contexts and seven periods; first-observed and total metrics.
- `paired_mae_intervals.csv`: descriptive paired month-block resampling differences (negative favors challenger). Reported first-observed metrics are identical across economic contexts because the returning component and direct branch alone depend on economics.

Runtime: Python 3.12.16, pandas 2.2.3, numpy 2.3.5, scikit-learn 1.8.0.
