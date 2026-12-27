# Special-drive calibration experiment — December 26, 2026

Research-only. Starting with the 29.724 nominal pooled MAE dynamic-state + growth-adjusted first-observed + unemployment candidate, compare three prior-only variations of additional residual adjustment. Ordinary drives remain identical. The special-drive baseline already has event-specific shrinkage in the cohort-state model; these tests examine only additional calibration, not unrestricted event models. No model selection tuning or exclusions. For a special event, compute the shared earlier special-drive residual (actual minus calibrated reference forecast), shrunk by 4 zero pseudo-observations. Compare pooled shared adjustment, event-specific mean shrunk by 3 zero observations, and event-specific mean shrunk by 3 shared residual pseudo-observations. The same three economic contexts were retained, 46 evaluation drives each. No candidate improved pooled MAE relative to the matched growth-adjusted reference.

| Model | 2025 total MAE | 2026 total MAE | Pooled total MAE | Special-only MAE |
|---|---:|---:|---:|---:|
| reference | 27.903 | 31.393 | 29.724 | 29.201 |
| pooled_special | 28.257 | 31.418 | 29.906 | 30.250 |
| event_shrink_only | 27.903 | 31.635 | 29.850 | 29.927 |
| hierarchical_event | 28.257 | 31.610 | 30.007 | 30.826 |

Shown with unemployment and the extra 30-day availability buffer. Only 8 evaluation drives are special; event samples are particularly small. The hierarchical change is +0.283 pooled MAE with descriptive paired month-cluster bootstrap interval -0.654 to +1.156. No evidence for adopting any of these adjustments. Retain growth-adjusted candidate, freeze and record new 2027 forecasts before outcomes. Reused historical development data and current-vintage source data mean the sub-30 number is not confirmed prospective accuracy.

Run `python /private/path/run_special_pooling.py` from the app root with existing trusted private sibling `first_observed/private_drive_predictions.csv`. Writes private per-drive forecasts to `../private_data/special_pooling/`; archive only the period-level metrics and scripts.
