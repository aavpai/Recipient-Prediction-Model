import pandas as pd
import pytest

from seva_model.integrated import combine_drive_level_forecasts


def test_combined_forecast_adds_returning_and_new_households_by_drive():
    returning = pd.DataFrame([
        {"date": "2026-01-10", "model_predicted_returners": 300.5,
         "baseline_predicted_returners": 290.0, "actual_returners": 310},
        {"date": "2026-01-24", "model_predicted_returners": 280.0,
         "baseline_predicted_returners": 285.0, "actual_returners": 275},
    ])
    new = pd.DataFrame([
        {"date": "2026-01-10", "predicted_new": 45.5, "baseline_new": 40.0, "actual_new": 50},
        {"date": "2026-01-24", "predicted_new": 35.0, "baseline_new": 42.0, "actual_new": 38},
    ])
    combined = combine_drive_level_forecasts(returning, new)
    assert combined["predicted_total"].tolist() == [346.0, 315.0]
    assert combined["actual_total"].tolist() == [360, 313]
    assert combined["baseline_total"].tolist() == [330.0, 327.0]


def test_combined_forecast_rejects_duplicate_drive_rows():
    returning = pd.DataFrame([
        {"date": "2026-01-10", "model_predicted_returners": 10,
         "baseline_predicted_returners": 10, "actual_returners": 10},
    ])
    new = pd.DataFrame([
        {"date": "2026-01-10", "predicted_new": 2, "baseline_new": 2, "actual_new": 2},
        {"date": "2026-01-10", "predicted_new": 3, "baseline_new": 3, "actual_new": 3},
    ])
    with pytest.raises(pd.errors.MergeError):
        combine_drive_level_forecasts(returning, new)
