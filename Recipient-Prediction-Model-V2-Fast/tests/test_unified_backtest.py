from datetime import date

import pandas as pd
import pytest

from seva_model.unified_backtest import combine_component_results, _metrics


def test_combined_forecast_adds_components_and_reconciles_to_attendance():
    returning = pd.DataFrame([{
        "date":"2026-10-24",
        "model_predicted_returners":260.0,
        "actual_returners":247,
        "model_abs_error":13.0,
        "event_code":"recipient_messaging_outage",
        "reminder_status":"not_sent",
        "communications_outage":1,
    }])
    new = pd.DataFrame([{
        "date":"2026-10-24",
        "predicted_new_recipients":45.0,
        "baseline_predicted_new_recipients":49.0,
        "actual_new_recipients":49,
        "abs_error":4.0,
        "baseline_abs_error":0.0,
        "training_drives":75,
    }])
    attendance = pd.DataFrame([{
        "date":date(2026,10,24),"attendance":296,"position":2,
        "toy":0,"backpack":0,"thanksgiving":0,"christmas":0,
    }])

    combined = combine_component_results(returning,new,attendance)
    row = combined.iloc[0]
    assert row["predicted_total"] == pytest.approx(305.0)
    assert row["actual_total"] == 296
    assert row["actual_reconciliation_difference"] == 0
    assert row["event_code"] == "recipient_messaging_outage"
    assert row["communications_outage"] == 1


def test_combined_forecast_keeps_components_separate_for_metrics():
    frame = pd.DataFrame({
        "predicted_total":[100.0, 120.0],
        "actual_total":[110, 110],
    })
    metrics = _metrics(frame,"predicted_total","actual_total")
    assert metrics["drives"] == 2
    assert metrics["mae"] == 10.0
    assert metrics["bias"] == 0.0


def test_combined_forecast_rejects_duplicate_drive_rows():
    returning = pd.DataFrame([
        {"date":"2026-10-24","model_predicted_returners":260.0,"actual_returners":247},
        {"date":"2026-10-24","model_predicted_returners":261.0,"actual_returners":247},
    ])
    new = pd.DataFrame([{
        "date":"2026-10-24","predicted_new_recipients":45.0,
        "baseline_predicted_new_recipients":49.0,"actual_new_recipients":49,
    }])
    with pytest.raises(pd.errors.MergeError):
        combine_component_results(returning,new,pd.DataFrame([{"date":"2026-10-24","attendance":296}]))
