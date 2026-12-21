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


@pytest.mark.parametrize("problem, match", [
    ("different_dates", "forecast dates differ"),
    ("no_attendance", "Missing observed attendance dates"),
    ("missing_baseline", "missing columns"),
    ("nan_prediction", "finite non-negative"),
    ("incorrect_actual", "do not reconcile"),
    ("empty", "No eligible"),
])
def test_combination_fails_closed(problem, match):
    returning = pd.DataFrame([{
        "date": "2026-10-24", "model_predicted_returners": 260.0,
        "actual_returners": 247,
    }])
    new = pd.DataFrame([{
        "date": "2026-10-24", "predicted_new_recipients": 45.0,
        "baseline_predicted_new_recipients": 49.0, "actual_new_recipients": 49,
    }])
    attendance = pd.DataFrame([{"date": "2026-10-24", "attendance": 296}])
    if problem == "different_dates":
        new.loc[0, "date"] = "2026-11-07"
    elif problem == "no_attendance":
        attendance.loc[0, "date"] = "2026-11-07"
    elif problem == "missing_baseline":
        new = new.drop(columns=["baseline_predicted_new_recipients"])
    elif problem == "nan_prediction":
        new.loc[0, "predicted_new_recipients"] = float("nan")
    elif problem == "incorrect_actual":
        attendance.loc[0, "attendance"] = 297
    elif problem == "empty":
        new = new.iloc[:0]
    with pytest.raises(ValueError, match=match):
        combine_component_results(returning, new, attendance)


def make_synthetic_history():
    from datetime import timedelta
    from seva_model.calendar import future_drive_meta
    from seva_model.config import load_config
    from pathlib import Path

    config = load_config(Path(__file__).resolve().parents[1] / "config/drive_calendar.yaml")
    dates = [date(2024, month, day) for month in range(1, 9) for day in (7, 21)]
    rows, schedule = [], []
    for i, d in enumerate(dates):
        schedule.append({**future_drive_meta(d, 1 + i % 2, config),
                         "calendar_source": "override"})
        guests = [f"known-{j}" for j in range(48) if (i + j) % 3 != 0]
        guests += [f"new-{i}-{j}" for j in range(2 + i % 4)]
        # An off-core first visit must count as a return on the next core drive.
        guests.append(f"off-core-{i}")
        for guest, visit_date in [(g, d) for g in guests] + [(f"off-core-{i}", d - timedelta(days=1))]:
            rows.append({"guest_id": guest, "date": visit_date, "total_individuals": 3,
                         "kids": 1, "adults": 2, "seniors": 0, "homeless": 0})
    return pd.DataFrame(rows), pd.DataFrame(schedule), dates


def test_unified_real_estimators_and_observed_attendance():
    from threadpoolctl import threadpool_limits
    from seva_model.unified_backtest import run_unified_walk_forward_backtest
    visits, calendar, dates = make_synthetic_history()
    # Run the real feature builders, gradient boosting, ridge, and date join.
    with threadpool_limits(limits=1):
        combined, summary = run_unified_walk_forward_backtest(visits, calendar, dates[13])
    assert combined["date"].tolist() == [d.isoformat() for d in dates[13:]]
    assert combined["actual_reconciliation_difference"].eq(0).all()
    assert combined["actual_new_recipients"].tolist() == [2 + i % 4 for i in range(13, 16)]
    assert combined["actual_returners"].tolist() == [33, 33, 33]
    assert summary["combined_total"]["drives"] == 3
    assert summary["actual_reconciliation"] == "passed"
    assert summary["returning_model"]["mae"] >= 0
    assert "guest_id" not in combined.columns


def test_unified_rejects_outcome_selected_calendar_by_default():
    from seva_model.unified_backtest import run_unified_walk_forward_backtest
    visits, calendar, dates = make_synthetic_history()
    calendar.loc[0, "calendar_source"] = "inferred"
    with pytest.raises(ValueError, match="attendance-inferred"):
        run_unified_walk_forward_backtest(visits, calendar, dates[13])


def test_unified_rejects_calendar_dates_unobserved_in_export():
    from datetime import timedelta
    from seva_model.unified_backtest import run_unified_walk_forward_backtest
    visits, calendar, dates = make_synthetic_history()
    future_row = calendar.iloc[-1].copy()
    future_row["date"] = dates[-1] + timedelta(days=14)
    calendar = pd.concat([calendar, future_row.to_frame().T], ignore_index=True)
    with pytest.raises(ValueError, match="no observed visits"):
        run_unified_walk_forward_backtest(visits, calendar, dates[13])
