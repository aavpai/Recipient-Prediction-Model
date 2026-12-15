from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import run_walk_forward_backtest
from .calendar import infer_core_calendar, load_overrides
from .config import load_config
from .features import build_training_panel
from .io import load_visits_chunked
from .new_recipients import build_new_recipient_panel, walk_forward_new_recipient_backtest
from .operations import load_operational_events


def combine_component_results(
    returning: pd.DataFrame,
    new: pd.DataFrame,
    attendance: pd.DataFrame,
) -> pd.DataFrame:
    """Join component forecasts and verify their actuals reconcile to drive totals."""
    required_returning = {
        "date", "model_predicted_returners", "actual_returners"
    }
    required_new = {
        "date", "predicted_new_recipients", "actual_new_recipients"
    }
    if missing := sorted(required_returning - set(returning.columns)):
        raise ValueError(f"Returning results missing columns: {missing}")
    if missing := sorted(required_new - set(new.columns)):
        raise ValueError(f"New-recipient results missing columns: {missing}")

    returning = returning.copy()
    new = new.copy()
    attendance = attendance.copy()
    for frame in (returning, new, attendance):
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")

    ret_cols = [
        "date", "model_predicted_returners", "actual_returners",
        "model_abs_error", "training_through", "training_drives",
    ]
    ret_cols = [c for c in ret_cols if c in returning.columns]
    new_cols = [
        "date", "predicted_new_recipients", "baseline_predicted_new_recipients",
        "actual_new_recipients", "abs_error", "baseline_abs_error", "training_drives",
    ]
    new_cols = [c for c in new_cols if c in new.columns]
    new_rename = {
        "training_drives": "new_model_training_drives",
        "abs_error": "new_abs_error",
    }
    new_rename["baseline_abs_error"] = "new_baseline_abs_error"
    combined = returning[ret_cols].merge(
        new[new_cols].rename(columns=new_rename),
        on="date", how="inner", validate="one_to_one",
    )
    event_cols = [
        "event_code", "reminder_status", "communications_outage",
        "traffic_control_failure", "inventory_constraint",
        "external_disruption_reported", "operational_notes",
    ]
    available_events = [c for c in event_cols if c in returning.columns]
    if available_events:
        combined = combined.merge(
            returning[["date"] + available_events],
            on="date", how="left", validate="one_to_one",
        )
    attendance_cols = ["date", "attendance", "position", "toy", "backpack",
                       "thanksgiving", "christmas"]
    attendance_cols = [c for c in attendance_cols if c in attendance.columns]
    combined = combined.merge(
        attendance[attendance_cols], on="date", how="left", validate="one_to_one"
    )

    combined["predicted_total"] = (
        combined["model_predicted_returners"] +
        combined["predicted_new_recipients"]
    )
    combined["actual_total"] = (
        combined["actual_returners"] + combined["actual_new_recipients"]
    )
    combined["baseline_predicted_total"] = (
        combined["model_predicted_returners"] +
        combined["baseline_predicted_new_recipients"]
    )
    combined["baseline_total_error"] = (
        combined["baseline_predicted_total"] - combined["actual_total"]
    )
    combined["total_error"] = combined["predicted_total"] - combined["actual_total"]
    combined["total_abs_error"] = combined["total_error"].abs()

    if "attendance" in combined.columns:
        combined["actual_reconciliation_difference"] = (
            combined["actual_total"] - combined["attendance"]
        )
    return combined


def _metrics(frame: pd.DataFrame, predicted: str, actual: str) -> dict:
    error = frame[predicted].astype(float) - frame[actual].astype(float)
    return {
        "drives": int(len(frame)),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(error.mean()),
        "predicted_total": float(frame[predicted].sum()),
        "actual_total": float(frame[actual].sum()),
        "within_20_drives": int((error.abs() <= 20).sum()),
    }


def run_unified_walk_forward_backtest(
    visits: pd.DataFrame,
    calendar: pd.DataFrame,
    start_date: date,
    min_training_drives: int = 12,
    operational_events: pd.DataFrame | None = None,
):
    returning_panel = build_training_panel(visits, calendar)
    new_panel = build_new_recipient_panel(visits, calendar)

    returning_results, returning_summary, _ = run_walk_forward_backtest(
        returning_panel,
        start_date=start_date,
        min_training_drives=min_training_drives,
        operational_events=operational_events,
    )
    new_results, new_summary = walk_forward_new_recipient_backtest(
        new_panel,
        start_date=start_date,
        min_training_drives=min_training_drives,
        operational_events=operational_events,
    )
    combined = combine_component_results(returning_results, new_results, new_panel)

    if "actual_reconciliation_difference" in combined.columns:
        mismatches = combined.loc[
            combined["actual_reconciliation_difference"] != 0,
            ["date", "actual_returners", "actual_new_recipients",
             "actual_total", "attendance", "actual_reconciliation_difference"],
        ]
        if not mismatches.empty:
            raise ValueError(
                "Returning + first-observed recipient actuals do not reconcile "
                f"to total drive attendance: {mismatches.to_dict('records')[:5]}"
            )

    summary = {
        "method": "aligned expanding-window component backtests",
        "start_date": start_date.isoformat(),
        "minimum_training_drives": int(min_training_drives),
        "returning_model": returning_summary["model"],
        "new_recipient_model": new_summary,
        "combined_total": _metrics(combined, "predicted_total", "actual_total"),
        "combined_total_with_seasonal_new_recipient_baseline": _metrics(
            combined, "baseline_predicted_total", "actual_total"
        ),
        "actual_reconciliation": "passed",
        "interpretation": (
            "Total attendance is the sum of known-recipient returns and recipients "
            "first observed in the available export on that core drive. The latter "
            "does not necessarily mean first-ever Seva attendance."
        ),
        "operational_events": (
            "Event flags are evaluation annotations, not predictors. A single "
            "documented reminder outage is insufficient to estimate a stable effect."
        ),
    }
    return combined, summary


def main():
    parser = argparse.ArgumentParser(
        description="Backtest returning, first-observed and total Seva attendance."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", default="config/drive_calendar.yaml")
    parser.add_argument("--calendar-overrides", default="config/drive_calendar_overrides.csv")
    parser.add_argument("--operational-events", default="config/operational_events.csv")
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--min-training-drives", type=int, default=12)
    parser.add_argument("--drive-output", default="outputs/unified_walk_forward_drives.csv")
    parser.add_argument("--summary-output", default="outputs/unified_walk_forward_summary.json")
    args = parser.parse_args()

    visits = load_visits_chunked(args.data)
    config = load_config(args.config)
    overrides = load_overrides(args.calendar_overrides) if args.calendar_overrides else None
    calendar = infer_core_calendar(visits, config, overrides)
    events = load_operational_events(args.operational_events)

    drives, summary = run_unified_walk_forward_backtest(
        visits=visits,
        calendar=calendar,
        start_date=date.fromisoformat(args.start_date),
        min_training_drives=args.min_training_drives,
        operational_events=events,
    )
    Path(args.drive_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_output).parent.mkdir(parents=True, exist_ok=True)
    drives.to_csv(args.drive_output, index=False)
    Path(args.summary_output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(drives.to_string(index=False))


if __name__ == "__main__":
    main()
