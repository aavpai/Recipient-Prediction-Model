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
        "date", "predicted_new_recipients", "actual_new_recipients",
        "baseline_predicted_new_recipients",
    }
    if missing := sorted(required_returning - set(returning.columns)):
        raise ValueError(f"Returning results missing columns: {missing}")
    if missing := sorted(required_new - set(new.columns)):
        raise ValueError(f"New-recipient results missing columns: {missing}")

    if missing := sorted({"date", "attendance"} - set(attendance.columns)):
        raise ValueError(f"Attendance results missing columns: {missing}")

    returning = returning.copy()
    new = new.copy()
    attendance = attendance.copy()
    for frame in (returning, new, attendance):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.strftime("%Y-%m-%d")
        if frame["date"].isna().any():
            raise ValueError("Drive dates cannot be missing.")
        if frame["date"].duplicated().any():
            raise pd.errors.MergeError("Drive dates must be unique.")
    if returning.empty or new.empty:
        raise ValueError("No eligible component forecast rows.")
    ret_dates, new_dates = set(returning["date"]), set(new["date"])
    if ret_dates != new_dates:
        raise ValueError(
            f"Component forecast dates differ: returning-only={sorted(ret_dates - new_dates)}, "
            f"new-only={sorted(new_dates - ret_dates)}. Check training eligibility or move the start date later."
        )
    if missing_dates := ret_dates - set(attendance["date"]):
        raise ValueError(f"Missing observed attendance dates: {sorted(missing_dates)}.")
    for frame, fields in (
        (returning, required_returning - {"date"}),
        (new, required_new - {"date"}),
        (attendance, {"attendance"}),
    ):
        for field in fields:
            frame[field] = pd.to_numeric(frame[field], errors="raise")
            if frame[field].isna().any() or not np.isfinite(frame[field]).all() or (frame[field] < 0).any():
                raise ValueError(f"{field} must contain finite non-negative numbers.")
            if field.startswith("actual_") or field == "attendance":
                if (frame[field] % 1 != 0).any():
                    raise ValueError(f"{field} must contain whole counts.")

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

    combined["actual_reconciliation_difference"] = (
        combined["actual_total"] - combined["attendance"]
    )
    if (combined["actual_reconciliation_difference"] != 0).any():
        dates = combined.loc[combined["actual_reconciliation_difference"] != 0, "date"].tolist()
        raise ValueError(
            f"Returning + first-observed actuals do not reconcile to observed attendance: {dates}."
        )
    return combined.sort_values("date").reset_index(drop=True)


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
    allow_inferred_calendar: bool = False,
):
    if min_training_drives < 12:
        raise ValueError("Unified backtest requires at least 12 training drives.")
    visits, calendar = visits.copy(), calendar.copy()
    for frame in (visits, calendar):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.date
        if frame["date"].isna().any():
            raise ValueError("Visit and calendar dates cannot be missing.")
    if calendar.empty or calendar["date"].duplicated().any():
        raise ValueError("Core calendar must contain unique drive dates.")
    inferred = int(calendar["calendar_source"].eq("inferred").sum()) if "calendar_source" in calendar else 0
    if inferred and not allow_inferred_calendar:
        raise ValueError(
            "Calendar contains attendance-inferred drive dates. Provide recorded calendar overrides "
            "or explicitly allow inferred dates for exploratory evaluation only."
        )
    # Verify against unique visits independently of the supplied calendar attendance field.
    observed = visits.groupby("date")["guest_id"].nunique()
    if missing_dates := set(calendar["date"]) - set(observed.index):
        raise ValueError(
            f"Calendar dates have no observed visits in this export: {sorted(missing_dates)}. "
            "Remove unobserved or future dates before evaluation."
        )
    calendar["attendance"] = calendar["date"].map(observed).astype(int)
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
        "calendar_inferred_drives": inferred,
        "calendar_evaluation": (
            "exploratory: dates selected using observed attendance" if inferred
            else "recorded or caller-supplied dates; schedule provenance not independently verified"
        ),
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
    parser.add_argument("--allow-inferred-calendar", action="store_true",
                        help="Allow retrospective attendance-selected dates for exploratory evaluation only.")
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
        allow_inferred_calendar=args.allow_inferred_calendar,
    )
    Path(args.drive_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_output).parent.mkdir(parents=True, exist_ok=True)
    drives.to_csv(args.drive_output, index=False)
    Path(args.summary_output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(drives.to_string(index=False))


if __name__ == "__main__":
    main()
