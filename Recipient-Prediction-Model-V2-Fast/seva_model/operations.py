from __future__ import annotations

from pathlib import Path

import pandas as pd

EVENT_COLUMNS = [
    "date",
    "event_code",
    "reminder_status",
    "communications_outage",
    "traffic_control_failure",
    "inventory_constraint",
    "external_disruption_reported",
    "notes",
]
FLAG_COLUMNS = [
    "communications_outage",
    "traffic_control_failure",
    "inventory_constraint",
    "external_disruption_reported",
]


def load_operational_events(path: str | Path | None) -> pd.DataFrame:
    """Load event-level operating anomalies; never infer missing event status."""
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    events = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in EVENT_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError(f"Operational event register is missing columns: {missing}")
    events = events[EVENT_COLUMNS].copy()
    events["date"] = pd.to_datetime(events["date"], errors="raise").dt.date
    if events["date"].duplicated().any():
        raise ValueError("Operational event register must contain at most one row per drive date.")
    allowed = {"sent", "not_sent", "partial", "unknown"}
    invalid = sorted(set(events["reminder_status"]) - allowed)
    if invalid:
        raise ValueError(f"Invalid reminder_status values: {invalid}")
    for column in FLAG_COLUMNS:
        values = pd.to_numeric(events[column], errors="raise").astype(int)
        if not values.isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 or 1.")
        events[column] = values
    return events.sort_values("date").reset_index(drop=True)


def annotate_drive_results(
    drive_results: pd.DataFrame,
    operational_events: pd.DataFrame | None,
) -> pd.DataFrame:
    """Attach known operational context to drive-level outputs, not model features."""
    out = drive_results.copy()
    if operational_events is None or operational_events.empty:
        out["event_code"] = ""
        out["reminder_status"] = "unknown"
        for column in FLAG_COLUMNS:
            out[column] = 0
        out["operational_notes"] = ""
        return out

    events = operational_events.rename(columns={"notes": "operational_notes"})
    out["date"] = pd.to_datetime(out["date"]).dt.date
    merged = out.merge(events, on="date", how="left", validate="one_to_one")
    merged["event_code"] = merged["event_code"].fillna("")
    merged["reminder_status"] = merged["reminder_status"].fillna("unknown")
    merged["operational_notes"] = merged["operational_notes"].fillna("")
    for column in FLAG_COLUMNS:
        merged[column] = merged[column].fillna(0).astype(int)
    return merged
