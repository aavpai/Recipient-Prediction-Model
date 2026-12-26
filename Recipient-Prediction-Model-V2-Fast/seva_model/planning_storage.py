"""Private PostgreSQL planning ledger; no individual records in forecast results."""
from __future__ import annotations

from datetime import date

import pandas as pd
from psycopg.types.json import Jsonb

from . import storage
from .planning import VERSION, confirmed_calendar, snapshot_fingerprint

SCHEMA = """
CREATE TABLE IF NOT EXISTS planning_forecasts (
    drive_date DATE PRIMARY KEY,
    position SMALLINT NOT NULL CHECK (position IN (1, 2)),
    issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_version TEXT NOT NULL,
    snapshot_sha256 TEXT NOT NULL,
    payload JSONB NOT NULL
)
"""


def ensure_schema():
    storage.ensure_schema()
    with storage._connect() as conn:
        conn.execute(SCHEMA)


def _snapshot(conn, config, overrides):
    if storage._get_meta(conn, "initialized") != "true":
        raise ValueError("Initialize private recipient history first.")
    rows = conn.execute("""
        SELECT visit_date AS date, guest_id,total_individuals,kids,adults,seniors,homeless
        FROM recipient_visits ORDER BY visit_date,guest_id
    """).fetchall()
    visits = pd.DataFrame(rows)
    if visits.empty:
        raise ValueError("No private visit history available.")
    incremental = pd.DataFrame(conn.execute("""
        SELECT drive_date AS date,position FROM core_drives
        WHERE calendar_source='incremental_upload'
        ORDER BY drive_date
    """).fetchall(), columns=["date", "position"])
    calendar = confirmed_calendar(visits, config, overrides, incremental)
    return visits, calendar


def read_planning_snapshot(config, overrides):
    # Read a single consistent view; never modify recipient history.
    with storage._connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        return _snapshot(conn, config, overrides)


def fetch_forecasts():
    ensure_schema()
    with storage._connect() as conn:
        rows = conn.execute("""
            SELECT f.drive_date, f.position, f.issued_at, f.model_version, f.payload,
                   CASE WHEN d.position=f.position AND d.drive_date <=
                        (NOW() AT TIME ZONE 'America/Los_Angeles')::date
                        THEN (SELECT COUNT(*) FROM recipient_visits v WHERE v.visit_date=f.drive_date)
                        ELSE NULL END AS actual_total,
                   CASE WHEN d.position IS NOT NULL AND d.position <> f.position
                        THEN true ELSE false END AS position_mismatch
            FROM planning_forecasts f
            LEFT JOIN core_drives d ON d.drive_date=f.drive_date
            ORDER BY f.drive_date
        """).fetchall()
    return [dict(r) for r in rows]


def prospective_calibration(forecasts, calendar):
    positions = calendar.set_index("date")["position"].to_dict()
    rows = []
    for r in forecasts:
        # Historical imports cannot retroactively create a prospective issued forecast.
        if r["model_version"] != VERSION or r["actual_total"] is None or r["position_mismatch"]:
            continue
        if positions.get(r["drive_date"]) != r["position"]:
            continue
        rows.append({"date": str(r["drive_date"]), "position": int(r["position"]),
                     "base_total": float(r["payload"]["base_total"]),
                     "expected_total": float(r["payload"]["expected_total"]),
                     "actual_total": int(r["actual_total"]), "source": "prospective"})
    return rows


def record_forecast(payload, config, overrides):
    """Record once before the distribution; lock the history only for final snapshot verification."""
    ensure_schema()
    target = date.fromisoformat(payload["drive_date"])
    position = int(payload["position"])
    with storage._connect() as conn:
        # A normal import cannot change snapshot rows between verification and insertion.
        conn.execute("LOCK TABLE recipient_visits, core_drives IN SHARE MODE")
        tomorrow_or_later = conn.execute(
            "SELECT %s::date > (NOW() AT TIME ZONE 'America/Los_Angeles')::date AS eligible",
            (target,),
        ).fetchone()["eligible"]
        if not tomorrow_or_later:
            raise ValueError("Record forecasts strictly before the local distribution date.")
        existing = conn.execute(
            "SELECT position,payload FROM planning_forecasts WHERE drive_date=%s", (target,)
        ).fetchone()
        if existing:
            if existing["position"] != position:
                raise ValueError("A different position is already recorded for this date.")
            return existing["payload"]
        visits, calendar = _snapshot(conn, config, overrides)
        if target <= max(visits["date"]) or payload["snapshot"] != snapshot_fingerprint(visits, calendar):
            raise ValueError("History changed; generate a new forecast on the current snapshot.")
        if payload["version"] != VERSION:
            raise ValueError("Incompatible planning forecast version.")
        row = conn.execute("""
            INSERT INTO planning_forecasts(drive_date,position,model_version,snapshot_sha256,payload)
            VALUES (%s,%s,%s,%s,%s) ON CONFLICT (drive_date) DO NOTHING
            RETURNING payload
        """, (target, position, VERSION, payload["snapshot"], Jsonb(payload))).fetchone()
        if row:
            return row["payload"]
        existing = conn.execute(
            "SELECT position,payload FROM planning_forecasts WHERE drive_date=%s", (target,)
        ).fetchone()
        if existing["position"] != position:
            raise ValueError("A different position is already recorded for this date.")
        return existing["payload"]
