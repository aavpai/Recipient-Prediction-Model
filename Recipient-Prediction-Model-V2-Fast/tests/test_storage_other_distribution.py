from datetime import date
import os

import pandas as pd
import pytest

from seva_model import storage
from seva_model.calendar import future_drive_meta
from seva_model.config import load_config


pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"),
    reason="PostgreSQL integration test requires DATABASE_URL",
)


def _visit(visit_id, guest_id, day):
    return {
        "visit_id": visit_id,
        "guest_id": guest_id,
        "date": day,
        "outreach_name": "Synthetic Seva drive",
        "total_individuals": 3,
        "kids": 1,
        "adults": 2,
        "seniors": 0,
        "homeless": 0,
    }


def test_non_core_distribution_updates_history_without_creating_core_opportunity():
    with storage._connect() as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")

    d1, d2 = date(2026, 1, 10), date(2026, 1, 24)
    visits = pd.DataFrame([
        _visit("v1", "G-1", d1),
        _visit("v2", "G-1", d2),
        _visit("v3", "G-2", d2),
    ])
    calendar = pd.DataFrame([
        {"date": d1, "position": 1, "second_drive": 0, "toy": 0, "backpack": 0,
         "thanksgiving": 0, "christmas": 0, "special": 0, "calendar_source": "test"},
        {"date": d2, "position": 2, "second_drive": 1, "toy": 0, "backpack": 0,
         "thanksgiving": 0, "christmas": 0, "special": 0, "calendar_source": "test"},
    ])
    storage.initialize_history(visits, calendar, "baseline-hash")

    other_date = date(2026, 1, 28)
    other_visits = pd.DataFrame([
        _visit("v4", "G-1", other_date),
        _visit("v5", "G-3", other_date),
    ])
    imported = storage.apply_other_distribution(other_visits, other_date, "other-hash")
    assert imported["attendees"] == 2

    state_rows, _, previous_core = storage.fetch_scoring_state(date(2026, 2, 7))
    state = {row["guest_id"]: row for row in state_rows}
    assert state["G-3"]["first_date"] == other_date
    assert state["G-3"]["last_any_date"] == other_date
    assert state["G-3"]["last_core_date"] is None
    assert state["G-3"]["core_opps"] == 0
    assert state["G-3"]["all_prior_visits"] == 1
    assert previous_core == d2

    drive_history = storage.fetch_drive_history()
    assert len(drive_history) == 2
    assert int(drive_history.loc[drive_history.date == d2, "new_recipients"].iloc[0]) == 1

    config = load_config("config/drive_calendar.yaml")
    core_date = date(2026, 2, 7)
    core_meta = future_drive_meta(core_date, 1, config)
    next_drive = pd.DataFrame([
        _visit("v6", "G-1", core_date),
        _visit("v7", "G-3", core_date),
    ])
    storage.apply_drive(next_drive, core_meta, "core-hash")
    updated_history = storage.fetch_drive_history()
    new_row = updated_history.loc[updated_history.date == core_date].iloc[0]
    assert int(new_row["new_recipients"]) == 0
    assert int(new_row["actual_returning"]) == 2
