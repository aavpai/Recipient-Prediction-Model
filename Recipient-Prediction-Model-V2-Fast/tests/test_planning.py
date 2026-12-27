from datetime import date, timedelta
import os
import re
import uuid

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from seva_model import planning
from seva_model.calendar import future_drive_meta
from seva_model.total_accuracy import ACTIVE_FEATURES, CONTEXT_FEATURES, build_total_features


def synthetic_data():
    cfg = {"core_drive_weekday": "Saturday", "core_drives_per_month": 2,
           "special_overlays": {
               "toy": {"month": 4, "drive_position": 1},
               "backpack": {"month": 7, "drive_position": 2},
               "thanksgiving": {"month": 11, "drive_position": 2},
               "christmas": {"month": 12, "drive_position": 2},
           }}
    dates = [date(2024, m, d) for m in range(1, 13) for d in (7, 21)]
    dates += [date(2025, 1, 7), date(2025, 1, 21)]
    rows = []
    for i, d in enumerate(dates):
        guests = [f"test-{j}" for j in range(36) if (i+j)%3 != 0] + [f"new-{i}-{j}" for j in range(3+i%2)]
        rows.extend({"guest_id": gid, "date": d, "total_individuals": 3,
                     "kids": 1, "adults": 2, "seniors": 0, "homeless": 0,
                     "visit_id": f"{i}-{gid}", "outreach_name": "synthetic"}
                    for gid in guests)
    visits = pd.DataFrame(rows)
    overrides = pd.DataFrame({"date": dates, "position": [1+i%2 for i in range(len(dates))]})
    return visits, planning.confirmed_calendar(visits, cfg, overrides), cfg, overrides, dates


def test_future_context_matches_historical_features_and_has_unknown_outcome():
    visits, cal, cfg, overrides, dates = synthetic_data()
    observed = build_total_features(visits, cal).iloc[-1]
    prior = visits.loc[visits["date"] < dates[-1]]
    future = build_total_features(prior, cal.iloc[:-1], future_drive_meta(dates[-1], 2, cfg)).iloc[-1]
    for name in set(ACTIVE_FEATURES + CONTEXT_FEATURES):
        assert future[name] == pytest.approx(observed[name])
    assert pd.isna(future["actual_total"])
    assert pd.isna(future["new_recipients"])


def test_fingerprint_and_future_real_model(tmp_path):
    visits, cal, cfg, overrides, dates = synthetic_data()
    with threadpool_limits(limits=1):
        bundle = planning.fit_planning_bundle(visits, cal)
        path = tmp_path / "trusted.joblib"
        planning.write_bundle(bundle, path)
        assert path.stat().st_mode & 0o777 == 0o600
        with pytest.raises(ValueError, match="overwrite"):
            planning.write_bundle(bundle, path)
        loaded = planning.load_bundle(path)
        result = planning.forecast_planning(loaded, visits, cal, future_drive_meta(date(2025, 2, 7), 1, cfg))
    assert result["base_total"] == pytest.approx((result["contextual_returners"] + result["seasonal_new"] + result["direct_total"]) / 2)
    assert result["planning_capacity"] >= result["expected_total"] + 30
    assert result["reference_total"] >= 0
    assert "guest_id" not in result
    assert planning.snapshot_fingerprint(visits.iloc[::-1], cal.iloc[::-1]) == bundle["snapshot"]
    changed = visits.copy()
    changed.loc[0, "kids"] = 0
    with pytest.raises(ValueError, match="stale"):
        planning.forecast_planning(loaded, changed, cal, future_drive_meta(date(2025, 2, 7), 1, cfg))
    with pytest.raises(ValueError, match="follow"):
        planning.forecast_planning(loaded, visits, cal, future_drive_meta(dates[-1], 2, cfg))


def test_unregistered_latest_drive_and_wrong_calendar_position_rejected():
    visits, cal, cfg, overrides, dates = synthetic_data()
    extra = visits.iloc[[0]].copy()
    extra["date"] = date(2025, 2, 1)  # Saturday after last confirmed drive
    with pytest.raises(ValueError, match="unclassified later"):
        planning.confirmed_calendar(pd.concat([visits, extra]), cfg, overrides)
    conflicting = pd.concat([overrides, pd.DataFrame({"date": [dates[0]], "position": [2]})])
    with pytest.raises(ValueError, match="Conflicting"):
        planning.confirmed_calendar(visits, cfg, conflicting)


def test_calibration_provenance_reserve_and_metrics():
    rows = [
        {"date": str(date(2025, 1, 1)+timedelta(days=i)), "position": 1+i%2,
         "base_total": 100., "expected_total": 100., "actual_total": 160 if i in (10, 11) else 100,
         "source": "historical development"}
        for i in range(12)
    ]
    revision = {**rows[-1], "actual_total": 140, "source": "prospective"}
    actual = planning.calibration_rows(rows, [revision], date(2025, 2, 1))
    assert len(actual) == 12
    result = planning.apply_planning_calibration(100., 1, actual)
    assert result["reserve"] >= 40
    assert result["prospective_count"] == 1
    assert result["expected_total"] > 100
    with pytest.raises(ValueError, match="Minimum"):
        planning.apply_planning_calibration(100, 1, actual, 0)
    records = [{"model_version": planning.VERSION, "actual_total": 120, "position_mismatch": False,
                "payload": {"expected_total": 100., "reference_total": 90., "planning_capacity": 110}}]
    metrics = planning.evaluation_metrics(records)
    assert metrics == {"n": 1, "mae": 20., "reference_mae": 30., "underpredictions": 1, "capacity_shortfalls": 1}


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="Requires disposable PostgreSQL test service")
def test_planning_ledger_write_once_and_auto_actuals(monkeypatch):
    import psycopg
    from psycopg.rows import dict_row
    from psycopg import sql
    from seva_model import storage, planning_storage
    # Use a new random schema; never reset any existing history.
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    schema = "plan_test_" + uuid.uuid4().hex
    with psycopg.connect(url) as root:
        root.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        monkeypatch.setattr(storage, "_connect", lambda: psycopg.connect(url, row_factory=dict_row, options=f"-c search_path={schema}"))
        visits, cal, cfg, overrides, _ = synthetic_data()
        storage.initialize_history(visits, cal, "synthetic")
        target = planning.planning_today() + timedelta(days=2)
        payload = {"drive_date": str(target), "position": 1, "version": planning.VERSION,
                   "snapshot": planning.snapshot_fingerprint(visits, cal),
                   "base_total": 50., "expected_total": 50., "reference_total": 55.,
                   "planning_capacity": 80}
        assert planning_storage.record_forecast(payload, cfg, overrides)["expected_total"] == 50.
        assert planning_storage.record_forecast({**payload, "expected_total": 99.}, cfg, overrides)["expected_total"] == 50.
        with pytest.raises(ValueError, match="different position"):
            planning_storage.record_forecast({**payload, "position": 2}, cfg, overrides)
        with pytest.raises(ValueError, match="strictly before"):
            planning_storage.record_forecast({**payload, "drive_date": str(planning.planning_today())}, cfg, overrides)
        with pytest.raises(ValueError, match="History changed"):
            planning_storage.record_forecast({**payload, "drive_date": str(target+timedelta(days=1)), "snapshot": "wrong"}, cfg, overrides)
        rows = planning_storage.fetch_forecasts()
        assert len(rows) == 1 and rows[0]["actual_total"] is None
        # Synthetic only: simulate time-passage with a separate historically issued
        # fixture, then verify actual derives from completed private drive history.
        past = planning.planning_today() - timedelta(days=1)
        with storage._connect() as conn:
            from psycopg.types.json import Jsonb
            past_payload = {**payload, "drive_date": str(past)}
            conn.execute("INSERT INTO planning_forecasts(drive_date,position,issued_at,model_version,snapshot_sha256,payload) VALUES (%s,1,%s::date - interval '1 day',%s,%s,%s)", (past,past,planning.VERSION,payload["snapshot"],Jsonb(past_payload)))
        completed = visits.iloc[:3].copy()
        completed["date"] = past
        storage.apply_drive(completed, future_drive_meta(past, 1, cfg), "completed")
        rows = planning_storage.fetch_forecasts()
        assert rows[0]["actual_total"] == 3
        assert planning.evaluation_metrics(rows)["n"] == 1
    finally:
        with psycopg.connect(url) as root:
            root.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_dashboard_is_opt_in_and_auth_protected(monkeypatch):
    import webapp
    from seva_model import planning_storage
    monkeypatch.setattr(webapp, "AUTH_READY", True)
    monkeypatch.setattr(webapp.app, "secret_key", "synthetic-test-secret")
    monkeypatch.setitem(webapp.app.config, "SESSION_COOKIE_SECURE", False)
    monkeypatch.delenv("SEVA_EXPERIMENTAL_PLANNING", raising=False)
    client = webapp.app.test_client()
    assert client.get("/planning").status_code == 302
    with client.session_transaction() as session:
        session["authenticated"] = True
    assert client.get("/planning").status_code == 404
    monkeypatch.setenv("SEVA_EXPERIMENTAL_PLANNING", "true")
    monkeypatch.setenv("SEVA_PLANNING_MODEL_PATH", "/private/synthetic.joblib")
    monkeypatch.setattr(webapp.storage, "is_configured", lambda: True)
    monkeypatch.setattr(planning_storage, "fetch_forecasts", lambda: [])
    assert client.get("/planning").status_code == 200
    html = client.get("/planning").get_data(as_text=True)
    assert "Generate and record" in html
    assert client.post("/planning", data={}).status_code == 400  # CSRF required
    token = re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)
    response = client.post("/planning", data={"csrf_token": token, "drive_date": str(planning.planning_today()), "drive_position": "1"})
    assert response.status_code == 400
    assert "future distribution date" in response.get_data(as_text=True)
