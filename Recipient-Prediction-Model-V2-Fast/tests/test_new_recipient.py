from datetime import date, timedelta
import json

import numpy as np
import pandas as pd

from seva_model.new_recipient import (
    NEW_RECIPIENT_FEATURES,
    build_future_new_recipient_features,
    build_future_new_recipient_features_from_history,
    build_new_recipient_panel,
    export_json_model,
    fit_new_recipient_model,
    predict_from_json_artifact,
    predict_new_recipients,
)


def synthetic_history(n_drives=32):
    dates = [date(2024, 1, 6) + timedelta(days=14 * i) for i in range(n_drives)]
    visits = []
    known_ids = []
    for i, d in enumerate(dates):
        for j, guest_id in enumerate(known_ids[: min(8, len(known_ids))]):
            if (i + j) % 3 == 0:
                visits.append({
                    "visit_id": f"v-{i}-{guest_id}", "guest_id": guest_id, "date": d,
                    "outreach_name": "Distribution", "total_individuals": 3,
                    "kids": 1, "adults": 2, "seniors": 0, "homeless": 0,
                })
        for j in range(2 + (i % 3)):
            guest_id = f"new-{i}-{j}"
            known_ids.append(guest_id)
            visits.append({
                "visit_id": f"v-{i}-{guest_id}", "guest_id": guest_id, "date": d,
                "outreach_name": "Distribution", "total_individuals": 4,
                "kids": 2, "adults": 2, "seniors": 0, "homeless": 0,
            })
    visits = pd.DataFrame(visits)
    calendar = pd.DataFrame([
        {
            "date": d, "position": 1 if i % 2 == 0 else 2,
            "second_drive": int(i % 2 == 1),
            "toy": int(i == 7), "backpack": int(i == 13),
            "thanksgiving": int(i == 21), "christmas": int(i == 25),
        }
        for i, d in enumerate(dates)
    ])
    calendar["special"] = calendar[["toy", "backpack", "thanksgiving", "christmas"]].max(axis=1)
    return visits, calendar


def test_new_recipient_count_is_first_observed_guest_ids_on_core_drive():
    visits, calendar = synthetic_history(10)
    panel = build_new_recipient_panel(visits, calendar, warmup_days=0)
    assert panel["new_recipients"].tolist() == [2 + (i % 3) for i in range(10)]
    assert (panel["actual_total"] == panel["actual_returning"] + panel["new_recipients"]).all()


def test_anomaly_is_downweighted_and_not_used_as_a_lag_value():
    visits, calendar = synthetic_history(10)
    anomaly_date = calendar.loc[calendar.index[5], "date"]
    anomalies = pd.DataFrame([{
        "date": anomaly_date,
        "anomaly_type": "test_anomaly",
        "new_recipient_training_weight": 0.25,
        "returning_training_weight": 1.0,
        "exclude_from_lag_features": True,
    }])
    panel = build_new_recipient_panel(visits, calendar, anomalies, warmup_days=0)
    assert panel.loc[5, "training_weight"] == 0.25
    assert panel.loc[6, "lag_new_1"] == panel.loc[4, "new_recipients"]


def test_future_features_match_database_aggregate_path_and_json_artifact(tmp_path):
    visits, calendar = synthetic_history(32)
    panel = build_new_recipient_panel(visits, calendar, warmup_days=0)
    future = date(2025, 5, 24)
    meta = {
        "date": future, "position": 2, "second_drive": 1,
        "toy": 0, "backpack": 0, "thanksgiving": 0, "christmas": 0,
    }
    from_visits = build_future_new_recipient_features(visits, calendar, meta, warmup_days=0)
    from_history = build_future_new_recipient_features_from_history(panel, meta, warmup_days=0)
    np.testing.assert_allclose(
        from_visits[NEW_RECIPIENT_FEATURES].astype(float).to_numpy(),
        from_history[NEW_RECIPIENT_FEATURES].astype(float).to_numpy(),
    )

    model = fit_new_recipient_model(panel, alpha=1.0)
    expected = predict_new_recipients(model, from_visits)
    artifact_path = tmp_path / "new-model.json"
    export_json_model(model, panel, artifact_path, alpha=1.0)
    artifact = json.loads(artifact_path.read_text())
    actual = predict_from_json_artifact(artifact, from_visits)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
