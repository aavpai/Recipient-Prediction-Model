from datetime import date
import pandas as pd

from seva_model.new_recipients import build_new_recipient_panel, add_new_recipient_features


def test_new_recipient_counts_first_observed_on_core_date_only():
    visits = pd.DataFrame([
        {"guest_id":"A", "date":date(2025,1,4)},
        {"guest_id":"A", "date":date(2025,1,18)},
        {"guest_id":"B", "date":date(2025,1,18)},
        {"guest_id":"C", "date":date(2025,1,20)},
        {"guest_id":"C", "date":date(2025,2,1)},
    ])
    calendar = pd.DataFrame([
        {"date":date(2025,1,4),"position":1,"second_drive":0,"toy":0,"backpack":0,"thanksgiving":0,"christmas":0},
        {"date":date(2025,1,18),"position":2,"second_drive":1,"toy":0,"backpack":0,"thanksgiving":0,"christmas":0},
        {"date":date(2025,2,1),"position":1,"second_drive":0,"toy":0,"backpack":0,"thanksgiving":0,"christmas":0},
    ])
    panel = build_new_recipient_panel(visits, calendar)
    assert panel["new_recipients"].tolist() == [1,1,0]


def test_new_recipient_lags_only_use_previous_drives():
    panel = pd.DataFrame([
        {"date":date(2025,1,4),"position":1,"new_recipients":10},
        {"date":date(2025,1,18),"position":2,"new_recipients":20},
        {"date":date(2025,2,1),"position":1,"new_recipients":30},
    ])
    out = add_new_recipient_features(panel)
    assert pd.isna(out.loc[0,"new_lag_1"])
    assert out.loc[1,"new_lag_1"] == 10
    assert out.loc[2,"new_lag_1"] == 20
    assert out.loc[2,"new_lag_2"] == 10


def test_new_recipient_backtest_reports_seasonal_baseline(monkeypatch):
    import numpy as np
    from seva_model import new_recipients as module

    class ConstantModel:
        def predict(self, X):
            return np.full(len(X), 12.0)

    monkeypatch.setattr(module, "fit_new_recipient_model", lambda train, model_kind="ridge": ConstantModel())
    panel = pd.DataFrame([
        {"date":date(2023,1,7),"position":1,"new_recipients":10},
        {"date":date(2023,1,21),"position":2,"new_recipients":20},
        {"date":date(2023,2,4),"position":1,"new_recipients":15},
        {"date":date(2023,2,18),"position":2,"new_recipients":25},
        {"date":date(2023,3,4),"position":1,"new_recipients":13},
        {"date":date(2023,3,18),"position":2,"new_recipients":23},
        {"date":date(2023,4,1),"position":1,"new_recipients":14},
        {"date":date(2023,4,15),"position":2,"new_recipients":24},
        {"date":date(2023,5,6),"position":1,"new_recipients":16},
        {"date":date(2023,5,20),"position":2,"new_recipients":26},
        {"date":date(2023,6,3),"position":1,"new_recipients":17},
        {"date":date(2023,6,17),"position":2,"new_recipients":27},
        {"date":date(2024,1,6),"position":1,"new_recipients":11},
    ])
    panel["second_drive"] = (panel["position"] == 2).astype(int)
    for column in ["toy", "backpack", "thanksgiving", "christmas"]:
        panel[column] = 0
    results, summary = module.walk_forward_new_recipient_backtest(
        panel, start_date=date(2024,1,6), min_training_drives=12
    )
    assert results.iloc[0]["baseline_predicted_new_recipients"] == 10
    assert "same_month_last_year_baseline_mae" in summary
    assert "baseline_abs_error" in results.columns


def test_new_recipient_model_rejects_unknown_model_kind():
    import pytest
    from seva_model.new_recipients import fit_new_recipient_model

    train = pd.DataFrame({
        column: [float(i + 1) for i in range(12)]
        for column in ["new_recipients"] + [
            "second_drive", "toy", "backpack", "thanksgiving", "christmas",
            "month_sin", "month_cos", "year_index", "new_lag_1", "new_lag_2",
            "new_lag_3", "new_mean_3", "new_mean_6",
            "new_same_position_mean_6", "new_same_month_last_year",
        ]
    })
    with pytest.raises(ValueError, match="model_kind"):
        fit_new_recipient_model(train, model_kind="unknown")
