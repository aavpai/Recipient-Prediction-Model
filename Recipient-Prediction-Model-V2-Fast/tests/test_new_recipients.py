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
