from datetime import date
import pandas as pd

from seva_model.config import special_flags
from seva_model.io import collapse_to_visits, load_raw_export, load_visits_chunked


def test_duplicate_tracking_rows_are_one_visit():
    raw = pd.DataFrame([
        {
            "Visit ID":"1", "Outreach on":"2026-01-10 10:00:00", "Guest ID":"A",
            "Tracking Method":"Pantry Food", "Total Individuals":"3", "0 to 17":"1",
            "18 to 61":"2", "62+":"0", "Homeless":"No", "Outreach Name":"Daily Distribution"
        },
        {
            "Visit ID":"1", "Outreach on":"2026-01-10 10:00:00", "Guest ID":"A",
            "Tracking Method":"TEFAP Food", "Total Individuals":"3", "0 to 17":"1",
            "18 to 61":"2", "62+":"0", "Homeless":"No", "Outreach Name":"Daily Distribution"
        },
    ])
    visits = collapse_to_visits(raw)
    assert len(visits) == 1


def test_special_overlay_rules():
    config = {
        "special_overlays": {
            "toy": {"month":4, "drive_position":1},
            "backpack": {"month":7, "drive_position":2},
            "thanksgiving": {"month":11, "drive_position":2},
            "christmas": {"month":12, "drive_position":2},
        }
    }
    assert special_flags(4,1,config)["toy"] == 1
    assert special_flags(4,2,config)["toy"] == 0
    assert special_flags(7,2,config)["backpack"] == 1



def test_csv_loader_ignores_unused_export_columns(tmp_path):
    source = pd.DataFrame([{
        "Visit ID": "100",
        "Outreach on": "2026-03-14 10:00:00",
        "Guest ID": "G-100",
        "Tracking Method": "Pantry Food",
        "Total Individuals": "4",
        "0 to 17": "2",
        "18 to 61": "2",
        "62+": "0",
        "Homeless": "No",
        "Outreach Name": "Regular Distribution",
        "Unused Administrative Notes": "not needed by the model",
    }])
    csv_path = tmp_path / "export.csv"
    source.to_csv(csv_path, index=False)

    raw = load_raw_export(csv_path)
    assert "Unused Administrative Notes" not in raw.columns
    visits = collapse_to_visits(raw)
    assert len(visits) == 1
    assert visits.iloc[0]["guest_id"] == "G-100"
    assert visits.iloc[0]["total_individuals"] == 4



def test_chunked_loader_matches_full_loader_across_chunk_boundaries(tmp_path):
    rows = [
        ["10","2026-03-14 10:00:00","A","TEFAP Food","3","1","2","0","No","Drive"],
        ["10","2026-03-14 10:00:00","A","Pantry Food","3","1","2","0","No","Drive"],
        ["2","2026-03-14 10:00:00","A","Pantry Food","4","2","2","0","No","Drive"],
        ["3","2026-03-14 10:00:00","B","Pantry Food","2","0","2","0","No","Drive"],
        ["4","2026-03-28 10:00:00","A","Pantry Food","3","1","2","0","No","Drive"],
    ]
    columns = [
        "Visit ID","Outreach on","Guest ID","Tracking Method",
        "Total Individuals","0 to 17","18 to 61","62+","Homeless","Outreach Name",
    ]
    csv_path = tmp_path / "chunked.csv"
    pd.DataFrame(rows, columns=columns).to_csv(csv_path, index=False)

    expected = collapse_to_visits(load_raw_export(csv_path)).sort_values(
        ["date","guest_id"]
    ).reset_index(drop=True)
    actual = load_visits_chunked(csv_path, chunksize=1).sort_values(
        ["date","guest_id"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(actual, expected)


def test_chunked_loader_rejects_missing_required_columns(tmp_path):
    csv_path = tmp_path / "missing.csv"
    pd.DataFrame([{"Visit ID":"1","Guest ID":"A"}]).to_csv(csv_path,index=False)
    import pytest
    with pytest.raises(ValueError, match="missing required columns"):
        load_visits_chunked(csv_path, chunksize=1)
