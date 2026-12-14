import pandas as pd

from seva_model.io import collapse_to_visits, load_raw_export, load_visit_export


def _sample_rows():
    return pd.DataFrame([
        {
            "Visit ID": "1", "Outreach on": "2026-01-10 08:00:00", "Guest ID": "A",
            "Tracking Method": "Pantry Food", "Total Individuals": "3", "0 to 17": "1",
            "18 to 61": "2", "62+": "0", "Homeless": "No", "Outreach Name": "Drive",
            "First Name": "PRIVATE", "Last Name": "PRIVATE", "Address": "PRIVATE",
        },
        {
            "Visit ID": "1", "Outreach on": "2026-01-10 08:00:00", "Guest ID": "A",
            "Tracking Method": "TEFAP Food", "Total Individuals": "3", "0 to 17": "1",
            "18 to 61": "2", "62+": "0", "Homeless": "No", "Outreach Name": "Drive",
            "First Name": "PRIVATE", "Last Name": "PRIVATE", "Address": "PRIVATE",
        },
        {
            "Visit ID": "2", "Outreach on": "2026-01-10 09:00:00", "Guest ID": "A",
            "Tracking Method": "Pantry Food", "Total Individuals": "3", "0 to 17": "1",
            "18 to 61": "2", "62+": "0", "Homeless": "No", "Outreach Name": "Drive",
            "First Name": "PRIVATE", "Last Name": "PRIVATE", "Address": "PRIVATE",
        },
        {
            "Visit ID": "3", "Outreach on": "2026-01-10 09:30:00", "Guest ID": "B",
            "Tracking Method": "Pantry Food", "Total Individuals": "2", "0 to 17": "0",
            "18 to 61": "2", "62+": "0", "Homeless": "No", "Outreach Name": "Drive",
            "First Name": "PRIVATE", "Last Name": "PRIVATE", "Address": "PRIVATE",
        },
    ])


def test_chunked_loader_matches_full_normalization_when_duplicate_rows_cross_chunks(tmp_path):
    path = tmp_path / "guest-export.csv"
    _sample_rows().to_csv(path, index=False)
    expected = collapse_to_visits(load_raw_export(path))
    actual = load_visit_export(path, chunksize=1)
    expected = expected.sort_values(["guest_id", "date", "visit_id"]).reset_index(drop=True)
    actual = actual.sort_values(["guest_id", "date", "visit_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected)


def test_chunked_loader_does_not_return_name_or_address_fields(tmp_path):
    path = tmp_path / "guest-export.csv"
    _sample_rows().to_csv(path, index=False)
    visits = load_visit_export(path, chunksize=2)
    assert "First Name" not in visits.columns
    assert "Last Name" not in visits.columns
    assert "Address" not in visits.columns
    assert len(visits) == 2
