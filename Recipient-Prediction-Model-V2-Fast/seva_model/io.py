from __future__ import annotations

from pathlib import Path
from typing import IO

import pandas as pd

REQUIRED_COLUMNS = [
    "Visit ID", "Outreach on", "Guest ID", "Tracking Method",
    "Total Individuals", "0 to 17", "18 to 61", "62+", "Homeless",
]
OPTIONAL_COLUMNS = ["Outreach Name"]
NORMALIZED_COLUMNS = [
    "visit_id", "guest_id", "date", "outreach_name", "total_individuals",
    "kids", "adults", "seniors", "homeless",
]


def _read_options():
    wanted = set(REQUIRED_COLUMNS + OPTIONAL_COLUMNS)
    return {
        "dtype": str,
        "keep_default_na": False,
        "usecols": lambda column: column in wanted,
        "low_memory": False,
    }


def load_raw_export(path: str | Path | IO[bytes]) -> pd.DataFrame:
    """Read only fields used by the forecasting pipeline, never PII columns."""
    df = pd.read_csv(path, **_read_options())
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df


def collapse_to_visits(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate tracking rows into one recipient-date attendance."""
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    needed = REQUIRED_COLUMNS + OPTIONAL_COLUMNS
    df = raw.loc[:, [column for column in needed if column in raw.columns]].copy()
    if "Outreach Name" not in df.columns:
        df["Outreach Name"] = ""
    df["date"] = pd.to_datetime(df["Outreach on"], errors="raise").dt.date

    numeric_columns = ["Total Individuals", "0 to 17", "18 to 61", "62+"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype("int32")

    df["homeless"] = df["Homeless"].str.strip().str.lower().eq("yes").astype("int8")
    rename_map = {
        "Guest ID": "guest_id", "Visit ID": "visit_id",
        "Outreach Name": "outreach_name", "Total Individuals": "total_individuals",
        "0 to 17": "kids", "18 to 61": "adults", "62+": "seniors",
    }
    visits = (
        df.sort_values(["Visit ID", "Tracking Method"], kind="mergesort")
        .drop_duplicates(subset=["Visit ID"], keep="first")
        .rename(columns=rename_map)
    )
    visits = visits.loc[:, NORMALIZED_COLUMNS]
    return (
        visits.sort_values(["guest_id", "date", "visit_id"], kind="mergesort")
        .drop_duplicates(subset=["guest_id", "date"], keep="last")
        .reset_index(drop=True)
    )


def load_visit_export(path: str | Path | IO[bytes], chunksize: int = 5000) -> pd.DataFrame:
    """Stream a large Guest Visit CSV and return normalized deduplicated visits.

    Each chunk is reduced immediately to the nine model fields and one row per
    recipient/date. A final global deduplication handles Visit IDs whose duplicate
    tracking rows happen to cross chunk boundaries.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be positive.")
    reader = pd.read_csv(path, chunksize=chunksize, **_read_options())
    reduced_chunks: list[pd.DataFrame] = []
    saw_chunk = False

    for raw_chunk in reader:
        saw_chunk = True
        reduced = collapse_to_visits(raw_chunk)
        if not reduced.empty:
            reduced_chunks.append(reduced)
        del raw_chunk

    if not saw_chunk:
        raise ValueError("The uploaded CSV is empty.")
    if not reduced_chunks:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)

    visits = pd.concat(reduced_chunks, ignore_index=True)
    visits = (
        visits.sort_values(["visit_id", "guest_id", "date"], kind="mergesort")
        .drop_duplicates(subset=["visit_id"], keep="first")
        .sort_values(["guest_id", "date", "visit_id"], kind="mergesort")
        .drop_duplicates(subset=["guest_id", "date"], keep="last")
        .reset_index(drop=True)
    )
    return visits
