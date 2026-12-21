"""Offline training and future-only experimental attendance planning.

Trusted private model artifacts only; never load a user-uploaded pickle/joblib.
The forecast is for staffing and inventory, never recipient eligibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import date, datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calendar import future_drive_meta, infer_core_calendar, load_overrides
from .config import load_config
from .features import FEATURES, build_future_scoring_frame, build_training_panel
from .io import load_visits_chunked
from .modeling import fit_operational_model
from .new_recipients import (DRIVE_FEATURES, add_new_recipient_features,
                             build_new_recipient_panel, fit_new_recipient_model)
from .total_accuracy import ACTIVE_FEATURES, CONTEXT_FEATURES, build_total_features

VERSION = "contextual-position-blend-v1"
MIN_RESERVE = 30
VISIT_FIELDS = ["date", "guest_id", "total_individuals", "kids", "adults", "seniors", "homeless"]
CALENDAR_FIELDS = ["date", "position", "second_drive", "toy", "backpack", "thanksgiving", "christmas"]


def planning_today() -> date:
    return datetime.now(ZoneInfo("America/Los_Angeles")).date()


def confirmed_calendar(visits, config, overrides, incremental=None):
    """Use recorded overrides plus explicitly imported dates, never attendance selection."""
    if overrides is None or overrides.empty:
        raise ValueError("Provide the confirmed historical drive calendar.")
    schedule = overrides[["date", "position"]].copy()
    if incremental is not None and not incremental.empty:
        schedule = pd.concat([schedule, incremental[["date", "position"]]], ignore_index=True)
    schedule["date"] = pd.to_datetime(schedule["date"], errors="raise").dt.date
    if schedule["date"].isna().any():
        raise ValueError("Calendar dates must be present.")
    if not schedule["position"].isin([1, 2]).all():
        raise ValueError("Calendar positions must be 1 or 2.")
    if schedule.groupby("date")["position"].nunique().gt(1).any():
        raise ValueError("Conflicting confirmed positions for a drive.")
    schedule = schedule.drop_duplicates("date").sort_values("date")
    observed = set(pd.to_datetime(visits["date"]).dt.date)
    latest = max(observed)
    schedule = schedule.loc[schedule["date"] <= latest]
    if schedule.empty or not set(schedule["date"]).issubset(observed):
        raise ValueError("Confirmed calendar has missing drive visits. Verify the export.")
    # Refuse a potentially unregistered latest distribution rather than silently
    # accepting calendar overrides for only the first drive in a month.
    import calendar as weekday_calendar
    weekday = list(weekday_calendar.day_name).index(config.get("core_drive_weekday", "Saturday").title())
    if any(d > max(schedule["date"]) and d.weekday() == weekday for d in observed):
        raise ValueError("Visits on an unclassified later drive weekday; confirm and update the calendar.")
    # Explicit dates only: the existing infer function rejects/omits uncovered
    # months inconsistently, so check its result against the supplied schedule.
    cal = infer_core_calendar(visits, config, schedule)
    if set(cal["date"]) != set(schedule["date"]) or cal["calendar_source"].ne("override").any():
        raise ValueError("History has attendance-inferred dates. Confirm the calendar before planning.")
    return cal


def snapshot_fingerprint(visits, calendar) -> str:
    """Hash only model-relevant normalized values; no raw rows leave the private host."""
    digest = hashlib.sha256()
    for original, fields, order in (
        (visits, VISIT_FIELDS, ["date", "guest_id"]),
        (calendar, CALENDAR_FIELDS, ["date"]),
    ):
        f = original[fields].copy()
        f["date"] = pd.to_datetime(f["date"], errors="raise").dt.strftime("%Y-%m-%d")
        if "guest_id" in f:
            if f["guest_id"].isna().any():
                raise ValueError("Missing recipient identifiers.")
            f["guest_id"] = f["guest_id"].astype(str)
        for column in set(fields) - {"date", "guest_id"}:
            f[column] = pd.to_numeric(f[column], errors="raise").astype(int)
        if f["date"].isna().any() or f.duplicated(order).any():
            raise ValueError("Snapshot has missing or duplicate keys.")
        digest.update(f.sort_values(order).to_csv(index=False, lineterminator="\n").encode())
    return digest.hexdigest()


def load_calibration(seed, historical):
    """Historical development errors are a provisional reserve, not coverage evidence."""
    if seed is None:
        return []
    cols = ["date", "position", "training_through", "actual_total",
            "contextual_direct_blend", "contextual_blend_position_bias"]
    if not set(cols).issubset(seed.columns):
        raise ValueError("Calibration file must be total_accuracy_drives.csv.")
    f = seed[cols].copy()
    f["date"] = pd.to_datetime(f["date"], errors="raise").dt.date
    cutoff = pd.to_datetime(f["training_through"], errors="raise").dt.date
    if f["date"].isna().any() or f["date"].duplicated().any() or cutoff.isna().any() or not (cutoff < f["date"]).all():
        raise ValueError("Calibration rows need unique dates and earlier training cutoffs.")
    actual = historical.set_index("date")
    if not set(f["date"]).issubset(actual.index):
        raise ValueError("Calibration dates are missing from current history.")
    f = f.sort_values("date")
    rows = []
    for r in f.itertuples():
        if r.actual_total != actual.loc[r.date, "actual_total"] or r.position != actual.loc[r.date, "position"]:
            raise ValueError("Calibration actuals or positions do not match the snapshot.")
        previous = max((d for d in actual.index if d < r.date), default=None)
        if pd.Timestamp(r.training_through).date() != previous:
            raise ValueError("Calibration training cutoff does not match preceding drive.")
        raw, adjusted = float(r.contextual_direct_blend), float(r.contextual_blend_position_bias)
        if not np.isfinite([raw, adjusted]).all() or min(raw, adjusted) < 0:
            raise ValueError("Invalid calibration forecast.")
        same = [x for x in rows if x["position"] == int(r.position)][-6:]
        expected = max(0., raw - sum(x["base_total"] - x["actual_total"] for x in same) / (len(same) + 3))
        if not math.isclose(adjusted, expected, abs_tol=1e-6, rel_tol=1e-9):
            raise ValueError("Calibration correction fails prior-only reconciliation.")
        rows.append({"date": str(r.date), "position": int(r.position), "base_total": raw,
                     "expected_total": adjusted, "actual_total": int(r.actual_total),
                     "source": "historical development"})
    return rows


def fit_planning_bundle(visits, calendar, calibration=None):
    aggregate = build_total_features(visits, calendar)
    if len(aggregate) < 18:
        raise ValueError("Need at least 18 confirmed historical drives.")
    seed = load_calibration(calibration, aggregate)
    panel = build_training_panel(visits, calendar).merge(
        aggregate[["date", *CONTEXT_FEATURES]], on="date", validate="many_to_one")
    contextual = HistGradientBoostingClassifier(
        learning_rate=.06, max_iter=250, max_leaf_nodes=15,
        min_samples_leaf=80, l2_regularization=3., random_state=42)
    contextual.fit(panel[FEATURES + CONTEXT_FEATURES].to_numpy(dtype=float), panel["target"].to_numpy(dtype=int))
    incumbent = fit_operational_model(panel)
    direct_train = aggregate.iloc[6:]
    direct = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                           StandardScaler(), Ridge(alpha=10))
    direct.fit(direct_train[ACTIVE_FEATURES], direct_train["actual_total"])
    new = add_new_recipient_features(build_new_recipient_panel(visits, calendar))
    new_model = fit_new_recipient_model(new)
    return {"version": VERSION, "sklearn_version": sklearn.__version__,
            "snapshot": snapshot_fingerprint(visits, calendar),
            "trained_through": str(max(visits["date"])),
            "calendar_through": str(max(calendar["date"])),
            "contextual": contextual, "incumbent": incumbent, "direct": direct, "new_model": new_model,
            "seed": seed}


def write_bundle(bundle, path):
    path = Path(path).resolve()
    source = Path(__file__).resolve()
    roots = [source.parents[1], *[parent for parent in source.parents if (parent / ".git").exists()]]
    if any(path.is_relative_to(root) for root in roots):
        raise ValueError("Planning artifacts must be stored outside the repository.")
    if path.exists():
        raise ValueError("Refusing to overwrite an existing private model artifact; use a new filename.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation, readable only by the training account.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            joblib.dump(bundle, handle, compress=3)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def load_bundle(path):
    bundle = joblib.load(path)  # administrator-configured trusted file only
    if bundle.get("version") != VERSION or bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Incompatible planning model version. Train a new private artifact.")
    return bundle


def calibration_rows(seed, prospective, future_date):
    """Replace seed rows by genuine prospective records when dates overlap."""
    rows = {}
    for row in [*seed, *prospective]:
        d = date.fromisoformat(str(row["date"]))
        if d >= future_date:
            continue
        if int(row["position"]) not in (1, 2):
            raise ValueError("Invalid calibration drive position.")
        values = [row["base_total"], row["expected_total"], row["actual_total"]]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Invalid calibration counts.")
        rows[d] = row
    return [rows[d] for d in sorted(rows)]


def apply_planning_calibration(base_total, position, rows, minimum_reserve=MIN_RESERVE):
    if minimum_reserve < MIN_RESERVE:
        raise ValueError(f"Minimum contingency is {MIN_RESERVE} households.")
    if not np.isfinite(base_total) or base_total < 0:
        raise ValueError("Invalid attendance forecast.")
    same = [r for r in rows if int(r["position"]) == position][-6:]
    adjustment = sum(r["base_total"] - r["actual_total"] for r in same) / (len(same) + 3.)
    expected = max(0., base_total - adjustment)
    shortfalls = [max(0., r["actual_total"] - r["expected_total"]) for r in rows]
    # Historical empirical shortfall quantile; not a validated prediction interval.
    q90 = float(np.quantile(shortfalls, .90, method="higher")) if len(shortfalls) >= 12 else 0.
    reserve = max(minimum_reserve, math.ceil(q90 / 5) * 5)
    return {"expected_total": expected, "planning_capacity": math.ceil(expected + reserve),
            "reserve": reserve, "position_adjustment": -adjustment, "calibration_count": len(rows),
            "same_position_count": len(same),
            "prospective_count": sum(r["source"] == "prospective" for r in rows),
            "reserve_method": "historical/prospective empirical shortfalls" if len(rows) >= 12 else "minimum reserve only"}


def evaluation_metrics(records):
    eligible = [r for r in records if r["model_version"] == VERSION
                and r["actual_total"] is not None and not r["position_mismatch"]]
    if not eligible:
        return None
    errors = [r["payload"]["expected_total"] - r["actual_total"] for r in eligible]
    reference = [r["payload"]["reference_total"] - r["actual_total"] for r in eligible]
    return {"n": len(eligible), "mae": float(np.mean(np.abs(errors))),
            "reference_mae": float(np.mean(np.abs(reference))),
            "underpredictions": sum(e < 0 for e in errors),
            "capacity_shortfalls": sum(r["actual_total"] > r["payload"]["planning_capacity"] for r in eligible)}


def forecast_planning(bundle, visits, calendar, meta, prospective=(), minimum_reserve=MIN_RESERVE):
    future = meta["date"]
    if future <= max(visits["date"]):
        raise ValueError("Forecast date must follow all imported visits.")
    snapshot = snapshot_fingerprint(visits, calendar)
    if bundle.get("version") != VERSION or bundle.get("snapshot") != snapshot:
        raise ValueError("Planning model is stale or incompatible; train a fresh private artifact on the current snapshot.")
    aggregate = build_total_features(visits, calendar, future_meta=meta)
    upcoming = aggregate.iloc[[-1]]
    score = build_future_scoring_frame(visits, calendar, meta)
    if score.empty:
        raise ValueError("No previously observed households.")
    x = score[FEATURES].to_numpy(dtype=float)
    ctx = np.broadcast_to(upcoming[CONTEXT_FEATURES].to_numpy(dtype=float), (len(score), len(CONTEXT_FEATURES)))
    ret = float(bundle["contextual"].predict_proba(np.column_stack([x, ctx]))[:, 1].sum())
    incumbent = float(bundle["incumbent"].predict_proba(x)[:, 1].sum())
    direct = max(0., float(bundle["direct"].predict(upcoming[ACTIVE_FEATURES])[0]))
    new = build_new_recipient_panel(visits, calendar)
    appended = pd.concat([new, pd.DataFrame([{**meta, "new_recipients": np.nan}])], ignore_index=True)
    new_features = add_new_recipient_features(appended).iloc[[-1]]
    seasonal = new_features["new_same_month_last_year"].iloc[0]
    if pd.isna(seasonal):
        seasonal = new_features["new_same_position_mean_6"].iloc[0]
    if pd.isna(seasonal):
        seasonal = new["new_recipients"].mean()
    ridge_new = max(0., float(bundle["new_model"].predict(new_features[DRIVE_FEATURES])[0]))
    seasonal = max(0., float(seasonal))
    base = .5 * (ret + seasonal) + .5 * direct
    if not np.isfinite([ret, incumbent, direct, seasonal, ridge_new, base]).all():
        raise ValueError("Invalid model output.")
    rows = calibration_rows(bundle.get("seed", []), list(prospective), future)
    calibration = apply_planning_calibration(base, int(meta["position"]), rows, minimum_reserve)
    return {"version": VERSION, "snapshot": snapshot, "drive_date": str(future),
            "position": int(meta["position"]), "trained_through": bundle["trained_through"],
            "contextual_returners": ret, "seasonal_new": seasonal, "direct_total": direct,
            "base_total": base, "reference_total": incumbent + ridge_new,
            **calibration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Authorized private lifetime export")
    parser.add_argument("--from-db", action="store_true", help="Train offline from the configured private PostgreSQL snapshot")
    parser.add_argument("--calendar-overrides", default="config/drive_calendar_overrides.csv")
    parser.add_argument("--config", default="config/drive_calendar.yaml")
    parser.add_argument("--calibration", help="Private total_accuracy_drives.csv generated by the research CLI")
    parser.add_argument("--output", required=True, help="New private joblib artifact path (outside repository)")
    args = parser.parse_args()
    if bool(args.data) == args.from_db:
        parser.error("Choose exactly one of --data or --from-db.")
    config = load_config(args.config)
    overrides = load_overrides(args.calendar_overrides)
    if args.from_db:
        from .planning_storage import read_planning_snapshot
        visits, calendar = read_planning_snapshot(config, overrides)
    else:
        visits = load_visits_chunked(args.data)
        calendar = confirmed_calendar(visits, config, overrides)
    bundle = fit_planning_bundle(visits, calendar, pd.read_csv(args.calibration) if args.calibration else None)
    write_bundle(bundle, args.output)
    print(json.dumps({"version": VERSION, "trained_through": bundle["trained_through"],
                      "calendar_through": bundle["calendar_through"],
                      "historical_calibration_drives": len(bundle["seed"]),
                      "artifact": str(Path(args.output))}, indent=2))


if __name__ == "__main__":
    main()
