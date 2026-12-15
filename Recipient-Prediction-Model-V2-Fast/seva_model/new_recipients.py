from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from .operations import annotate_drive_results

DRIVE_FEATURES = [
    "second_drive", "toy", "backpack", "thanksgiving", "christmas",
    "month_sin", "month_cos", "year_index",
    "new_lag_1", "new_lag_2", "new_lag_3", "new_mean_3",
    "new_mean_6", "new_same_position_mean_6", "new_same_month_last_year",
]


def build_new_recipient_panel(visits: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Count recipients first observed in the export on each core drive date.

    This means first observed in the available export, not necessarily a
    person's first-ever visit to Seva.
    """
    if visits.empty or calendar.empty:
        raise ValueError("Visits and core-drive calendar are required.")
    first_seen = visits.groupby("guest_id", sort=False)["date"].min().rename("first_seen")
    on_core = visits[visits["date"].isin(set(calendar["date"]))].merge(
        first_seen, left_on="guest_id", right_index=True, how="left",
        validate="many_to_one"
    )
    first_on_core = on_core[on_core["date"] == on_core["first_seen"]]
    counts = first_on_core.groupby("date")["guest_id"].nunique()
    panel = calendar.sort_values("date").copy().reset_index(drop=True)
    panel["new_recipients"] = panel["date"].map(counts).fillna(0).astype(int)
    return panel


def add_new_recipient_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.sort_values("date").copy().reset_index(drop=True)
    dts = pd.to_datetime(out["date"])
    out["month_sin"] = np.sin(2 * np.pi * dts.dt.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * dts.dt.month / 12)
    out["year_index"] = dts.dt.year - dts.dt.year.min()
    counts = out["new_recipients"].astype(float)
    for lag in (1, 2, 3):
        out[f"new_lag_{lag}"] = counts.shift(lag)
    out["new_mean_3"] = counts.shift(1).rolling(3, min_periods=1).mean()
    out["new_mean_6"] = counts.shift(1).rolling(6, min_periods=1).mean()
    out["new_same_position_mean_6"] = np.nan
    for i in range(len(out)):
        prior = out.iloc[:i]
        same = prior.loc[prior["position"] == out.loc[i, "position"], "new_recipients"].tail(6)
        if len(same):
            out.loc[i, "new_same_position_mean_6"] = float(same.mean())
    by_key = {
        (pd.Timestamp(r.date).year, pd.Timestamp(r.date).month, int(r.position)): float(r.new_recipients)
        for r in out.itertuples()
    }
    out["new_same_month_last_year"] = [
        by_key.get((pd.Timestamp(r.date).year - 1, pd.Timestamp(r.date).month, int(r.position)), np.nan)
        for r in out.itertuples()
    ]
    return out


def fit_new_recipient_model(train: pd.DataFrame, model_kind: str = "ridge"):
    """Fit a regularized drive-level count model.

    Ridge alpha=20 was selected using 2025 chronological validation and then
    evaluated on 2026. Random forest remains available as a challenger.
    """
    if len(train) < 12:
        raise ValueError("At least 12 historical drives are required.")
    X = train[DRIVE_FEATURES].replace([np.inf, -np.inf], np.nan)
    y = train["new_recipients"].astype(float)
    if model_kind == "ridge":
        estimator = Ridge(alpha=20.0)
    elif model_kind == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=120, max_depth=3, min_samples_leaf=4,
            max_features=0.8, random_state=42, n_jobs=1,
        )
    else:
        raise ValueError("model_kind must be 'ridge' or 'random_forest'.")
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        estimator,
    )
    model.fit(X, y)
    return model


def walk_forward_new_recipient_backtest(
    panel: pd.DataFrame,
    start_date=None,
    min_training_drives: int = 12,
    operational_events: pd.DataFrame | None = None,
    model_kind: str = "ridge",
):
    """One-step-ahead drive-count backtest; each drive uses only prior drives."""
    data = add_new_recipient_features(panel)
    data["date"] = pd.to_datetime(data["date"])
    rows = []
    for i, row in data.iterrows():
        if start_date is not None and row["date"].date() < pd.Timestamp(start_date).date():
            continue
        train = data.iloc[:i]
        if len(train) < min_training_drives:
            continue
        model = fit_new_recipient_model(train, model_kind=model_kind)
        prediction = max(0.0, float(model.predict(data.loc[[i], DRIVE_FEATURES])[0]))
        same_year_prediction = row["new_same_month_last_year"]
        if pd.isna(same_year_prediction):
            same_year_prediction = row["new_same_position_mean_6"]
        if pd.isna(same_year_prediction):
            same_year_prediction = float(train["new_recipients"].mean())
        baseline_prediction = max(0.0, float(same_year_prediction))
        actual = int(row["new_recipients"])
        rows.append({
            "date": row["date"].date().isoformat(),
            "position": int(row["position"]),
            "actual_new_recipients": actual,
            "predicted_new_recipients": prediction,
            "baseline_predicted_new_recipients": baseline_prediction,
            "error": prediction - actual,
            "abs_error": abs(prediction - actual),
            "baseline_error": baseline_prediction - actual,
            "baseline_abs_error": abs(baseline_prediction - actual),
            "training_drives": int(len(train)),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No eligible test drives.")
    result = annotate_drive_results(result, operational_events)
    return result, {
        "model_kind": model_kind,
        "test_drives": int(len(result)),
        "mae": float(result["abs_error"].mean()),
        "rmse": float(np.sqrt(np.mean(result["error"] ** 2))),
        "actual_total": int(result["actual_new_recipients"].sum()),
        "predicted_total": float(result["predicted_new_recipients"].sum()),
        "same_month_last_year_baseline_mae": float(result["baseline_abs_error"].mean()),
        "same_month_last_year_baseline_rmse": float(np.sqrt(np.mean(result["baseline_error"] ** 2))),
        "same_month_last_year_baseline_bias": float(result["baseline_error"].mean()),
    }
