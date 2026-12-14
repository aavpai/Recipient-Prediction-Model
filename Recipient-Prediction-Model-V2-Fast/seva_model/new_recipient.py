from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


NEW_RECIPIENT_FEATURES = [
    "drive_position", "second_drive", "toy", "backpack", "thanksgiving", "christmas",
    "month_sin", "month_cos", "trend_years", "days_since_prev_core_drive",
    "lag_new_1", "mean_new_last3", "median_new_last5", "mean_new_same_position",
    "mean_new_same_special", "lag_returning_1", "mean_returning_last3",
    "lag_total_1", "mean_total_last3",
]


def _safe_mean(values, fallback=0.0):
    return float(np.mean(values)) if values else float(fallback)


def _anomaly_map(anomalies):
    if anomalies is None or anomalies.empty:
        return {}
    frame = anomalies.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    return {row["date"]: row for row in frame.to_dict("records")}


def build_new_recipient_panel(
    visits: pd.DataFrame,
    core_calendar: pd.DataFrame,
    anomalies: pd.DataFrame | None = None,
    warmup_days: int = 180,
) -> pd.DataFrame:
    """Build one aggregate row per core drive; new means first observed in export."""
    if visits.empty or core_calendar.empty:
        raise ValueError("Visits and core-drive calendar must both be non-empty.")

    data = visits.copy()
    data["date"] = pd.to_datetime(data["date"]).dt.date
    calendar = core_calendar.copy()
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.date
    calendar = calendar.sort_values("date").reset_index(drop=True)
    anomaly_by_date = _anomaly_map(anomalies)

    first_seen = data.groupby("guest_id")["date"].min().to_dict()
    first_seen = {str(k): v for k, v in first_seen.items()}
    attendees_by_date = {
        d: set(g["guest_id"].astype(str))
        for d, g in data.groupby("date", sort=True)
    }

    first_core_date = calendar["date"].min()
    eligible_from = first_core_date + timedelta(days=warmup_days)
    history, rows = [], []
    previous_date = None
    special_names = ["toy", "backpack", "thanksgiving", "christmas"]

    for drive in calendar.to_dict("records"):
        d = drive["date"]
        attendees = attendees_by_date.get(d, set())
        new_count = sum(first_seen.get(gid) == d for gid in attendees)
        returning_count = sum(first_seen.get(gid, d) < d for gid in attendees)
        total_count = len(attendees)

        anomaly = anomaly_by_date.get(d, {})
        excluded = str(anomaly.get("exclude_from_lag_features", "false")).lower() in {"1", "true", "yes"}
        weight = float(anomaly.get("new_recipient_training_weight", 1.0))
        if not 0 <= weight <= 1:
            raise ValueError(f"Anomaly training weight for {d} must be between 0 and 1.")

        lag_history = [h for h in history if not h["exclude_from_lags"]]
        new_history = [h["new_count"] for h in lag_history]
        returning_history = [h["returning_count"] for h in lag_history]
        total_history = [h["total_count"] for h in lag_history]
        position = int(drive["position"])
        same_position = [h["new_count"] for h in lag_history if h["position"] == position]
        current_special = [n for n in special_names if int(drive.get(n, 0))]
        same_special = [
            h["new_count"] for h in lag_history
            if current_special and any(h.get(n, 0) for n in current_special)
        ]

        rows.append({
            "date": d,
            "drive_position": position,
            "second_drive": int(drive.get("second_drive", position == 2)),
            "toy": int(drive.get("toy", 0)),
            "backpack": int(drive.get("backpack", 0)),
            "thanksgiving": int(drive.get("thanksgiving", 0)),
            "christmas": int(drive.get("christmas", 0)),
            "month_sin": float(np.sin(2 * np.pi * d.month / 12)),
            "month_cos": float(np.cos(2 * np.pi * d.month / 12)),
            "trend_years": (d - first_core_date).days / 365.25,
            "days_since_prev_core_drive": (d - previous_date).days if previous_date else 14,
            "lag_new_1": new_history[-1] if new_history else 0.0,
            "mean_new_last3": _safe_mean(new_history[-3:]),
            "median_new_last5": float(np.median(new_history[-5:])) if new_history else 0.0,
            "mean_new_same_position": _safe_mean(same_position[-6:], _safe_mean(new_history[-3:])),
            "mean_new_same_special": _safe_mean(same_special[-4:], _safe_mean(new_history[-3:])),
            "lag_returning_1": returning_history[-1] if returning_history else 0.0,
            "mean_returning_last3": _safe_mean(returning_history[-3:]),
            "lag_total_1": total_history[-1] if total_history else 0.0,
            "mean_total_last3": _safe_mean(total_history[-3:]),
            "new_recipients": int(new_count),
            "actual_returning": int(returning_count),
            "actual_total": int(total_count),
            "training_weight": weight,
            "exclude_from_lags": bool(excluded),
            "anomaly_type": str(anomaly.get("anomaly_type", "")),
            "eligible": d >= eligible_from,
        })
        history.append({
            "date": d, "position": position, "new_count": int(new_count),
            "returning_count": int(returning_count), "total_count": int(total_count),
            "exclude_from_lags": bool(excluded),
            **{n: int(drive.get(n, 0)) for n in special_names},
        })
        previous_date = d

    return pd.DataFrame(rows)


def build_future_new_recipient_features_from_history(
    drive_history: pd.DataFrame,
    future_meta: dict,
    anomalies: pd.DataFrame | None = None,
    warmup_days: int = 180,
) -> pd.DataFrame:
    """Build one future-drive feature row from aggregate drive history (DB-safe)."""
    if drive_history.empty:
        raise ValueError("No historical core-drive aggregates are available.")
    hist = drive_history.copy()
    hist["date"] = pd.to_datetime(hist["date"]).dt.date
    hist = hist.sort_values("date").reset_index(drop=True)
    future_date = future_meta["date"]
    if isinstance(future_date, str):
        future_date = date.fromisoformat(future_date)
    if future_date <= max(hist["date"]):
        raise ValueError("Future drive date must be later than the latest imported core drive.")

    anomaly_by_date = _anomaly_map(anomalies)
    first_core_date = min(hist["date"])
    eligible_from = first_core_date + timedelta(days=warmup_days)
    if future_date < eligible_from:
        raise ValueError("Not enough historical drive history for new-recipient forecasting.")

    history = []
    for row in hist.to_dict("records"):
        d = row["date"]
        anomaly = anomaly_by_date.get(d, {})
        excluded = str(anomaly.get("exclude_from_lag_features", row.get("exclude_from_lags", False))).lower() in {"1", "true", "yes"}
        history.append({
            "date": d,
            "position": int(row.get("position", row.get("drive_position"))),
            "new_count": int(row["new_recipients"]),
            "returning_count": int(row["actual_returning"]),
            "total_count": int(row["actual_total"]),
            "exclude_from_lags": excluded,
            "toy": int(row.get("toy", 0)),
            "backpack": int(row.get("backpack", 0)),
            "thanksgiving": int(row.get("thanksgiving", 0)),
            "christmas": int(row.get("christmas", 0)),
        })

    lag = [h for h in history if h["date"] >= eligible_from and not h["exclude_from_lags"]]
    new_history = [h["new_count"] for h in lag]
    returning_history = [h["returning_count"] for h in lag]
    total_history = [h["total_count"] for h in lag]
    position = int(future_meta["position"])
    same_position = [h["new_count"] for h in lag if h["position"] == position]
    special_names = ["toy", "backpack", "thanksgiving", "christmas"]
    current_special = [n for n in special_names if int(future_meta.get(n, 0))]
    same_special = [h["new_count"] for h in lag if current_special and any(h[n] for n in current_special)]
    previous_date = max(hist["date"])

    return pd.DataFrame([{
        "date": future_date,
        "drive_position": position,
        "second_drive": int(future_meta.get("second_drive", position == 2)),
        "toy": int(future_meta.get("toy", 0)),
        "backpack": int(future_meta.get("backpack", 0)),
        "thanksgiving": int(future_meta.get("thanksgiving", 0)),
        "christmas": int(future_meta.get("christmas", 0)),
        "month_sin": float(np.sin(2 * np.pi * future_date.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * future_date.month / 12)),
        "trend_years": (future_date - first_core_date).days / 365.25,
        "days_since_prev_core_drive": (future_date - previous_date).days,
        "lag_new_1": new_history[-1] if new_history else 0.0,
        "mean_new_last3": _safe_mean(new_history[-3:]),
        "median_new_last5": float(np.median(new_history[-5:])) if new_history else 0.0,
        "mean_new_same_position": _safe_mean(same_position[-6:], _safe_mean(new_history[-3:])),
        "mean_new_same_special": _safe_mean(same_special[-4:], _safe_mean(new_history[-3:])),
        "lag_returning_1": returning_history[-1] if returning_history else 0.0,
        "mean_returning_last3": _safe_mean(returning_history[-3:]),
        "lag_total_1": total_history[-1] if total_history else 0.0,
        "mean_total_last3": _safe_mean(total_history[-3:]),
    }])


def build_future_new_recipient_features(visits, core_calendar, future_meta, anomalies=None, warmup_days=180):
    history = build_new_recipient_panel(visits, core_calendar, anomalies, warmup_days)
    return build_future_new_recipient_features_from_history(history, future_meta, anomalies, warmup_days)


def fit_new_recipient_model(panel: pd.DataFrame, alpha: float = 0.1) -> Pipeline:
    train = panel.loc[panel["eligible"].astype(bool)].copy()
    if len(train) < 12:
        raise ValueError("At least 12 eligible core drives are required for count-model fitting.")
    model = Pipeline([
        ("scale", StandardScaler()),
        ("poisson", PoissonRegressor(alpha=alpha, max_iter=1000, tol=1e-6)),
    ])
    model.fit(
        train[NEW_RECIPIENT_FEATURES].astype(float),
        train["new_recipients"].astype(float),
        poisson__sample_weight=train["training_weight"].astype(float).to_numpy(),
    )
    return model


def predict_new_recipients(model: Pipeline, rows: pd.DataFrame) -> np.ndarray:
    if rows.empty:
        return np.array([], dtype=float)
    return np.maximum(model.predict(rows[NEW_RECIPIENT_FEATURES].astype(float)), 0.0)


def predict_from_json_artifact(artifact: dict, rows: pd.DataFrame) -> np.ndarray:
    x = rows[artifact["features"]].astype(float).to_numpy()
    mean = np.asarray(artifact["scaler_mean"], dtype=float)
    scale = np.asarray(artifact["scaler_scale"], dtype=float)
    coef = np.asarray(artifact["coefficients"], dtype=float)
    linear = ((x - mean) / scale) @ coef + float(artifact["intercept"])
    return np.maximum(np.exp(np.clip(linear, -20, 20)), 0.0)


def export_json_model(model: Pipeline, panel: pd.DataFrame, path: str | Path, alpha: float = 0.1) -> dict:
    scaler, poisson = model.named_steps["scale"], model.named_steps["poisson"]
    artifact = {
        "model_type": "standardized_poisson_regression",
        "features": NEW_RECIPIENT_FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": poisson.coef_.tolist(),
        "intercept": float(poisson.intercept_),
        "alpha": float(alpha),
        "trained_through": str(max(panel.loc[panel["eligible"].astype(bool), "date"])),
        "training_drives": int(panel["eligible"].astype(bool).sum()),
        "target_definition": "Count of Guest IDs whose first observed export visit is on the core-drive date",
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def run_new_recipient_backtest(panel, start_date=date(2025, 1, 1), min_training_drives=18, alpha=0.1):
    data = panel.copy()
    data["date"] = pd.to_datetime(data["date"]).dt.date
    results = []
    for d in sorted(x for x in data["date"].unique() if x >= start_date):
        train = data.loc[(data["date"] < d) & data["eligible"].astype(bool)]
        test = data.loc[data["date"] == d]
        if len(train) < min_training_drives or test.empty:
            continue
        model = fit_new_recipient_model(train, alpha=alpha)
        prediction = float(predict_new_recipients(model, test)[0])
        actual = int(test["new_recipients"].iloc[0])
        baseline = float(test["mean_new_last3"].iloc[0])
        results.append({
            "date": d.isoformat(),
            "position": int(test["drive_position"].iloc[0]),
            "predicted_new": prediction,
            "baseline_new": baseline,
            "actual_new": actual,
            "error": prediction - actual,
            "abs_error": abs(prediction - actual),
        })
    out = pd.DataFrame(results)
    if out.empty:
        raise ValueError("No new-recipient drives were eligible for backtesting.")
    actual = out["actual_new"].to_numpy(dtype=float)
    predicted = out["predicted_new"].to_numpy(dtype=float)
    baseline = out["baseline_new"].to_numpy(dtype=float)
    metrics = lambda p: {
        "drives": int(len(actual)),
        "actual_total": float(actual.sum()),
        "predicted_total": float(p.sum()),
        "mae": float(np.abs(p - actual).mean()),
        "rmse": float(np.sqrt(np.mean((p - actual) ** 2))),
    }
    return out, {"method": "expanding-window Poisson count-model backtest", "model": metrics(predicted), "baseline": metrics(baseline)}
