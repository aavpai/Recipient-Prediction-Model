from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .backtest import run_walk_forward_backtest
from .features import FEATURES
from .new_recipient import run_new_recipient_backtest


def fit_recency_weighted_return_model(
    train: pd.DataFrame,
    half_life_days: int = 90,
    anomaly_weights: pd.DataFrame | None = None,
) -> HistGradientBoostingClassifier:
    """Fit returning-recipient model with recency and event-level sample weights."""
    if train.empty:
        raise ValueError("Returning-recipient training panel is empty.")
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive.")

    data = train.copy()
    data["date"] = pd.to_datetime(data["date"]).dt.date
    cutoff = max(data["date"])
    age_days = (pd.Timestamp(cutoff) - pd.to_datetime(data["date"])).dt.days.to_numpy()
    weights = np.power(0.5, age_days / float(half_life_days))

    if anomaly_weights is not None and not anomaly_weights.empty:
        anomalies = anomaly_weights.copy()
        anomalies["date"] = pd.to_datetime(anomalies["date"]).dt.date
        for row in anomalies.to_dict("records"):
            factor = float(row.get("returning_training_weight", 1.0))
            if not 0 <= factor <= 1:
                raise ValueError("returning_training_weight must be between 0 and 1.")
            if factor != 1.0:
                weights[data["date"].to_numpy() == row["date"]] *= factor

    y = data["target"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("Returning-recipient training data must contain both classes.")

    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(data[FEATURES].astype(float).to_numpy(), y, sample_weight=weights)
    return model


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = predicted - actual
    absolute = np.abs(errors)
    return {
        "drives": int(len(actual)),
        "actual_total": float(actual.sum()),
        "predicted_total": float(predicted.sum()),
        "mae": float(absolute.mean()) if len(absolute) else None,
        "rmse": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None,
        "mean_error": float(errors.mean()) if len(errors) else None,
        "within_20": int((absolute <= 20).sum()),
    }


def combine_drive_level_forecasts(
    returning_drives: pd.DataFrame,
    new_recipient_drives: pd.DataFrame,
) -> pd.DataFrame:
    """Combine component forecasts while preserving returning/new breakdowns."""
    required_return = {
        "date", "model_predicted_returners",
        "baseline_predicted_returners", "actual_returners",
    }
    required_new = {"date", "predicted_new", "baseline_new", "actual_new"}
    missing_return = sorted(required_return - set(returning_drives.columns))
    missing_new = sorted(required_new - set(new_recipient_drives.columns))
    if missing_return or missing_new:
        raise ValueError(
            f"Missing returning columns: {missing_return}; missing new-recipient columns: {missing_new}"
        )

    combined = returning_drives[list(required_return)].merge(
        new_recipient_drives[list(required_new)],
        on="date", how="inner", validate="one_to_one",
    )
    if combined.empty:
        raise ValueError("No dates overlap between the two forecast components.")
    combined["predicted_total"] = (
        combined["model_predicted_returners"] + combined["predicted_new"]
    )
    combined["baseline_total"] = (
        combined["baseline_predicted_returners"] + combined["baseline_new"]
    )
    combined["actual_total"] = combined["actual_returners"] + combined["actual_new"]
    combined["model_total_error"] = combined["predicted_total"] - combined["actual_total"]
    combined["baseline_total_error"] = combined["baseline_total"] - combined["actual_total"]
    return combined.sort_values("date").reset_index(drop=True)


def run_integrated_walk_forward_backtest(
    returning_panel: pd.DataFrame,
    new_recipient_panel: pd.DataFrame,
    start_date: date = date(2025, 1, 1),
    min_return_training_drives: int = 12,
    min_new_training_drives: int = 18,
    recency_half_life_days: int = 90,
    new_model_alpha: float = 0.1,
    anomaly_weights: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Chronologically backtest both components and their combined total."""
    return_drives, return_summary, _ = run_walk_forward_backtest(
        returning_panel,
        start_date=start_date,
        min_training_drives=min_return_training_drives,
        model_trainer=lambda train: fit_recency_weighted_return_model(
            train,
            half_life_days=recency_half_life_days,
            anomaly_weights=anomaly_weights,
        ),
    )
    new_drives, new_summary = run_new_recipient_backtest(
        new_recipient_panel,
        start_date=start_date,
        min_training_drives=min_new_training_drives,
        alpha=new_model_alpha,
    )
    combined = combine_drive_level_forecasts(return_drives, new_drives)
    summary = {
        "method": "expanding-window integrated walk-forward validation",
        "start_date": start_date.isoformat(),
        "returning_model": return_summary["model"],
        "new_recipient_model": new_summary["model"],
        "integrated_model": _metrics(
            combined["actual_total"].to_numpy(),
            combined["predicted_total"].to_numpy(),
        ),
        "combined_baseline": _metrics(
            combined["actual_total"].to_numpy(),
            combined["baseline_total"].to_numpy(),
        ),
        "interpretation": (
            "Returning recipients are previously observed Guest IDs with a prior visit before the drive. "
            "New recipients are Guest IDs whose first observed export visit is on the drive date. "
            "This is a database-first-observed definition, not proof of first-ever Seva use."
        ),
        "privacy": "Only drive-level aggregates are exported; no Guest IDs or recipient-level predictions.",
    }
    return combined, summary
