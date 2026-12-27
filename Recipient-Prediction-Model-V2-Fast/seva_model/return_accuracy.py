"""Research-only chronological returning-recipient accuracy comparisons.

No candidate is installed in the live model. All outputs are drive aggregates.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backtest import run_walk_forward_backtest
from .calendar import infer_core_calendar, load_overrides
from .config import load_config
from .features import FEATURES, build_training_panel
from .io import load_visits_chunked
from .new_recipients import build_new_recipient_panel

INCUMBENT = "gradient_boosting"
CANDIDATES = (
    INCUMBENT,
    "seasonal_returners",
    "same_position_mean6",
    "boost_mean6_blend",
    "boost_recent_bias",
    "boost_position_bias",
    "logistic",
    "logistic_recent365",
    "boost_recent365",
    "previous_drive_rate",
)


def recency_weights(train: pd.DataFrame, half_life_days: int) -> np.ndarray:
    if half_life_days <= 0:
        raise ValueError("Half-life must be positive.")
    dates = pd.to_datetime(train["date"])
    age = (dates.max() - dates).dt.days.to_numpy()
    weights = np.exp2(-age / half_life_days)
    return weights / weights.mean()


def fit_recent_boost_returners(train: pd.DataFrame):
    """Incumbent model specification, weighting prior observations by a 365-day half-life."""
    model = HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, random_state=42,
    )
    model.fit(
        train[FEATURES].to_numpy(dtype=float),
        train["target"].to_numpy(dtype=int),
        sample_weight=recency_weights(train, 365),
    )
    return model


def fit_logistic_returners(train: pd.DataFrame, half_life_days: int | None = None):
    """Logistic challenger; optional exponential recency weights based on earlier data."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=500, tol=1e-4, solver="lbfgs"),
    )
    kwargs = {}
    if half_life_days is not None:
        kwargs["logisticregression__sample_weight"] = recency_weights(train, half_life_days)
    model.fit(
        train[FEATURES].to_numpy(dtype=float),
        train["target"].to_numpy(dtype=int),
        **kwargs,
    )
    return model


def observed_return_history(visits: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Independent observed counts, including history before the evaluation period."""
    if "calendar_source" not in calendar or calendar["calendar_source"].ne("override").any():
        raise ValueError("Research comparison requires recorded calendar overrides.")
    if calendar["date"].duplicated().any():
        raise ValueError("Calendar has duplicate dates.")
    counts = visits.groupby("date")["guest_id"].nunique()
    if not set(calendar["date"]).issubset(counts.index):
        raise ValueError("Calendar contains dates not observed in the export.")
    new = build_new_recipient_panel(visits, calendar)
    new["attendance"] = new["date"].map(counts).astype(int)
    new["actual_returners"] = new["attendance"] - new["new_recipients"]
    return new[["date", "position", "actual_returners", "new_recipients"]]


def _checked(frame: pd.DataFrame, required: set[str], numeric: set[str], label: str):
    if missing := required - set(frame.columns):
        raise ValueError(f"{label} missing columns: {sorted(missing)}")
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.date
    if out.empty or out["date"].isna().any() or out["date"].duplicated().any():
        raise ValueError(f"{label} requires nonempty unique dated rows.")
    for column in numeric:
        out[column] = pd.to_numeric(out[column], errors="raise")
        if out[column].isna().any() or not np.isfinite(out[column]).all() or (out[column] < 0).any():
            raise ValueError(f"{label}: invalid {column}")
    return out.sort_values("date").reset_index(drop=True)


def build_candidate_forecasts(
    baseline: pd.DataFrame,
    history: pd.DataFrame,
    logistic: pd.DataFrame,
    logistic_recent: pd.DataFrame,
    recent_boost: pd.DataFrame,
    start_date: date = date(2025, 1, 1),
) -> pd.DataFrame:
    """Compare fixed candidates on identical dates; corrections use past errors only."""
    numeric = {
        "actual_returners", "model_predicted_returners", "predicted_new_recipients",
        "baseline_predicted_new_recipients", "actual_new_recipients", "position",
    }
    base = _checked(baseline, {"date", "training_through"} | numeric, numeric, "Baseline")
    history = _checked(
        history, {"date", "position", "actual_returners", "new_recipients"},
        {"position", "actual_returners", "new_recipients"}, "Observed history",
    )
    expected_dates = set(history.loc[history["date"] >= start_date, "date"])
    if set(base["date"]) != expected_dates:
        raise ValueError("Baseline dates must equal all observed evaluation dates.")
    if not base["position"].isin([1, 2]).all() or not history["position"].isin([1, 2]).all():
        raise ValueError("Drive position must be 1 or 2.")
    actual = history.set_index("date").loc[base["date"]].reset_index()
    for column, observed in [
        ("actual_returners", "actual_returners"), ("actual_new_recipients", "new_recipients"),
        ("position", "position"),
    ]:
        if not np.array_equal(base[column], actual[observed]):
            raise ValueError(f"Baseline {column} does not reconcile to observed history.")
    training_through = pd.to_datetime(base["training_through"], errors="raise").dt.date
    if training_through.isna().any() or not (training_through < base["date"]).all():
        raise ValueError("Baseline training cutoffs must precede forecast dates.")
    expected_cutoffs = [max(history.loc[history["date"] < d, "date"], default=None) for d in base["date"]]
    if not np.array_equal(training_through, expected_cutoffs):
        raise ValueError("Baseline training cutoffs must equal the preceding observed drive.")

    out = base[[
        "date", "position", "actual_returners", "actual_new_recipients",
        "predicted_new_recipients", "baseline_predicted_new_recipients",
    ]].copy()
    out[INCUMBENT] = base["model_predicted_returners"]
    for label, forecasts in (
        ("logistic", logistic), ("logistic_recent365", logistic_recent),
        ("boost_recent365", recent_boost),
    ):
        fields = {"actual_returners", "model_predicted_returners", "baseline_predicted_returners"}
        f = _checked(forecasts, {"date", "training_through"} | fields, fields, label)
        if list(f["date"]) != list(base["date"]) or not np.array_equal(f["actual_returners"], base["actual_returners"]):
            raise ValueError(f"{label} dates or actuals do not match incumbent.")
        cutoffs = pd.to_datetime(f["training_through"], errors="raise").dt.date
        if cutoffs.isna().any() or not np.array_equal(cutoffs, training_through):
            raise ValueError(f"{label} training cutoffs do not match incumbent.")
        out[label] = f["model_predicted_returners"]
        if label == "logistic":
            out["previous_drive_rate"] = f["baseline_predicted_returners"]

    # Use only earlier calendar dates and earlier out-of-time residuals.
    for i, row in base.iterrows():
        prior = history.loc[history["date"] < row.date]
        same = prior.loc[prior["position"] == row.position]
        if same.empty:
            raise ValueError("No prior same-position history for benchmark.")
        recent_mean = float(same["actual_returners"].tail(6).mean())
        last_year = same.loc[same["date"].map(
            lambda d: d.year == row.date.year - 1 and d.month == row.date.month
        )]
        seasonal = float(last_year["actual_returners"].iloc[-1]) if len(last_year) else recent_mean
        preceding = base.iloc[:i]
        global_errors = (
            preceding["model_predicted_returners"] - preceding["actual_returners"]
        ).tail(6)
        pos_errors = (
            preceding.loc[preceding["position"] == row.position, "model_predicted_returners"]
            - preceding.loc[preceding["position"] == row.position, "actual_returners"]
        ).tail(6)

        # Three zero-error pseudo-observations shrink early corrections towards no change.
        pred = float(row.model_predicted_returners)
        out.loc[i, "same_position_mean6"] = recent_mean
        out.loc[i, "seasonal_returners"] = seasonal
        out.loc[i, "boost_mean6_blend"] = (pred + recent_mean) / 2
        out.loc[i, "boost_recent_bias"] = max(0.0, pred - global_errors.sum() / (len(global_errors) + 3))
        out.loc[i, "boost_position_bias"] = max(0.0, pred - pos_errors.sum() / (len(pos_errors) + 3))
    return out


def summarize_candidates(forecasts: pd.DataFrame, selection_end: date = date(2025, 12, 31)):
    """Select only on earlier evaluation dates; report later and pooled metrics separately."""
    selected_period = forecasts["date"] <= selection_end
    if not selected_period.any() or selected_period.all():
        raise ValueError("Both selection and later evaluation periods must be nonempty.")
    rows = []
    for period, frame in (
        ("selection", forecasts.loc[selected_period]),
        ("later", forecasts.loc[~selected_period]),
        ("all_development", forecasts),
    ):
        for candidate in CANDIDATES:
            residual = frame[candidate] - frame["actual_returners"]
            ridge_total = residual + frame["predicted_new_recipients"] - frame["actual_new_recipients"]
            seasonal_total = residual + frame["baseline_predicted_new_recipients"] - frame["actual_new_recipients"]
            rows.append({
                "period": period, "candidate": candidate, "drives": len(frame),
                "return_mae": float(residual.abs().mean()),
                "return_rmse": float(np.sqrt((residual ** 2).mean())),
                "return_bias": float(residual.mean()),
                "within_20": int((residual.abs() <= 20).sum()),
                "total_ridge_mae": float(ridge_total.abs().mean()),
                "total_seasonal_mae": float(seasonal_total.abs().mean()),
            })
    metrics = pd.DataFrame(rows)
    selection = metrics.loc[metrics["period"] == "selection"].sort_values(
        "return_mae", kind="stable"
    )
    return metrics, str(selection.iloc[0]["candidate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--baseline", required=True, help="Aggregate unified walk-forward drive CSV")
    parser.add_argument("--config", default="config/drive_calendar.yaml")
    parser.add_argument("--calendar-overrides", default="config/drive_calendar_overrides.csv")
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--logistic-results", help="Optional previously generated aggregate logistic drive CSV")
    parser.add_argument("--recent-logistic-results", help="Optional previously generated aggregate recency logistic drive CSV")
    parser.add_argument("--recent-boost-results", help="Optional previously generated aggregate recency boosting drive CSV")
    args = parser.parse_args()
    start = date.fromisoformat(args.start_date)
    visits = load_visits_chunked(args.data)
    calendar = infer_core_calendar(visits, load_config(args.config), load_overrides(args.calendar_overrides))
    history = observed_return_history(visits, calendar)
    panel = None
    if not args.logistic_results or not args.recent_logistic_results or not args.recent_boost_results:
        panel = build_training_panel(visits, calendar)

    def backtest(path, trainer):
        if path:
            return pd.read_csv(path)
        results, _, _ = run_walk_forward_backtest(panel, start, model_trainer=trainer)
        return results

    forecasts = build_candidate_forecasts(
        pd.read_csv(args.baseline), history,
        backtest(args.logistic_results, fit_logistic_returners),
        backtest(args.recent_logistic_results, lambda train: fit_logistic_returners(train, 365)),
        backtest(args.recent_boost_results, fit_recent_boost_returners),
        start,
    )
    metrics, selected = summarize_candidates(forecasts, date.fromisoformat(args.selection_end))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(output / "return_accuracy_drives.csv", index=False)
    metrics.to_csv(output / "return_accuracy_metrics.csv", index=False)
    summary = {
        "selected_on_earlier_return_mae": selected,
        "selection_end": args.selection_end,
        "first_drive": str(forecasts["date"].min()),
        "last_drive": str(forecasts["date"].max()),
        "evaluation": "Later development-period evidence, not an independent untouched holdout.",
        "challenger_inputs": {
            "logistic": "supplied aggregate CSV" if args.logistic_results else "refit in this run",
            "logistic_recent365": "supplied aggregate CSV" if args.recent_logistic_results else "refit in this run",
            "boost_recent365": "supplied aggregate CSV" if args.recent_boost_results else "refit in this run",
        },
        "deployment": "Research only; production model unchanged.",
    }
    (output / "return_accuracy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
