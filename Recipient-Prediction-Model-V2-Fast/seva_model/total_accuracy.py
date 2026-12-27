"""Research-only forecasts of total observed attendance on scheduled core drives.

Every feature at drive t uses only visits and realized counts before t, plus
the independently supplied schedule. No candidate is deployed by this module.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calendar import infer_core_calendar, load_overrides
from .config import load_config
from .features import FEATURES, build_training_panel
from .io import load_visits_chunked
from .return_accuracy import _checked, observed_return_history, recency_weights

CALENDAR_FEATURES = [
    "second_drive", "toy", "backpack", "thanksgiving", "christmas",
    "month_sin", "month_cos", "gap_days",
]
HISTORY_FEATURES = CALENDAR_FEATURES + [
    "previous_total", "previous_same_position", "same_position_mean3",
    "same_position_mean6", "seasonal_total",
]
ACTIVE_FEATURES = HISTORY_FEATURES + ["active30", "active90", "active180", "first_seen90"]
RATE_FEATURES = CALENDAR_FEATURES + ["previous_rate", "same_position_rate3", "seasonal_rate"]
CANDIDATES = (
    "component_ridge", "component_seasonal", "component_bias_seasonal",
    "same_position_mean3", "seasonal_total", "seasonal_trend",
    "seasonal_active_ratio", "ridge_history10", "ridge_active10",
    "ridge_active30", "median_active", "ridge_seasonal_residual",
    "ridge_active_rate", "component_direct_blend",
    "ridge_active30_recent365", "ridge_history10_recent365", "robust_ensemble",
    "mixed_new_direct_blend", "component_ridge_recent_bias", "component_seasonal_recent_bias",
    "direct_blend_recent_bias", "direct_blend_position_bias", "direct_blend_median_bias",
    "direct_blend_ratio", "ridge_active30_recent_bias",
    "contextual_ridge", "contextual_seasonal", "contextual_direct_blend",
    "contextual_blend_position_bias",
)
CONTEXT_FEATURES = [
    "previous_total", "previous_same_position", "same_position_mean3",
    "seasonal_total", "active30", "active90", "active180", "first_seen90",
]


def build_total_features(visits: pd.DataFrame, calendar: pd.DataFrame,
                         future_meta: dict | None = None) -> pd.DataFrame:
    """Actuals are independently counted; current-day visits cannot enter features."""
    visits, calendar = visits.copy(), calendar.copy()
    for frame in (visits, calendar):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.date
        if frame["date"].isna().any():
            raise ValueError("Visit and calendar dates cannot be missing.")
    if visits.empty or visits["guest_id"].isna().any():
        raise ValueError("Observed visit IDs must be present.")
    history = observed_return_history(visits, calendar)
    fields = ["date", *CALENDAR_FEATURES[:5]]
    schedule = calendar[fields]
    history = history.merge(schedule, on="date", validate="one_to_one").sort_values("date").reset_index(drop=True)
    history["actual_total"] = history["actual_returners"] + history["new_recipients"]
    if not history["position"].isin([1, 2]).all() or not history["second_drive"].eq(history["position"] - 1).all():
        raise ValueError("Invalid calendar drive position.")
    if not set(history["date"]).issubset(visits["date"]):
        raise ValueError("Calendar dates must be observed.")

    if future_meta is not None:
        upcoming = pd.Timestamp(future_meta["date"]).date()
        position = int(future_meta["position"])
        if position not in (1, 2) or upcoming <= max(visits["date"]) or upcoming <= max(history["date"]):
            raise ValueError("Future context must be after all observed visits and core drives.")
        # The future row supplies schedule information only. Its outcome remains unknown.
        future = {"date": upcoming, "position": position,
                  "actual_returners": np.nan, "new_recipients": np.nan, "actual_total": np.nan,
                  **{key: int(future_meta.get(key, 0)) for key in CALENDAR_FEATURES[:5]}}
        if future["second_drive"] != position - 1:
            raise ValueError("Invalid future drive position.")
        history = pd.concat([history, pd.DataFrame([future])], ignore_index=True)
    rows = []
    for i, row in history.iterrows():
        d = row.date
        past = history.iloc[:i]
        same = past.loc[past["position"] == row.position]
        seasonal = same.loc[same["date"].map(lambda p: p.year == d.year - 1 and p.month == d.month)]
        past_visits = visits.loc[visits["date"] < d, ["date", "guest_id"]]
        active = {
            f"active{window}": int(past_visits.loc[past_visits["date"] >= d - timedelta(days=window), "guest_id"].nunique())
            for window in (30, 90, 180)
        }
        first90 = int((past_visits.groupby("guest_id")["date"].min() >= d - timedelta(days=90)).sum())
        prior_same = same["actual_total"]
        mean3 = float(prior_same.tail(3).mean()) if len(same) else np.nan
        mean6 = float(prior_same.tail(6).mean()) if len(same) else np.nan
        seasonal_total = float(seasonal["actual_total"].iloc[-1]) if len(seasonal) else mean3
        prior_rows = pd.DataFrame(rows)
        comparable = []
        for record in rows:
            if record["position"] == row.position and record["has_last_year"]:
                comparable.append(record["actual_total"] - record["seasonal_total"])
        errors = comparable[-6:]
        trend = sum(errors) / (len(errors) + 3)
        seasonal_rate = np.nan
        ratio_forecast = seasonal_total
        previous_rate = np.nan
        same_position_rate3 = np.nan
        if not prior_rows.empty:
            rates = prior_rows["actual_total"] / prior_rows["active90"].replace(0, np.nan)
            previous_rate = float(rates.iloc[-1])
            same_position_rate3 = float(rates.loc[prior_rows["position"] == row.position].tail(3).mean())
            if len(seasonal):
                last_year = prior_rows.loc[prior_rows["date"] == seasonal["date"].iloc[-1]].iloc[0]
                if last_year.active90 > 0 and active["active90"] > 0:
                    seasonal_rate = float(last_year.actual_total / last_year.active90)
                    ratio_forecast = seasonal_total * float(np.clip(active["active90"] / last_year.active90, .5, 1.5))
        if not np.isfinite(seasonal_rate):
            seasonal_rate = same_position_rate3
        rows.append({
            **row.to_dict(), **active, "first_seen90": first90,
            "month_sin": np.sin(2 * np.pi * d.month / 12),
            "month_cos": np.cos(2 * np.pi * d.month / 12),
            "gap_days": (d - past["date"].iloc[-1]).days if len(past) else np.nan,
            "previous_total": float(past["actual_total"].iloc[-1]) if len(past) else np.nan,
            "previous_same_position": float(prior_same.iloc[-1]) if len(same) else np.nan,
            "same_position_mean3": mean3, "same_position_mean6": mean6,
            "seasonal_total": seasonal_total, "has_last_year": bool(len(seasonal)),
            "seasonal_trend": max(0., seasonal_total + trend) if np.isfinite(seasonal_total) else np.nan,
            "seasonal_active_ratio": ratio_forecast,
            "previous_rate": previous_rate, "same_position_rate3": same_position_rate3,
            "seasonal_rate": seasonal_rate,
        })
    return pd.DataFrame(rows)


def _ridge_forecast(train, test, features, alpha, target=None, recent=False):
    y = train["actual_total"] if target is None else target
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=alpha))
    kwargs = {"ridge__sample_weight": recency_weights(train, 365)} if recent else {}
    model.fit(train[features], y, **kwargs)
    return float(model.predict(test[features])[0])


def walk_forward_direct(panel: pd.DataFrame, start_date: date = date(2025, 1, 1)):
    """Direct aggregate challengers; fit each at the same chronological origin."""
    if panel.empty or panel["date"].isna().any() or panel["date"].duplicated().any() or not panel["date"].is_monotonic_increasing:
        raise ValueError("Direct panel dates must be nonempty, unique and strictly chronological.")
    panel = panel.reset_index(drop=True)
    rows = []
    for i, r in panel.iterrows():
        if r.date < start_date:
            continue
        historical = panel.iloc[:i]
        # First six drives may have incomplete lookback history.
        train = historical.iloc[6:]
        test = panel.iloc[[i]]
        if len(train) < 12:
            raise ValueError("At least 12 prior fully warmed-up drives required.")
        seasonal_train = train.loc[train["seasonal_total"].notna()]
        rate_train = train.loc[train["active90"] > 0]
        if len(seasonal_train) < 12 or len(rate_train) < 12 or r.active90 <= 0:
            raise ValueError("Insufficient preceding history for residual or rate model.")
        ridge_history = _ridge_forecast(train, test, HISTORY_FEATURES, 10)
        ridge_active = _ridge_forecast(train, test, ACTIVE_FEATURES, 10)
        ridge_active_strong = _ridge_forecast(train, test, ACTIVE_FEATURES, 30)
        median = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler(),
                               QuantileRegressor(quantile=.5, alpha=2., solver="highs"))
        median.fit(train[ACTIVE_FEATURES], train["actual_total"])
        residual = _ridge_forecast(
            seasonal_train, test, ACTIVE_FEATURES, 10,
            seasonal_train["actual_total"] - seasonal_train["seasonal_total"],
        )
        log_rate = _ridge_forecast(
            rate_train, test, RATE_FEATURES, 10,
            np.log(rate_train["actual_total"] / rate_train["active90"]),
        )
        forecasts = {
            "same_position_mean3": r.same_position_mean3,
            "seasonal_total": r.seasonal_total,
            "seasonal_trend": r.seasonal_trend,
            "seasonal_active_ratio": r.seasonal_active_ratio,
            "ridge_history10": ridge_history,
            "ridge_active10": ridge_active,
            "ridge_active30": ridge_active_strong,
            "median_active": float(median.predict(test[ACTIVE_FEATURES])[0]),
            "ridge_seasonal_residual": r.seasonal_total + residual,
            "ridge_active_rate": r.active90 * np.exp(log_rate),
            "ridge_active30_recent365": _ridge_forecast(train, test, ACTIVE_FEATURES, 30, recent=True),
            "ridge_history10_recent365": _ridge_forecast(train, test, HISTORY_FEATURES, 10, recent=True),
        }
        if not np.isfinite(list(forecasts.values())).all():
            raise ValueError("A direct candidate produced a non-finite prediction.")
        rows.append({
            "date": r.date, "position": int(r.position), "actual_total": int(r.actual_total),
            "actual_returners": int(r.actual_returners), "actual_new_recipients": int(r.new_recipients),
            "training_through": historical["date"].iloc[-1],
            **{k: max(0., float(v)) for k, v in forecasts.items()},
        })
    if not rows:
        raise ValueError("No eligible direct forecast dates.")
    return pd.DataFrame(rows)


def walk_forward_contextual(visits: pd.DataFrame, calendar: pd.DataFrame,
                            aggregate: pd.DataFrame, start_date: date = date(2025, 1, 1)):
    """Returning classifier with prior-only contextual drive features.

    Restrict tree size and increase L2 regularization because the aggregate
    context has just one distinct observation per date.
    """
    panel = build_training_panel(visits, calendar).merge(
        aggregate[["date", *CONTEXT_FEATURES]], on="date", how="left",
        validate="many_to_one", indicator=True,
    )
    if not panel["_merge"].eq("both").all():
        raise ValueError("Missing aggregate context for recipient training dates.")
    features = FEATURES + CONTEXT_FEATURES
    rows = []
    for d in sorted(panel.loc[panel["date"] >= start_date, "date"].unique()):
        train = panel.loc[panel["date"] < d]
        test = panel.loc[panel["date"] == d]
        if train["date"].nunique() < 12 or train["target"].nunique() < 2:
            raise ValueError("Insufficient contextual training history.")
        model = HistGradientBoostingClassifier(
            learning_rate=.06, max_iter=250, max_leaf_nodes=15,
            min_samples_leaf=80, l2_regularization=3., random_state=42,
        )
        model.fit(train[features].to_numpy(dtype=float), train["target"].to_numpy(dtype=int))
        probability = model.predict_proba(test[features].to_numpy(dtype=float))[:, 1]
        rows.append({
            "date": d, "training_through": train["date"].max(),
            "actual_returners": int(test["target"].sum()),
            "contextual_returners": float(probability.sum()),
        })
        print(f"Contextual model scored {d}", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def join_contextual(forecasts: pd.DataFrame, contextual: pd.DataFrame,
                    components: pd.DataFrame) -> pd.DataFrame:
    fields = {"actual_returners", "contextual_returners"}
    ctx = _checked(contextual, fields | {"date", "training_through"}, fields, "Contextual input")
    comps = _checked(
        components, {"date", "predicted_new_recipients", "baseline_predicted_new_recipients"},
        {"predicted_new_recipients", "baseline_predicted_new_recipients"}, "Component input",
    )
    out = forecasts.sort_values("date").reset_index(drop=True).copy()
    if list(ctx["date"]) != list(out["date"]) or list(comps["date"]) != list(out["date"]):
        raise ValueError("Contextual/component/direct date sets must match exactly.")
    if not np.array_equal(ctx["actual_returners"], out["actual_returners"]):
        raise ValueError("Contextual returner actuals do not reconcile.")
    cutoffs = pd.to_datetime(ctx["training_through"], errors="raise").dt.date
    if cutoffs.isna().any() or not np.array_equal(cutoffs, out["training_through"]):
        raise ValueError("Contextual training cutoffs must match direct forecast cutoffs.")
    out["contextual_ridge"] = ctx["contextual_returners"] + comps["predicted_new_recipients"]
    out["contextual_seasonal"] = ctx["contextual_returners"] + comps["baseline_predicted_new_recipients"]
    out["contextual_direct_blend"] = .5 * out["contextual_seasonal"] + .5 * out["ridge_active10"]
    for i, row in out.iterrows():
        history = out.iloc[:i]
        same = history.loc[history["position"] == row.position].tail(6)
        correction = (same["contextual_direct_blend"] - same["actual_total"]).sum() / (len(same) + 3)
        out.loc[i, "contextual_blend_position_bias"] = max(0., row.contextual_direct_blend - correction)
    return out


def join_candidates(direct: pd.DataFrame, components: pd.DataFrame) -> pd.DataFrame:
    """Reconcile supplied forecast inputs against independent actual visit counts."""
    fields = {
        "position", "actual_returners", "actual_new_recipients", "gradient_boosting",
        "boost_recent_bias", "predicted_new_recipients", "baseline_predicted_new_recipients",
    }
    comp = _checked(components, fields | {"date"}, fields, "Component input")
    exact = set(direct["date"]) == set(comp["date"])
    if not exact or direct["date"].duplicated().any():
        raise ValueError("Component forecast and direct forecast dates must match exactly.")
    if not direct["date"].is_monotonic_increasing:
        raise ValueError("Direct forecast dates must be chronological.")
    direct = direct.reset_index(drop=True)
    comp = comp.set_index("date").loc[direct["date"]].reset_index(drop=True)
    prior_errors = (comp["gradient_boosting"] - comp["actual_returners"]).shift(1)
    expected_correction = (
        comp["gradient_boosting"] - prior_errors.rolling(6, min_periods=1).sum().fillna(0.)
        / (prior_errors.rolling(6, min_periods=0).count() + 3.)
    ).clip(lower=0.)
    if not np.allclose(expected_correction, comp["boost_recent_bias"], rtol=1e-9, atol=1e-8):
        raise ValueError("Component bias correction must equal the prior-only rule.")
    for column in ("position", "actual_returners", "actual_new_recipients"):
        if not np.array_equal(comp[column], direct[column]):
            raise ValueError(f"Component {column} does not reconcile to observed history.")
    out = direct.copy()
    out["component_ridge"] = comp["gradient_boosting"].to_numpy() + comp["predicted_new_recipients"].to_numpy()
    out["component_seasonal"] = comp["gradient_boosting"].to_numpy() + comp["baseline_predicted_new_recipients"].to_numpy()
    out["component_bias_seasonal"] = comp["boost_recent_bias"].to_numpy() + comp["baseline_predicted_new_recipients"].to_numpy()
    out["component_direct_blend"] = .5 * out["component_bias_seasonal"] + .5 * out["ridge_active10"]
    out["mixed_new_direct_blend"] = (
        .5 * out["ridge_active10"] + .5 * (
            comp["boost_recent_bias"].to_numpy() + .5 * (comp["predicted_new_recipients"].to_numpy()
            + comp["baseline_predicted_new_recipients"].to_numpy())
        )
    )
    out["robust_ensemble"] = out[["component_ridge", "component_bias_seasonal",
                                  "ridge_active30", "seasonal_active_ratio"]].median(axis=1)
    return correct_total_bias(out)


def correct_total_bias(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Fixed small-window calibration rules use only prior one-step-ahead errors."""
    required = {"date", "position", "actual_total", "component_ridge",
                "component_seasonal", "component_direct_blend", "ridge_active30"}
    if missing := required - set(forecasts.columns):
        raise ValueError(f"Bias adjustment missing columns: {sorted(missing)}")
    out = _checked(forecasts, required, required - {"date"}, "Bias adjustment")
    definitions = (
        ("component_ridge_recent_bias", "component_ridge", "mean"),
        ("component_seasonal_recent_bias", "component_seasonal", "mean"),
        ("direct_blend_recent_bias", "component_direct_blend", "mean"),
        ("direct_blend_position_bias", "component_direct_blend", "position"),
        ("direct_blend_median_bias", "component_direct_blend", "median"),
        ("direct_blend_ratio", "component_direct_blend", "ratio"),
        ("ridge_active30_recent_bias", "ridge_active30", "mean"),
    )
    for i, row in out.iterrows():
        prior = out.iloc[:i]
        for name, base, method in definitions:
            hist = prior.loc[prior["position"].eq(row.position)] if method == "position" else prior
            hist = hist.tail(6)
            pred = float(row[base])
            errors = (hist[base] - hist["actual_total"]).to_numpy()
            if method == "ratio":
                ratios = (hist.loc[hist[base] > 0, "actual_total"] / hist.loc[hist[base] > 0, base]).to_numpy()
                scale = np.clip((ratios.sum() + 3.) / (len(ratios) + 3.), .5, 1.5)
                value = pred * scale
            elif method == "median":
                value = pred - np.median(np.r_[errors, np.zeros(3)])
            else:
                value = pred - errors.sum() / (len(errors) + 3.)
            out.loc[i, name] = max(0., float(value))
    return out


def summarize_total(forecasts: pd.DataFrame, selection_end: date = date(2025, 12, 31)):
    """Select by earlier MAE only, evaluate later metrics separately."""
    early = forecasts["date"] <= selection_end
    if not early.any() or early.all():
        raise ValueError("Need separate nonempty selection and later periods.")
    rows = []
    for period, frame in (
        ("selection", forecasts.loc[early]), ("later", forecasts.loc[~early]), ("all_development", forecasts),
    ):
        for name in CANDIDATES:
            error = frame[name] - frame["actual_total"]
            rows.append({
                "period": period, "candidate": name, "drives": len(frame),
                "mae": float(error.abs().mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                "bias": float(error.mean()), "within_30": int((error.abs() <= 30).sum()),
                "within_20": int((error.abs() <= 20).sum()),
            })
    metrics = pd.DataFrame(rows)
    selection = metrics.loc[metrics["period"] == "selection"].sort_values("mae", kind="stable")
    return metrics, str(selection.iloc[0]["candidate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--components", required=True, help="Aggregate return_accuracy drive CSV")
    parser.add_argument("--config", default="config/drive_calendar.yaml")
    parser.add_argument("--calendar-overrides", default="config/drive_calendar_overrides.csv")
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--selection-end", default="2025-12-31")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--contextual-results", help="Optional prior aggregate contextual forecast CSV")
    args = parser.parse_args()
    visits = load_visits_chunked(args.data)
    calendar = infer_core_calendar(visits, load_config(args.config), load_overrides(args.calendar_overrides))
    features = build_total_features(visits, calendar)
    direct = walk_forward_direct(features, date.fromisoformat(args.start_date))
    components = pd.read_csv(args.components)
    forecasts = join_candidates(direct, components)
    contextual = (pd.read_csv(args.contextual_results) if args.contextual_results else
                  walk_forward_contextual(visits, calendar, features, date.fromisoformat(args.start_date)))
    forecasts = join_contextual(forecasts, contextual, components)
    metrics, selected = summarize_total(forecasts, date.fromisoformat(args.selection_end))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(output / "total_accuracy_drives.csv", index=False)
    contextual.to_csv(output / "contextual_returner_drives.csv", index=False)
    metrics.to_csv(output / "total_accuracy_metrics.csv", index=False)
    summary = {
        "chosen_on_earlier_mae": selected, "selection_end": args.selection_end,
        "first_drive": str(forecasts.date.min()), "last_drive": str(forecasts.date.max()),
        "target_mae": 30, "evaluation": "2026 is previously inspected development data, not an independent holdout.",
        "component_input": "Supplied aggregate research CSV; its model provenance is not independently proven.",
        "contextual_input": "Supplied aggregate CSV" if args.contextual_results else "Refit in this run",
        "deployment": "Research only.",
    }
    (output / "total_accuracy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
