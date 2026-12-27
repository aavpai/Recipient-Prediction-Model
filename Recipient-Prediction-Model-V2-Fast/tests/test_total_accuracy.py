from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from seva_model.calendar import future_drive_meta
from seva_model.total_accuracy import (
    ACTIVE_FEATURES, RATE_FEATURES, CANDIDATES, build_total_features,
    correct_total_bias, join_candidates, join_contextual, summarize_total,
    walk_forward_direct,
)


def synthetic_history():
    config = {"special_overlays": {
        "toy": {"month": 4, "drive_position": 1},
        "backpack": {"month": 7, "drive_position": 2},
        "thanksgiving": {"month": 11, "drive_position": 2},
        "christmas": {"month": 12, "drive_position": 2},
    }}
    dates = [date(y, m, d) for y, months in [(2024, range(1, 13)), (2025, range(1, 3))]
             for m in months for d in (7, 21)]
    schedule = pd.DataFrame([
        {**future_drive_meta(d, 1 + i % 2, config), "calendar_source": "override"}
        for i, d in enumerate(dates)
    ])
    rows = []
    for i, d in enumerate(dates):
        guests = [f"known-{j}" for j in range(45) if (i + j) % 3 != 0]
        guests += [f"new-{i}-{j}" for j in range(3 + i % 4)]
        for g in guests:
            rows.append({"date": d, "guest_id": g, "total_individuals": 3,
                         "kids": 1, "adults": 2, "seniors": 0, "homeless": 0})
    return pd.DataFrame(rows), schedule, dates


def test_current_or_future_visits_do_not_change_prior_context():
    visits, schedule, dates = synthetic_history()
    initial = build_total_features(visits, schedule)
    cut = dates[24]
    more = pd.DataFrame([{"date": cut, "guest_id": "new-future-A"},
                         {"date": dates[25], "guest_id": "new-future-B"}])
    revised = build_total_features(pd.concat([visits, more], ignore_index=True), schedule)
    cols = list(dict.fromkeys(ACTIVE_FEATURES + RATE_FEATURES + ["seasonal_trend", "seasonal_active_ratio"]))
    # A change on the test drive is an outcome, not a feature.
    pd.testing.assert_frame_equal(initial.loc[:24, cols], revised.loc[:24, cols])
    assert revised.loc[24, "actual_total"] == initial.loc[24, "actual_total"] + 1
    assert revised.loc[25, "active90"] == initial.loc[25, "active90"] + 1
    assert "guest_id" not in initial
    schedule.loc[0, "calendar_source"] = "inferred"
    with pytest.raises(ValueError, match="calendar overrides"):
        build_total_features(visits, schedule)


def test_direct_estimators_real_walk_forward_and_unsorted_rejection():
    visits, calendar, dates = synthetic_history()
    panel = build_total_features(visits, calendar)
    direct = walk_forward_direct(panel, dates[24])
    assert direct["date"].tolist() == dates[24:]
    assert direct["training_through"].tolist() == dates[23:-1]
    assert np.isfinite(direct["ridge_active30_recent365"]).all()
    assert np.isfinite(direct["median_active"]).all()
    assert np.array_equal(direct["actual_total"], panel.loc[24:, "actual_total"])
    with pytest.raises(ValueError, match="chronological"):
        walk_forward_direct(panel.iloc[::-1], dates[24])


def synthetic_forecasts():
    dates = [date(2025, 1, 7), date(2025, 1, 21), date(2026, 1, 7), date(2026, 1, 21)]
    direct = pd.DataFrame({
        "date": dates, "training_through": [date(2024, 12, 21), *dates[:3]],
        "position": [1, 2, 1, 2],
        "actual_total": [110, 120, 130, 140],
        "actual_returners": [100, 110, 120, 130],
        "actual_new_recipients": [10, 10, 10, 10],
        "ridge_active10": [120, 130, 140, 150],
        "ridge_active30": [120, 130, 140, 150],
        "seasonal_active_ratio": [110, 120, 130, 140],
    })
    for name in CANDIDATES:
        if name not in direct:
            direct[name] = 125.
    scaler = [0., 20./4, 40./5, 60./6]
    components = pd.DataFrame({
        "date": dates, "position": direct["position"], "actual_returners": direct["actual_returners"],
        "actual_new_recipients": direct["actual_new_recipients"],
        "gradient_boosting": direct["actual_returners"] + 20,
        "boost_recent_bias": direct["actual_returners"] + 20 - np.array(scaler),
        "predicted_new_recipients": [12, 12, 12, 12],
        "baseline_predicted_new_recipients": [10, 10, 10, 10],
    })
    ctx = direct[["date", "training_through", "actual_returners"]].copy()
    ctx["contextual_returners"] = ctx["actual_returners"] + 5
    return direct, components, ctx


def test_component_and_contextual_alignment_and_selection():
    direct, comp, ctx = synthetic_forecasts()
    out = join_contextual(join_candidates(direct, comp), ctx, comp)
    assert out["component_ridge"].tolist() == [132., 142., 152., 162.]
    assert out["contextual_seasonal"].tolist() == [115., 125., 135., 145.]
    assert out.loc[0, "direct_blend_position_bias"] == out.loc[0, "component_direct_blend"]
    _, selected = summarize_total(out)
    out.loc[2:, "actual_total"] = 999
    _, changed = summarize_total(out)
    assert selected == changed
    with pytest.raises(ValueError, match="dates must match"):
        join_candidates(direct, comp.iloc[:-1])
    comp.loc[0, "boost_recent_bias"] += 1
    with pytest.raises(ValueError, match="prior-only"):
        join_candidates(direct, comp)
    ctx.loc[1, "training_through"] = date(2026, 1, 1)
    with pytest.raises(ValueError, match="cutoffs"):
        join_contextual(out, ctx, comp)


def test_bias_adjustment_is_prequential():
    direct, comp, _ = synthetic_forecasts()
    out = join_candidates(direct, comp)
    new = out.copy()
    new.loc[2, "actual_total"] = 50
    recalculated = correct_total_bias(new)
    for field in ["direct_blend_recent_bias", "direct_blend_position_bias",
                  "direct_blend_median_bias", "direct_blend_ratio"]:
        assert np.array_equal(out.loc[:2, field], recalculated.loc[:2, field])
    assert recalculated.loc[3, "direct_blend_recent_bias"] != out.loc[3, "direct_blend_recent_bias"]


def test_contextual_classifier_real_fit_uses_prior_drives():
    from threadpoolctl import threadpool_limits
    from seva_model.total_accuracy import walk_forward_contextual
    visits, calendar, dates = synthetic_history()
    aggregate = build_total_features(visits, calendar)
    with threadpool_limits(limits=1):
        result = walk_forward_contextual(visits, calendar, aggregate, dates[-2])
    assert result["date"].tolist() == dates[-2:]
    assert result["training_through"].tolist() == dates[-3:-1]
    assert np.array_equal(result["actual_returners"], aggregate.iloc[-2:]["actual_returners"])
    assert np.isfinite(result["contextual_returners"]).all()
    assert "guest_id" not in result
