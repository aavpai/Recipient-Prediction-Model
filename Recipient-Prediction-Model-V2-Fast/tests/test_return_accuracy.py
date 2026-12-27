from datetime import date

import numpy as np
import pandas as pd
import pytest

from seva_model.return_accuracy import (
    CANDIDATES, build_candidate_forecasts, recency_weights, summarize_candidates,
)


def sample_inputs():
    history = pd.DataFrame({
        "date": [date(2024, 12, 7), date(2024, 12, 21), date(2025, 1, 11),
                 date(2025, 1, 25), date(2026, 1, 10), date(2026, 1, 24)],
        "position": [1, 2, 1, 2, 1, 2],
        "actual_returners": [90, 110, 100, 120, 110, 130],
        "new_recipients": [10, 10, 14, 18, 11, 17],
    })
    baseline = pd.DataFrame({
        "date": history["date"].iloc[2:].tolist(),
        "position": [1, 2, 1, 2],
        "actual_returners": [100, 120, 110, 130],
        "actual_new_recipients": [14, 18, 11, 17],
        "predicted_new_recipients": [15, 15, 15, 15],
        "baseline_predicted_new_recipients": [10, 10, 14, 18],
        "training_through": history["date"].iloc[1:-1].tolist(),
        "model_predicted_returners": [130, 150, 140, 160],
    })
    challenger = baseline[["date", "training_through", "actual_returners", "model_predicted_returners"]].copy()
    challenger["baseline_predicted_returners"] = [100, 100, 100, 100]
    return baseline, history, challenger


def test_candidates_use_only_earlier_errors_and_attendance():
    base, history, challenger = sample_inputs()
    original = build_candidate_forecasts(base, history, challenger, challenger, challenger)
    # Change 2026-01-10's outcome everywhere, not any forecast.
    base.loc[2, "actual_returners"] = 20
    history.loc[4, "actual_returners"] = 20
    challenger.loc[2, "actual_returners"] = 20
    changed = build_candidate_forecasts(base, history, challenger, challenger, challenger)
    pd.testing.assert_frame_equal(original.loc[:2, list(CANDIDATES)], changed.loc[:2, list(CANDIDATES)])
    assert changed.loc[3, "boost_recent_bias"] != original.loc[3, "boost_recent_bias"]
    assert original.loc[0, "boost_recent_bias"] == 130.0
    assert original.loc[2, "seasonal_returners"] == 100.0
    assert original.loc[2, "boost_recent_bias"] == 128.0
    assert "guest_id" not in original


def test_selection_is_not_changed_by_later_outcomes():
    base, history, challenger = sample_inputs()
    forecasts = build_candidate_forecasts(base, history, challenger, challenger, challenger)
    _, selected = summarize_candidates(forecasts)
    forecasts.loc[forecasts["date"] > date(2025, 12, 31), "actual_returners"] = 999
    _, revised = summarize_candidates(forecasts)
    assert revised == selected


@pytest.mark.parametrize("problem, error", [
    ("missing", "Baseline dates"),
    ("wrong_actual", "does not reconcile"),
    ("future_cutoff", "must precede"),
    ("stale_cutoff", "preceding observed"),
    ("challenger_dates", "dates or actuals"),
])
def test_rejects_incompatible_inputs(problem, error):
    base, history, challenger = sample_inputs()
    if problem == "missing":
        base = base.iloc[:-1]
    elif problem == "wrong_actual":
        base.loc[0, "actual_returners"] = 999
    elif problem == "future_cutoff":
        base.loc[0, "training_through"] = base.loc[0, "date"]
    elif problem == "stale_cutoff":
        base.loc[0, "training_through"] = date(2024, 12, 7)
    elif problem == "challenger_dates":
        challenger = challenger.iloc[:-1]
    with pytest.raises(ValueError, match=error):
        build_candidate_forecasts(base, history, challenger, challenger, challenger)


def test_recency_weighting_has_correct_half_life():
    data = pd.DataFrame({"date": [date(2024, 1, 1), date(2024, 12, 31)]})
    weights = recency_weights(data, 365)
    assert weights.mean() == pytest.approx(1)
    assert weights[0] / weights[1] == pytest.approx(.5)
    assert np.isfinite(weights).all()


def test_observed_history_counts_off_core_first_visit_as_returner():
    from seva_model.return_accuracy import observed_return_history
    visits = pd.DataFrame({
        "guest_id": ["A", "A", "B", "B", "C"],
        "date": [date(2025, 1, 11), date(2025, 1, 25), date(2025, 1, 24),
                 date(2025, 1, 25), date(2025, 1, 25)],
    })
    calendar = pd.DataFrame({
        "date": [date(2025, 1, 11), date(2025, 1, 25)],
        "position": [1, 2], "calendar_source": ["override", "override"],
    })
    history = observed_return_history(visits, calendar)
    assert history["actual_returners"].tolist() == [0, 2]
    assert history["new_recipients"].tolist() == [1, 1]
    assert "guest_id" not in history
    calendar.loc[0, "calendar_source"] = "inferred"
    with pytest.raises(ValueError, match="calendar overrides"):
        observed_return_history(visits, calendar)
