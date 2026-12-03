import numpy as np
import pandas as pd
import pytest

from src.evaluation import METRIC_COLUMNS, chronological_split, compare_models, forecast_metrics
from src.preprocessing import clean_observations, to_daily
from src.reboost_forecast import (conditional_probability, event_intervals, forecast_next_event,
                                  hybrid_paths)
from src.simulation import simulate_altitude


def _events(dates):
    return pd.DataFrame({"event_date": pd.to_datetime(dates), "jump_km": 2.0})


def _sim_daily(days=365):
    clean, rep = clean_observations(simulate_altitude(days=days))
    return to_daily(clean, rep)


def test_event_intervals_are_correct():
    iv = event_intervals(_events(["2024-01-01", "2024-01-31", "2024-03-01", "2024-03-11"]))
    assert iv.tolist() == [30, 30, 10]


def test_forecast_handles_insufficient_events():
    for dates in ([], ["2024-01-01"], ["2024-01-01", "2024-02-01"]):
        fc = forecast_next_event(_events(dates), pd.Timestamp("2024-03-01"))
        assert fc["status"].startswith("insufficient")
        assert "p_within_7d" not in fc


def test_few_intervals_are_illustrative_without_probability():
    fc = forecast_next_event(_events(["2024-01-01", "2024-01-31", "2024-03-01"]), pd.Timestamp("2024-03-05"))
    assert fc["status"].startswith("illustrative")
    assert fc["p_within_30d"] is None
    assert fc["naive_next_date"] == pd.Timestamp("2024-03-31").date()


def test_conditional_probability_known_values():
    iv = pd.Series([10, 20, 30, 40])
    assert conditional_probability(iv, elapsed_days=15, horizon_days=10) == pytest.approx(1 / 3)
    assert conditional_probability(iv, elapsed_days=0, horizon_days=25) == pytest.approx(0.5)
    assert conditional_probability(iv, elapsed_days=50, horizon_days=10) is None


def test_forecast_with_enough_history():
    dates = pd.date_range("2024-01-01", periods=8, freq="30D")
    fc = forecast_next_event(_events(dates), dates[-1] + pd.Timedelta(days=20))
    assert fc["status"] == "ok" and fc["elapsed_days"] == 20
    assert fc["p_within_7d"] is None or 0 <= fc["p_within_7d"] <= 1
    assert fc["p_within_14d"] == pytest.approx(1.0)   # every interval is 30 d; 20 + 14 >= 30


def test_hybrid_paths_decay_and_jumps():
    flat = hybrid_paths(400.0, 0.1, [], [], 0, 5, n_sims=3)
    assert flat.shape == (3, 5) and flat[0].tolist() == pytest.approx([399.9, 399.8, 399.7, 399.6, 399.5])
    path = hybrid_paths(400.0, 0.1, [10], [2.0], 0, 25, n_sims=1)[0]
    assert path[8] == pytest.approx(399.1)          # day 9: no jump yet
    assert path[9] == pytest.approx(401.0)          # day 10: +2 km
    assert path[19] == pytest.approx(402.0)         # day 20: second jump


def test_chronological_split_never_overlaps():
    d = _sim_daily()
    train, test = chronological_split(d, 0.8)
    assert train.index.max() < test.index.min()
    assert len(train["altitude_km"].dropna()) == int(len(d) * 0.8)


def test_forecast_metrics_known_values():
    a, p = pd.Series([100.0, 200.0]), pd.Series([110.0, 190.0])
    m = forecast_metrics(a, p)
    assert m["MAE_km"] == pytest.approx(10) and m["RMSE_km"] == pytest.approx(10)
    assert m["MAPE_pct"] == pytest.approx(7.5)


def test_model_comparison_exports_and_uses_training_only():
    preds, metrics, info = compare_models(_sim_daily(), 0.8)
    assert list(metrics.columns) == METRIC_COLUMNS
    assert {"Persistence", "Linear trend", "Decay only", "Hybrid"} <= set(metrics["model"])
    assert info["train_end"] < info["test_start"]
    assert np.isfinite(metrics["RMSE_km"]).all()
    assert (preds["hybrid_p10"] <= preds["hybrid_p90"]).all()


def test_classical_models_when_statsmodels_installed():
    pytest.importorskip("statsmodels")
    _, metrics, info = compare_models(_sim_daily(), 0.8)
    assert "Holt (damped)" in set(metrics["model"]) and len(info["arima_order"]) == 3
