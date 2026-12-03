import numpy as np
import pandas as pd
import pytest

from src.modelling import METRIC_COLUMNS, SEASON, anomalies, seasonal_strength, train_test, weekly_series
from src.preprocessing import clean_observations, to_daily
from src.simulation import simulate_altitude


def _daily(days=4 * 365):
    clean, rep = clean_observations(simulate_altitude(days=days))
    return to_daily(clean, rep)


def test_weekly_series_interpolates_and_flags_empty_weeks():
    daily = _daily(200)
    daily.loc[daily.index[70:84], "altitude_km"] = np.nan  # two empty weeks
    wk = weekly_series(daily)
    assert wk.index.freqstr == "W-SUN"
    assert wk["altitude_km"].notna().all()
    assert (~wk["observed"]).sum() >= 1


def test_weekly_series_aligns_f107():
    daily = _daily(120)
    f107 = pd.Series(100.0, index=pd.date_range(daily.index[0], daily.index[-1], freq="D"))
    wk = weekly_series(daily, f107)
    assert (wk["f107_sfu"] == 100.0).all()


def test_anomalies_flag_a_reboost_rise():
    idx = pd.date_range("2020-01-05", periods=120, freq="W-SUN")
    rng = np.random.default_rng(0)
    alt = 410 - 0.3 * np.arange(120) + rng.normal(0, 0.05, 120)
    alt[60:] += 3.0  # one reboost
    an = anomalies(pd.DataFrame({"altitude_km": alt}, index=idx))
    assert idx[60] in an.index and an.loc[idx[60], "kind"].startswith("rise")


def test_seasonal_strength_detects_a_pure_season():
    idx = pd.date_range("2016-01-03", periods=6 * SEASON, freq="W-SUN")
    rng = np.random.default_rng(1)
    s = pd.Series(np.sin(2 * np.pi * np.arange(len(idx)) / SEASON) + rng.normal(0, 0.05, len(idx)), idx)
    assert seasonal_strength(s)["seasonal"] > 0.9
    noise = pd.Series(rng.normal(0, 1, len(idx)), idx)
    assert seasonal_strength(noise)["seasonal"] < 0.3


def test_train_test_is_chronological_and_needs_history():
    wk = weekly_series(_daily(4 * 365))
    tr, te = train_test(wk)
    assert len(te) == 52 and tr.index[-1] < te.index[0]
    with pytest.raises(ValueError):
        train_test(wk.iloc[:100])


def test_fit_classical_runs_every_model():
    pytest.importorskip("statsmodels")
    from src.modelling import fit_classical

    daily = _daily(4 * 365)
    f107 = pd.Series(100 + 20 * np.sin(np.arange(len(daily)) / 200), index=daily.index)
    preds, metrics, info = fit_classical(weekly_series(daily, f107), daily)
    expected = {"AR", "MA", "ARMA", "ARIMA", "SARIMA", "Holt-Winters", "ARIMAX", "SARIMAX", "VARIMA",
                "Persistence", "Linear trend", "Hybrid (M1 model)", "Decay only"}
    assert expected <= set(metrics["model"]) and list(metrics.columns) == METRIC_COLUMNS
    assert np.isfinite(metrics["RMSE_km"]).all() and metrics["RMSE_km"].is_monotonic_increasing
    assert len(preds) == 52 and info["ARIMA_order"][1] == 1


def test_prophet_forecast_shape():
    pytest.importorskip("prophet")
    from src.library_models import prophet_forecast

    tr, te = train_test(weekly_series(_daily(4 * 365)))
    fc, info = prophet_forecast(tr["altitude_km"], len(te))
    assert len(fc) == len(te) and (fc["yhat_lower"] <= fc["yhat_upper"]).all()
    assert info["n_changepoints"] >= 0


def _fake_bundle(with_libs: bool):
    idx = pd.date_range("2025-01-05", periods=52, freq="W-SUN")
    actual = pd.Series(np.linspace(420, 410, 52), idx)
    preds = pd.DataFrame({"actual": actual, "Persistence": 420.0}, index=idx)
    classical = pd.DataFrame([["Persistence", "Baseline", "flat", 5.0, 4.0, 1.0, np.nan, np.nan]], columns=METRIC_COLUMNS)
    b = {"preds": preds, "classical": classical, "prophet": None, "autots": None}
    if with_libs:
        fc = pd.DataFrame({"yhat": actual + 0.1, "yhat_lower": actual - 1, "yhat_upper": actual + 1}, index=idx)
        b["prophet"] = (fc, {"n_changepoints": 2})
        b["autots"] = (pd.Series(actual.to_numpy() + 0.5), None, {"best_model": "ETS", "transforms": "none"})
    return b


def test_comparison_merges_library_models_and_keeps_numeric_dtypes():
    from src.library_models import comparison

    preds, table = comparison(_fake_bundle(True))
    assert list(table["model"]) == ["Prophet", "AutoTS best", "Persistence"]  # sorted by RMSE
    assert table["RMSE_km"].dtype == float and abs(table.iloc[0]["RMSE_km"] - 0.1) < 1e-9
    assert {"Prophet", "prophet_lower", "AutoTS best"} <= set(preds.columns)
    _, table = comparison(_fake_bundle(False))
    assert list(table["model"]) == ["Persistence"] and table["RMSE_km"].dtype == float


def test_residual_table_tells_white_noise_from_autocorrelation():
    pytest.importorskip("statsmodels")
    from src.modelling import residual_table

    rng = np.random.default_rng(3)
    noise = pd.Series(rng.normal(0, 1, 400))
    walk = noise.cumsum()
    t = residual_table({"noise": noise, "walk": walk}).set_index("model")
    assert t.loc["noise", "verdict"] == "white noise" and t.loc["walk", "verdict"] == "autocorrelation left"


def test_future_forecast_starts_after_the_data_with_widening_intervals():
    pytest.importorskip("statsmodels")
    from src.modelling import future_forecast

    wk = weekly_series(_daily(3 * 365))
    fc = future_forecast(wk, {"AR_order": (2, 0, 0)}, "AR", h=12)
    assert len(fc) == 12 and fc.index[0] > wk.index[-1]
    assert (fc["lower"] <= fc["mean"]).all() and (fc["mean"] <= fc["upper"]).all()
    width = fc["upper"] - fc["lower"]
    assert width.iloc[-1] > width.iloc[0]
    with pytest.raises(ValueError):
        future_forecast(wk, {}, "Prophet")
