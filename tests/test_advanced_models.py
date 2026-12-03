import numpy as np
import pandas as pd
import pytest

from src.advanced_models import (Fit, cv_origins, diebold_mariano, parse_cfg, tune, validate, windows,
                                 xgb_feature_names, xgb_features, xgb_forecaster, xgb_future)
from src.insights import error_by_horizon, reboost_alert, regime_errors


def _weekly(n=300, seed=0):
    """Synthetic sawtooth: -0.3 km/week decay, +2 km reboost every 8 weeks, plus noise and an F10.7 column."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-07", periods=n, freq="W-SUN")
    d = np.full(n, -0.3) + rng.normal(0, 0.05, n)
    d[::8] += 2.4
    alt = 415 + np.cumsum(d)
    f107 = 100 + 30 * np.sin(np.arange(n) / 40) + rng.normal(0, 3, n)
    return pd.DataFrame({"altitude_km": alt, "observed": True, "f107_sfu": f107}, index=idx)


class _MeanRegressor:  # stand-in for XGBRegressor so the recursion can be tested without xgboost
    def fit(self, X, y):
        self.m = float(np.mean(y))
        self.feature_importances_ = np.ones(X.shape[1]) / X.shape[1]
        return self

    def predict(self, X):
        return np.full(len(X), self.m)


def test_windows_and_origins():
    X, Y = windows(np.arange(10.0), 3, 2)
    assert X.shape == (6, 3) and Y.shape == (6, 2) and X[0].tolist() == [0, 1, 2] and Y[0].tolist() == [3, 4]
    assert cv_origins(512) == [408, 460]
    with pytest.raises(ValueError):
        windows(np.arange(4.0), 3, 2)


def test_xgb_features_use_only_the_past():
    d = np.arange(30.0)
    f = xgb_features(d, 20, 5, week=10)
    assert f[:5] == [19, 18, 17, 16, 15] and len(f) == len(xgb_feature_names(5))


def test_xgb_recursion_integrates_to_levels():
    w = _weekly()
    fit = xgb_forecaster({"n_lags": 8}, regressor_factory=lambda c: _MeanRegressor())(w, 12)
    d = np.diff(w["altitude_km"].to_numpy())
    start = 13
    expect = w["altitude_km"].iloc[-1] + d[start:].mean() * np.arange(1, 13)
    assert np.allclose(fit.forecast, expect) and "importance" in fit.extras


def test_validate_and_tune_never_see_the_future():
    w = _weekly(260)
    seen = []

    def make(cfg):
        def run(train, h):
            seen.append(train.index[-1])
            return Fit(np.full(h, train["altitude_km"].iloc[-1] + cfg["shift"]))
        return run

    scores = validate(make, {"shift": 0.0}, w)
    assert len(scores) == 2 and seen == [w.index[260 - 105], w.index[260 - 53]]
    best, table = tune("const", make, [{"shift": 50.0}, {"shift": 0.0}], w, log=lambda s: None)
    assert best == {"shift": 0.0} and table["selected"].iloc[0] and len(table) == 2


def test_diebold_mariano_detects_a_clearly_better_forecast():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 52)
    good, bad = a + rng.normal(0, 0.1, 52), a + rng.normal(0, 1.5, 52)
    s, p = diebold_mariano(a, good, bad)
    assert s < 0 and p < 0.05
    assert np.isnan(diebold_mariano(a, good, good)[0])


def test_insights_helpers():
    w = _weekly(120)
    idx = w.index[-20:]
    preds = pd.DataFrame({"actual": w["altitude_km"].iloc[-20:], "A": w["altitude_km"].iloc[-20:] + 1.0}, index=idx)
    hz = error_by_horizon(preds, ["A"], block=4)
    assert np.allclose(hz["A"], 1.0) and list(hz.index) == [4, 8, 12, 16, 20]
    rg = regime_errors(preds, w, ["A"])
    assert rg.loc[0, "n_reboost"] + rg.loc[0, "n_quiet"] == 20
    al = reboost_alert(412.0, 0.05, 410.0, lead_weeks=4, as_of=idx[-1])
    assert al["status"] == "green" and abs(al["weeks_left"] - 2 / 0.35) < 1e-9
    assert reboost_alert(410.5, 0.05, 410.0)["status"] == "amber"
    assert reboost_alert(409.0, 0.05, 410.0)["status"] == "red"


@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
def test_rnn_forecast_shape(cell):
    pytest.importorskip("torch")
    from src.advanced_models import rnn_forecaster

    fit = rnn_forecaster({"lookback": 26, "hidden": 8}, cell)(_weekly(200), 20)
    assert fit.forecast.shape == (20,) and np.isfinite(fit.forecast).all()
    assert abs(fit.forecast.mean() - 415) < 40


def test_patchtst_forecast_shape():
    pytest.importorskip("torch")
    from src.advanced_models import patchtst_forecaster

    fit = patchtst_forecaster({"lookback": 52, "patch": 8, "d_model": 16})(_weekly(220), 20)
    assert fit.forecast.shape == (20,) and np.isfinite(fit.forecast).all()


def test_xgboost_real_regressor():
    pytest.importorskip("xgboost")
    fit = xgb_forecaster({"n_lags": 8, "max_depth": 2, "learning_rate": 0.1, "n_estimators": 50})(_weekly(), 10)
    assert fit.forecast.shape == (10,) and np.isfinite(fit.forecast).all()


def test_garch_band_contains_the_point_forecast():
    pytest.importorskip("arch")
    from src.advanced_models import arch_effect_test, garch_forecaster

    w = _weekly(260)
    fit = garch_forecaster(sims=300)(w, 12)
    assert fit.forecast.shape == (12,) and (fit.lower <= fit.upper).all()
    assert ((fit.forecast > fit.lower) & (fit.forecast < fit.upper)).mean() > 0.8
    assert 0 <= arch_effect_test(w)["p_value"] <= 1


def test_var_reports_granger_and_irf():
    pytest.importorskip("statsmodels")
    from src.advanced_models import var_forecaster

    fit = var_forecaster(maxlags=6)(_weekly(260), 12)
    assert fit.forecast.shape == (12,) and 0 <= fit.extras["granger_p"] <= 1
    assert len(fit.extras["irf_cum_km_per_sfu"]) == 27


def test_parse_cfg_round_trips_the_tuning_table_format():
    assert parse_cfg("n_lags=8, max_depth=5, learning_rate=0.1, n_estimators=300") == \
        {"n_lags": 8, "max_depth": 5, "learning_rate": 0.1, "n_estimators": 300}


def test_xgb_future_starts_after_the_data_and_band_widens():
    w = _weekly()
    errs = np.linspace(0.2, 2.0, 52)
    fc = xgb_future(w, {"n_lags": 8}, 26, errs, regressor_factory=lambda c: _MeanRegressor())
    assert fc.index[0] == w.index[-1] + pd.Timedelta(weeks=1) and len(fc) == 26
    width = (fc["upper"] - fc["lower"]).to_numpy()
    assert (fc["lower"] < fc["mean"]).all() and (np.diff(width) >= -1e-9).all()
    assert xgb_future(w, {"n_lags": 8}, 5, None, lambda c: _MeanRegressor())["lower"].isna().all()
