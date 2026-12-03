"""Milestone 2: EDA, stationarity and classical forecasting models on the weekly ISS altitude series.

Guideline mapping: 1 = weekly_series, eda_summary, anomalies, assumption_tests, seasonal_strength;
2 = stationarity_tests / acf_pacf (src.evaluation) + the AIC grids below; 3 = fit_classical, metric_row.
Prophet and AutoTS (guidelines 4 and 5) live in src.library_models.

Every model is fitted on the training weeks only and forecasts the whole test year from one origin.
AR, MA, ARMA and VARIMA are fitted on first differences (stationary) and integrated back to km.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from src.eda import classical_decomposition
from src.evaluation import forecast_metrics, hybrid_forecast
from src.preprocessing import interpolate_for_analysis

SEASON = 52          # weeks per year
TEST_WEEKS = 52      # one held-out year
ROBUST_Z = 3.5       # anomaly threshold on the robust z-score of the weekly change
FREQ = "W-SUN"
METRIC_COLUMNS = ["model", "family", "spec", "RMSE_km", "MAE_km", "MAPE_pct", "AIC", "LjungBox_p"]

# AIC search grids (justified by the ACF / PACF of the weekly change)
AR_GRID = [(p, 0, 0) for p in range(1, 9)]
MA_GRID = [(0, 0, q) for q in range(1, 9)]
ARMA_GRID = [(p, 0, q) for p in range(1, 5) for q in range(1, 5)]
ARIMA_GRID = [(p, 1, q) for p in range(5) for q in range(5)]
SEASONAL_GRID = [(1, 0, 0, SEASON), (0, 0, 1, SEASON), (1, 0, 1, SEASON)]  # D = 0 from the stationarity tests
VARMA_GRID = [(1, 0), (2, 0), (4, 0), (1, 1)]


# ------------------------------------------------------------------ 1. data and EDA
def weekly_series(daily: pd.DataFrame, f107: pd.Series | None = None) -> pd.DataFrame:
    """Sunday-ending weekly mean altitude (+ weekly mean F10.7). Empty weeks are time-interpolated
    and marked ``observed = False``; metrics only count observed weeks."""
    wk = daily["altitude_km"].resample("W").mean()
    out = pd.DataFrame({"altitude_km": interpolate_for_analysis(wk), "observed": wk.notna()})
    if f107 is not None:
        out["f107_sfu"] = interpolate_for_analysis(f107.resample("W").mean().reindex(out.index))
    return out.asfreq(FREQ)


def train_test(weekly: pd.DataFrame, test_weeks: int = TEST_WEEKS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the last ``test_weeks`` weeks are the test year. Never shuffled."""
    if len(weekly) < test_weeks + 2 * SEASON:
        raise ValueError(f"Need at least {test_weeks + 2 * SEASON} weeks (two training years + test); got {len(weekly)}.")
    return weekly.iloc[:-test_weeks], weekly.iloc[-test_weeks:]


def eda_summary(weekly: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics of the weekly level and the weekly change."""
    y = weekly["altitude_km"]
    rows = [[name, len(s), s.mean(), s.std(), s.min(), s.median(), s.max(), stats.skew(s), stats.kurtosis(s)]
            for name, s in (("altitude (km)", y), ("weekly change (km)", y.diff().dropna()))]
    return pd.DataFrame(rows, columns=["series", "n", "mean", "std", "min", "median", "max", "skew", "excess_kurtosis"])


def anomalies(weekly: pd.DataFrame, z: float = ROBUST_Z) -> pd.DataFrame:
    """Weeks whose change has |robust z| > z, with z = (change - median) / (1.4826 * MAD).
    Rises are reboosts (genuine); drops are kept but flagged. Nothing is removed."""
    d = weekly["altitude_km"].diff().dropna()
    mad = 1.4826 * (d - d.median()).abs().median()
    rz = (d - d.median()) / mad
    out = pd.DataFrame({"change_km": d, "robust_z": rz})[rz.abs() > z]
    out["kind"] = np.where(out["change_km"] > 0, "rise: reboost, kept", "fast drop: kept, flagged")
    return out


def assumption_tests(weekly: pd.DataFrame) -> pd.DataFrame:
    """Normality, independence, zero drift and calendar seasonality of the weekly change."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    d = weekly["altitude_km"].diff().dropna()
    jb = stats.jarque_bera(d)
    lb = acorr_ljungbox(d, lags=[10]).iloc[0]
    t = stats.ttest_1samp(d, 0.0)
    kw = stats.kruskal(*[g.to_numpy() for _, g in d.groupby(d.index.month)])
    rows = [
        ["normal errors", "Jarque-Bera", jb.statistic, jb.pvalue, "not normal (reboost jumps)", "normal"],
        ["independence", "Ljung-Box, 10 lags", lb["lb_stat"], lb["lb_pvalue"], "autocorrelated: AR/MA terms justified", "white noise"],
        ["zero drift", "t-test on mean change", t.statistic, t.pvalue, "drift present", "no drift: ARIMA without drift"],
        ["no calendar season", "Kruskal-Wallis by month", kw.statistic, kw.pvalue, "monthly effect present", "no significant monthly effect"],
    ]
    out = pd.DataFrame([r[:4] for r in rows], columns=["assumption", "test", "statistic", "p_value"])
    out["conclusion"] = [r[4] if r[3] < 0.05 else r[5] for r in rows]
    return out


def seasonal_strength(series: pd.Series, period: int = SEASON) -> dict:
    """Wang-Smith-Hyndman strengths from an additive decomposition: 1 - Var(R) / Var(component + R), floored at 0."""
    dec = classical_decomposition(series, period).dropna()
    r = dec["residual"]
    return {k: max(0.0, 1 - r.var() / (dec[k] + r).var()) for k in ("seasonal", "trend")}


# ------------------------------------------------------------------ 2/3. models
def _search(fit, grid):
    """Fit every candidate, return (best key, best fitted result, AIC table). Failed fits get NaN."""
    fits, rows = {}, []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter from poor candidates
        for c in grid:
            try:
                fits[c] = fit(c)
                rows.append([str(c), fits[c].aic])
            except Exception:  # one bad candidate (non-invertible, failed optimiser) must not stop the search
                rows.append([str(c), np.nan])
    if not fits:
        raise ValueError("No candidate model could be fitted.")
    best = min(fits, key=lambda c: fits[c].aic)
    return best, fits[best], pd.DataFrame(rows, columns=["order", "AIC"]).sort_values("AIC").reset_index(drop=True)


def _ljungbox_p(resid, skip: int = SEASON + 1) -> float:
    """Ljung-Box p (10 lags) on residuals, skipping the start-up period of the state-space filter."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = pd.Series(np.asarray(resid)).iloc[skip:].dropna()
    return float(acorr_ljungbox(r, lags=[10]).iloc[0]["lb_pvalue"]) if len(r) > 20 else np.nan


def residual_table(residuals: dict[str, pd.Series]) -> pd.DataFrame:
    """Checks on each model's in-sample residuals: a good fit leaves white noise (Ljung-Box p > 0.05),
    centred on zero. Normality is reported but not required: reboost weeks are genuine jumps."""
    rows = []
    for name, r in residuals.items():
        jb = stats.jarque_bera(r)
        lb = _ljungbox_p(r, 0)
        rows.append([name, len(r), r.mean(), r.std(), lb, jb.pvalue,
                     "white noise" if lb > 0.05 else "autocorrelation left"])
    return pd.DataFrame(rows, columns=["model", "n", "mean_km", "std_km", "LjungBox_p", "JarqueBera_p", "verdict"])


def _integrate(last: float, diffs) -> np.ndarray:
    return last + np.cumsum(np.asarray(diffs, dtype=float))


def metric_row(actual: pd.Series, pred: pd.Series, model: str, family: str, spec: str,
               aic: float = np.nan, lb_p: float = np.nan) -> list:
    m = forecast_metrics(actual, pred)
    return [model, family, spec, m["RMSE_km"], m["MAE_km"], m["MAPE_pct"], aic, lb_p]


def fit_classical(weekly: pd.DataFrame, daily: pd.DataFrame | None = None,
                  test_weeks: int = TEST_WEEKS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit AR, MA, ARMA, ARIMA, SARIMA, Holt-Winters, ARIMAX, SARIMAX, VARIMA and the baselines.

    Returns (predictions on the test weeks incl. ``actual``, metrics sorted by RMSE, info with orders and AIC tables).
    The exogenous models need an ``f107_sfu`` column; they are skipped (with a note) without it.
    ``daily`` (the daily frame) enables the Milestone 1 hybrid baseline.
    """
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.varmax import VARMAX

    train, test = train_test(weekly, test_weeks)
    y, h, idx = train["altitude_km"], len(test), test.index
    dy = y.diff().dropna().asfreq(FREQ)
    last = float(y.iloc[-1])
    preds = pd.DataFrame({"actual": test["altitude_km"].where(test["observed"])}, index=idx)
    rows, info, notes = [], {"train_start": y.index[0].date(), "train_end": y.index[-1].date(),
                             "test_start": idx[0].date(), "test_end": idx[-1].date(), "train_weeks": len(y)}, {}

    residuals: dict[str, pd.Series] = {}

    def add(name, family, spec, values, aic=np.nan, resid=None, skip: int = 1):
        preds[name] = np.asarray(values, dtype=float)
        lb = np.nan
        if resid is not None:  # in-sample one-step residuals, start-up period of the filter removed
            residuals[name] = pd.Series(resid, dtype=float).iloc[skip:].dropna()
            lb = _ljungbox_p(residuals[name], 0)
        rows.append(metric_row(preds["actual"], preds[name], name, family, spec, aic, lb))

    # --- AR, MA, ARMA on the stationary weekly change (with constant), integrated back to km
    for name, grid in (("AR", AR_GRID), ("MA", MA_GRID), ("ARMA", ARMA_GRID)):
        order, res, table = _search(lambda o: ARIMA(dy, order=o, trend="c").fit(), grid)
        p, _, q = order
        spec = {"AR": f"AR({p}) on Δ, constant", "MA": f"MA({q}) on Δ, constant", "ARMA": f"ARMA({p},{q}) on Δ, constant"}[name]
        add(name, "Classical", spec, _integrate(last, res.forecast(h)), res.aic, res.resid)
        info[f"{name}_order"], info[f"{name}_aic_table"] = order, table

    # --- ARIMA on the level, d = 1 from ADF/KPSS, no drift (mean change not significant)
    arima_order, res, table = _search(lambda o: ARIMA(y, order=o, trend="n").fit(), ARIMA_GRID)
    add("ARIMA", "Classical", f"ARIMA{arima_order}, no drift", res.forecast(h), res.aic, res.resid)
    info["ARIMA_order"], info["ARIMA_aic_table"] = arima_order, table

    # --- SARIMA: same (p,1,q), seasonal (P,0,Q)52 chosen by AIC (at least one seasonal term)
    s_order, res, table = _search(lambda so: ARIMA(y, order=arima_order, seasonal_order=so, trend="n").fit(), SEASONAL_GRID)
    sspec = f"SARIMA{arima_order}({s_order[0]},0,{s_order[2]}){SEASON}"
    add("SARIMA", "Seasonal", sspec, res.forecast(h), res.aic, res.resid, SEASON + 1)
    info["SARIMA_seasonal_order"], info["SARIMA_aic_table"] = s_order, table

    # --- Holt-Winters: damped additive trend + additive 52-week season
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hw = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=SEASON,
                                  initialization_method="estimated").fit()
    hp = {k: round(float(hw.params[k]), 3) for k in ("smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend")}
    add("Holt-Winters", "Seasonal", f"damped add. trend, add. season {SEASON} (α={hp['smoothing_level']}, "
        f"β={hp['smoothing_trend']}, γ={hp['smoothing_seasonal']}, φ={hp['damping_trend']})",
        hw.forecast(h), hw.aic, hw.resid, SEASON + 1)
    info["holt_winters_params"] = hp

    # --- Exogenous and multivariate models with weekly F10.7
    if "f107_sfu" in weekly:
        x, x_test = train[["f107_sfu"]], test[["f107_sfu"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ax = ARIMA(y, exog=x, order=arima_order, trend="n").fit()
            sx = ARIMA(y, exog=x, order=arima_order, seasonal_order=s_order, trend="n").fit()
        beta, beta_p = float(ax.params["f107_sfu"]), float(ax.pvalues["f107_sfu"])
        add("ARIMAX", "Exogenous", f"ARIMA{arima_order} + F10.7 (β = {beta:+.4f} km/sfu, p = {beta_p:.2f})",
            ax.forecast(h, exog=x_test), ax.aic, ax.resid)
        add("SARIMAX", "Exogenous", f"{sspec} + F10.7", sx.forecast(h, exog=x_test), sx.aic, sx.resid, SEASON + 1)
        info.update(arimax_beta=beta, arimax_beta_p=beta_p)
        notes["ARIMAX / SARIMAX"] = "use the observed F10.7 of the test year: a best case, since real forecasts would need predicted flux"

        d2 = pd.DataFrame({"d_altitude": dy, "d_f107": train["f107_sfu"].diff()}).dropna().asfreq(FREQ)
        v_order, vres, table = _search(lambda o: VARMAX(d2, order=o, trend="c").fit(disp=False, maxiter=200), VARMA_GRID)
        vfc = vres.forecast(h)
        add("VARIMA", "Multivariate", f"VARMA{v_order} on Δ [altitude, F10.7]", _integrate(last, vfc["d_altitude"]),
            vres.aic, vres.resid["d_altitude"])
        info["VARIMA_order"], info["VARIMA_aic_table"] = v_order, table
    else:
        notes["ARIMAX / SARIMAX / VARIMA"] = "no F10.7 column: add data/external/f107_daily.csv to fit them"

    # --- Baselines carried over from Milestone 1
    add("Persistence", "Baseline", "last training week held flat", np.full(h, last))
    t = np.arange(len(y))
    slope, icept = np.polyfit(t, y.to_numpy(), 1)
    add("Linear trend", "Baseline", f"one OLS line ({slope * SEASON:+.2f} km/year)", icept + slope * np.arange(len(y), len(y) + h))
    if daily is not None:
        end = y.index[-1]
        days = (idx[-1] - end).days
        paths, hinfo, hnotes = hybrid_forecast(daily.loc[:end], days)
        dates = pd.date_range(end + pd.Timedelta(days=1), periods=days)
        weekly_mean = lambda v: pd.Series(v, dates).resample("W").mean().reindex(idx)  # noqa: E731
        add("Hybrid (M1 model)", "Baseline", "decay line + Monte Carlo reboosts", weekly_mean(paths.mean(axis=0)))
        dlast = float(daily.loc[:end, "altitude_km"].dropna().iloc[-1])
        add("Decay only", "Counterfactual", f"no reboosts, {hinfo['decay_km_per_day']:.3f} km/day",
            weekly_mean(dlast - hinfo["decay_km_per_day"] * np.arange(1, days + 1)))
        info["hybrid"] = hinfo
        notes.update(hnotes)

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS).sort_values("RMSE_km").reset_index(drop=True)
    info["notes"], info["residuals"] = notes, residuals
    return preds, metrics, info


# ------------------------------------------------------------------ 3b. forecasting the future
FUTURE_MODELS = ("AR", "MA", "ARMA", "ARIMA", "SARIMA", "Holt-Winters")


def future_forecast(weekly: pd.DataFrame, info: dict, model: str, h: int = TEST_WEEKS,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Refit ``model`` on ALL weeks, keeping the orders chosen on the training weeks, and forecast ``h`` weeks past
    the last week. Returns columns mean / lower / upper (a 1 - alpha interval; NaN for Holt-Winters)."""
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = weekly["altitude_km"].asfreq(FREQ)
    idx = pd.date_range(y.index[-1] + pd.Timedelta(weeks=1), periods=h, freq=FREQ)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model == "Holt-Winters":
            hw = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=SEASON,
                                      initialization_method="estimated").fit()
            return pd.DataFrame({"mean": np.asarray(hw.forecast(h)), "lower": np.nan, "upper": np.nan}, idx)
        if model in ("AR", "MA", "ARMA"):
            p, _, q = info[f"{model}_order"]
            # ARMA on the change with a constant == ARIMA(p,1,q) on the level with drift; this form gives km intervals
            res = ARIMA(y, order=(p, 1, q), trend="t").fit()
        elif model == "ARIMA":
            res = ARIMA(y, order=tuple(info["ARIMA_order"]), trend="n").fit()
        elif model == "SARIMA":
            res = ARIMA(y, order=tuple(info["ARIMA_order"]), seasonal_order=tuple(info["SARIMA_seasonal_order"]),
                        trend="n").fit()
        else:
            raise ValueError(f"No future forecast for {model!r}; choose one of {FUTURE_MODELS}.")
    fc = res.get_forecast(h)
    ci = fc.conf_int(alpha=alpha)
    return pd.DataFrame({"mean": fc.predicted_mean.to_numpy(), "lower": ci.iloc[:, 0].to_numpy(),
                         "upper": ci.iloc[:, 1].to_numpy()}, idx)
