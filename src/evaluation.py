"""Milestone 2: stationarity checks, classical baselines and the hybrid model on a chronological split.

Models (all fitted on the training part only, then forecast the whole test period):
- Persistence: last training altitude, held flat.
- Linear trend: one straight line through all training data (the naive baseline).
- Holt (damped additive trend) and ARIMA(p,1,q) with p, q chosen by AIC (needs statsmodels).
- Decay only: hybrid Part A without reboosts (a counterfactual, not a realistic forecast).
- Hybrid: decay line + Monte Carlo reboost events (expected path, with an 80 % band).

Holt/ARIMA need a gap-free series, so training gaps are time-interpolated for them only.
"""
from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pandas as pd

from src.decay_model import fit_decay_intervals, pooled_decay_rate
from src.eda import non_reboost_changes
from src.preprocessing import interpolate_for_analysis
from src.reboost_detection import detect_threshold
from src.reboost_forecast import event_intervals, hybrid_paths

HAS_STATSMODELS = importlib.util.find_spec("statsmodels") is not None
STATSMODELS_HINT = "statsmodels is not installed: run `pip install -r requirements.txt` to enable this."
METRIC_COLUMNS = ["model", "MAE_km", "RMSE_km", "MAPE_pct", "coverage_80pct", "notes"]


def chronological_split(daily: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First ``train_frac`` of the observed days -> train, the rest -> test. Never shuffled."""
    obs = daily["altitude_km"].dropna()
    if len(obs) < 20:
        raise ValueError(f"Need at least 20 observed days for a train/test split; got {len(obs)}.")
    cut = obs.index[int(len(obs) * train_frac) - 1]
    return daily.loc[:cut], daily.loc[cut + pd.Timedelta(days=1):]


def forecast_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """MAE, RMSE (km) and MAPE (%) over days where both values exist."""
    both = pd.concat([actual, predicted], axis=1).dropna()
    err = both.iloc[:, 0] - both.iloc[:, 1]
    return {"MAE_km": err.abs().mean(), "RMSE_km": float(np.sqrt((err ** 2).mean())),
            "MAPE_pct": float((err.abs() / both.iloc[:, 0].abs()).mean() * 100)}


def stationarity_tests(series: pd.Series, seasonal_period: int | None = None) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: stationary) for the level, the first difference and,
    if ``seasonal_period`` is given, the seasonal difference of the first difference."""
    from statsmodels.tsa.stattools import adfuller, kpss
    from statsmodels.tools.sm_exceptions import InterpolationWarning

    y = interpolate_for_analysis(series).dropna()
    rows = []
    variants = [("level", y), ("first difference", y.diff().dropna())]
    if seasonal_period:
        variants.append((f"first + seasonal difference (lag {seasonal_period})",
                         y.diff().diff(seasonal_period).dropna()))
    for name, s in variants:
        with warnings.catch_warnings():  # KPSS p-values are capped at its table limits (0.01 / 0.1)
            warnings.simplefilter("ignore", InterpolationWarning)
            warnings.simplefilter("ignore", FutureWarning)  # statsmodels 0.15 notice about result objects; tuples still work
            adf_stat, adf_p = adfuller(s, autolag="AIC")[:2]
            kpss_stat, kpss_p = kpss(s, regression="c", nlags="auto")[:2]
        verdict = ("stationary" if adf_p < 0.05 and kpss_p > 0.05 else
                   "non-stationary" if adf_p >= 0.05 and kpss_p <= 0.05 else "mixed evidence")
        rows.append([name, len(s), adf_stat, adf_p, kpss_stat, kpss_p, verdict])
    return pd.DataFrame(rows, columns=["series", "n", "ADF_stat", "ADF_p", "KPSS_stat", "KPSS_p", "verdict"])


def acf_pacf(series: pd.Series, nlags: int = 40) -> pd.DataFrame:
    """ACF and PACF of the first difference (used to justify the ARIMA order)."""
    from statsmodels.tsa.stattools import acf, pacf

    d = interpolate_for_analysis(series).diff().dropna()
    return pd.DataFrame({"lag": np.arange(nlags + 1), "acf": acf(d, nlags=nlags),
                         "pacf": pacf(d, nlags=nlags)}).iloc[1:]


def select_arima_order(y: pd.Series, max_p: int = 2, max_q: int = 2) -> tuple[tuple[int, int, int], pd.DataFrame]:
    """Grid-search ARIMA(p,1,q) by AIC on a gap-free training series. d=1 follows the stationarity tests."""
    from statsmodels.tsa.arima.model import ARIMA

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter from poor candidate orders
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    rows.append([(p, 1, q), ARIMA(y, order=(p, 1, q)).fit().aic])
                except (ValueError, np.linalg.LinAlgError):
                    rows.append([(p, 1, q), np.nan])
    table = pd.DataFrame(rows, columns=["order", "AIC"]).sort_values("AIC").reset_index(drop=True)
    return table["order"].iloc[0], table


def hybrid_forecast(train: pd.DataFrame, horizon_days: int, threshold_km: float = 0.5,
                    min_separation_days: int = 3, min_jump_km: float = 0.0, n_sims: int = 500,
                    seed: int = 42) -> tuple[np.ndarray, dict, dict]:
    """Hybrid model fitted on daily training data: Part A (decay) + Part B (Monte Carlo reboost events).

    Returns (paths of shape n_sims x horizon_days for days 1..horizon after the last training day, info, notes).
    """
    y_train = train["altitude_km"].dropna()
    notes: dict[str, str] = {}
    events = detect_threshold(train, threshold_km, min_separation_days, min_jump_km)
    rate = pooled_decay_rate(fit_decay_intervals(train, events))
    if np.isnan(rate):  # fallback: median daily change on non-reboost days
        rate = -float(non_reboost_changes(train, events)["delta_km"].median())
        notes["Decay only"] = "no reliable decay interval in training data; used median non-reboost change"
    iv = event_intervals(events)
    elapsed = int((train.index[-1] - events["event_date"].max()).days) if len(events) else 0
    if len(iv) < 2:
        notes["Hybrid"] = "fewer than 3 training events; hybrid reduces to decay only"
    paths = hybrid_paths(y_train.iloc[-1], rate, iv if len(iv) >= 2 else [], events["jump_km"],
                         elapsed, horizon_days, n_sims, seed)
    info = {"train_events": len(events), "decay_km_per_day": rate,
            "mean_jump_km": float(events["jump_km"].mean()) if len(events) else np.nan}
    return paths, info, notes


def compare_models(daily: pd.DataFrame, train_frac: float = 0.8, threshold_km: float = 0.5,
                   min_separation_days: int = 3, min_jump_km: float = 0.0,
                   n_sims: int = 500, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit every model on the training part and forecast the full test period.

    Returns (predictions indexed by test day incl. ``actual`` and the hybrid band,
    metrics table, info dict). Detection and decay estimation see training data only.
    """
    train, test = chronological_split(daily, train_frac)
    y_train = train["altitude_km"].dropna()
    idx = test.index
    horizon = len(idx)
    t_train = (y_train.index - y_train.index[0]).days.to_numpy(dtype=float)
    t_test = (idx - y_train.index[0]).days.to_numpy(dtype=float)
    preds = pd.DataFrame({"actual": test["altitude_km"]}, index=idx)
    notes: dict[str, str] = {}

    preds["Persistence"] = y_train.iloc[-1]
    slope, intercept = np.polyfit(t_train, y_train.to_numpy(), 1)
    preds["Linear trend"] = intercept + slope * t_test

    info = {"train_start": train.index[0].date(), "train_end": train.index[-1].date(),
            "test_start": idx[0].date(), "test_end": idx[-1].date(), "horizon_days": horizon}
    if HAS_STATSMODELS:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y_gapfree = interpolate_for_analysis(train["altitude_km"]).asfreq("D")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            holt = ExponentialSmoothing(y_gapfree, trend="add", damped_trend=True,
                                        initialization_method="estimated").fit()
            preds["Holt (damped)"] = np.asarray(holt.forecast(horizon))
            order, aic_table = select_arima_order(y_gapfree)
            preds[f"ARIMA{order}"] = np.asarray(ARIMA(y_gapfree, order=order).fit().forecast(horizon))
        info.update(arima_order=order, arima_aic_table=aic_table, holt_params={
            k: round(float(holt.params[k]), 4) for k in ("smoothing_level", "smoothing_trend", "damping_trend")})
    else:
        notes["Holt / ARIMA"] = STATSMODELS_HINT

    paths, hyb_info, hyb_notes = hybrid_forecast(train, horizon, threshold_km, min_separation_days,
                                                 min_jump_km, n_sims, seed)
    notes.update(hyb_notes)
    preds["Decay only"] = y_train.iloc[-1] - hyb_info["decay_km_per_day"] * np.arange(1, horizon + 1)
    preds["Hybrid"] = paths.mean(axis=0)
    preds["hybrid_p10"], preds["hybrid_p90"] = np.percentile(paths, [10, 90], axis=0)
    info.update(hyb_info)

    rows = []
    for model in [c for c in preds.columns if c not in ("actual", "hybrid_p10", "hybrid_p90")]:
        m = forecast_metrics(preds["actual"], preds[model])
        cover = np.nan
        if model == "Hybrid":
            ok = preds["actual"].notna()
            cover = float(preds.loc[ok, "actual"].between(preds.loc[ok, "hybrid_p10"], preds.loc[ok, "hybrid_p90"]).mean())
        rows.append([model, m["MAE_km"], m["RMSE_km"], m["MAPE_pct"], cover, notes.get(model, "")])
    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS).sort_values("RMSE_km").reset_index(drop=True)
    info["notes"] = notes
    return preds, metrics, info
