"""Milestone 2, guidelines 4 and 5: Prophet as a forecasting module and an AutoTS model search.

Both get exactly the same preprocessed weekly training series as the classical models and forecast the same
test year, so their errors go straight into the comparison table (see src.modelling.metric_row).
"""
from __future__ import annotations

import importlib.util
import logging

import numpy as np
import pandas as pd

from src.modelling import FREQ

HAS_PROPHET = importlib.util.find_spec("prophet") is not None
HAS_AUTOTS = importlib.util.find_spec("autots") is not None
INSTALL_HINT = "not installed: run `pip install -r requirements.txt`."
PROPHET_CHANGEPOINT_THRESHOLD = 0.01  # Prophet's own threshold for a "significant" changepoint in its plots


def prophet_forecast(train: pd.Series, horizon: int) -> tuple[pd.DataFrame, dict]:
    """Piecewise-linear trend with automatic changepoints + yearly seasonality, 80 % interval.

    Returns (frame with yhat, yhat_lower, yhat_upper for the next ``horizon`` weeks, info with significant changepoints).
    """
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                changepoint_prior_scale=0.05, changepoint_range=0.9, interval_width=0.8)
    m.fit(pd.DataFrame({"ds": train.index, "y": train.to_numpy()}))
    future = m.make_future_dataframe(periods=horizon, freq=FREQ, include_history=False)
    fc = m.predict(future).set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]]
    deltas = pd.Series(np.nanmean(m.params["delta"], axis=0), index=pd.DatetimeIndex(m.changepoints))
    significant = deltas[deltas.abs() >= PROPHET_CHANGEPOINT_THRESHOLD]
    return fc, {"changepoints": significant, "n_changepoints": len(significant)}


def autots_search(train: pd.Series, horizon: int, model_list: str = "fast", max_generations: int = 5,
                  seed: int = 42, n_jobs="auto") -> tuple[pd.Series, pd.DataFrame, dict]:
    """Genetic search over AutoTS model families and transforms, validated on 2 backward windows of the training data.

    Returns (forecast for the next ``horizon`` weeks, leaderboard of the best configuration per model family, info).
    """
    from autots import AutoTS

    model = AutoTS(forecast_length=horizon, frequency=FREQ, prediction_interval=0.8, ensemble=None,
                   model_list=model_list, transformer_list="fast", max_generations=max_generations,
                   num_validations=2, validation_method="backwards", random_seed=seed, n_jobs=n_jobs, verbose=0)
    model = model.fit(train.to_frame("altitude_km"))
    fc = model.predict().forecast["altitude_km"]

    board = model.results("validation")
    if "Runs" in board:  # keep configurations that finished every validation window
        board = board[board["Runs"] >= board["Runs"].max()]
    keep = [c for c in ("Model", "Score", "smape", "mae", "rmse", "Runs") if c in board]
    board = board.sort_values("Score").drop_duplicates("Model")[keep].head(10).reset_index(drop=True)

    transforms = model.best_model_transformation_params.get("transformations", {})
    tried = model.results()
    info = {"best_model": model.best_model_name, "best_params": model.best_model_params,
            "transforms": ", ".join(map(str, transforms.values())) or "none",
            "n_models": int(tried["ID"].nunique()) if "ID" in tried else len(tried)}
    return pd.Series(np.asarray(fc, dtype=float)), board, info


# ------------------------------------------------------------------ one bundle for the script and the dashboard
def run_all(weekly: pd.DataFrame, daily: pd.DataFrame | None = None, autots: bool = False,
            autots_generations: int = 5) -> dict:
    """Every Milestone 2 model on one split. ``scripts/run_milestone2.py`` pickles this bundle so the dashboard can
    show the results instantly instead of refitting SARIMA(52) and AutoTS during a demo."""
    from src.modelling import fit_classical, train_test

    preds, metrics, info = fit_classical(weekly, daily)
    train, test = train_test(weekly)
    out = {"weekly": weekly, "preds": preds, "classical": metrics, "info": info, "prophet": None, "autots": None}
    if HAS_PROPHET:
        out["prophet"] = prophet_forecast(train["altitude_km"], len(test))
    if autots and HAS_AUTOTS:
        out["autots"] = autots_search(train["altitude_km"], len(test), max_generations=autots_generations)
    return out


def comparison(bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(test predictions incl. Prophet / AutoTS, one metric table for all models sorted by RMSE)."""
    from src.modelling import METRIC_COLUMNS, metric_row

    preds, rows = bundle["preds"].copy(), []
    if bundle.get("prophet") is not None:
        fc, pinfo = bundle["prophet"]
        preds["Prophet"] = fc["yhat"].to_numpy()
        preds["prophet_lower"], preds["prophet_upper"] = fc["yhat_lower"].to_numpy(), fc["yhat_upper"].to_numpy()
        rows.append(metric_row(preds["actual"], preds["Prophet"], "Prophet", "Library (4)",
                               f"changepoint trend + yearly season ({pinfo['n_changepoints']} changepoints)"))
    if bundle.get("autots") is not None:
        fc, _, ainfo = bundle["autots"]
        preds["AutoTS best"] = np.asarray(fc, dtype=float)
        rows.append(metric_row(preds["actual"], preds["AutoTS best"], "AutoTS best", "AutoTS (5)",
                               f"{ainfo['best_model']} (transforms: {ainfo['transforms']})"))
    table = bundle["classical"]
    if rows:  # concat with an empty frame would turn the numeric columns into object dtype in pandas 3
        table = pd.concat([table, pd.DataFrame(rows, columns=METRIC_COLUMNS)])
    return preds, table.sort_values("RMSE_km").reset_index(drop=True)
