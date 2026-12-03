"""Milestone 3: advanced forecasting models on the same weekly ISS altitude series and the same test year.

Models (guideline item -> function):
  1. RNNs          LSTM, GRU             -> rnn_forecaster        (PyTorch, direct 52-week output)
  2. XGBoost       lag-feature regressor -> xgb_forecaster        (recursive one-step forecasts)
  3. Prophet       tuned grid            -> prophet_forecaster    (compared with the Milestone 2 default)
  4. ARCH / GARCH  AR mean + GARCH vol   -> garch_forecaster      (arch, spec chosen by BIC)
     VAR           Δ[altitude, F10.7]    -> var_forecaster        (statsmodels, lag by AIC, Granger test)
  5. Transformer   PatchTST              -> patchtst_forecaster   (PyTorch, patches + RevIN, direct output)

Fair comparison rules, shared with Milestone 2:
  * every model sees only the 512 training weeks and forecasts the whole 52-week test year from one origin;
  * hyperparameters are tuned by rolling-origin validation INSIDE the training weeks (forecast origins at
    week n-104 and n-52, 52 weeks each), never on the test year;
  * the best configuration is refitted on all training weeks; neural nets average 3 seeds.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from src.modelling import FREQ, METRIC_COLUMNS, SEASON, TEST_WEEKS, metric_row, train_test

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None
HAS_ARCH = importlib.util.find_spec("arch") is not None
HAS_PROPHET = importlib.util.find_spec("prophet") is not None
HAS_STATSMODELS = importlib.util.find_spec("statsmodels") is not None
INSTALL_HINT = "not installed: run `pip install -r requirements.txt`."

VAL_WEEKS = 52          # length of each validation forecast (same as the test year)
N_FOLDS = 2             # validation origins at n-104 and n-52
FINAL_SEEDS = (0, 1, 2)  # neural nets: average of three trainings for the final forecast
RISE_KM = 0.2           # a weekly mean change above this is a reboost week (decay alone is about -0.3 km/week)

FAMILY_M3 = {"LSTM": "Deep learning", "GRU": "Deep learning", "PatchTST": "Transformer",
             "XGBoost": "Machine learning", "Prophet (tuned)": "Prophet tuned", "AR-GARCH": "Volatility",
             "VAR": "Multivariate", "Ensemble (top 3)": "Ensemble"}


# ------------------------------------------------------------------ shared helpers
@dataclass
class Fit:
    """What one forecaster returns: a level forecast in km plus optional extras for the dashboard."""
    forecast: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    extras: dict = field(default_factory=dict)


Forecaster = Callable[[pd.DataFrame, int], Fit]


def _rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    m = ~np.isnan(actual) & ~np.isnan(pred)
    return float(np.sqrt(np.mean((actual[m] - pred[m]) ** 2))) if m.any() else np.nan


def cv_origins(n: int, folds: int = N_FOLDS, h: int = VAL_WEEKS) -> list[int]:
    """Forecast origins for rolling-origin validation inside n training weeks: [n - folds*h, ..., n - h]."""
    return [n - h * k for k in range(folds, 0, -1)]


def validate(make: Callable[[dict], Forecaster], cfg: dict, train: pd.DataFrame,
             folds: int = N_FOLDS, h: int = VAL_WEEKS) -> list[float]:
    """RMSE of ``make(cfg)`` on each validation fold (observed weeks only)."""
    out = []
    actual = train["altitude_km"].where(train["observed"]).to_numpy(dtype=float)
    for o in cv_origins(len(train), folds, h):
        fc = make(cfg)(train.iloc[:o], h).forecast
        out.append(_rmse(actual[o:o + h], np.asarray(fc, dtype=float)))
    return out


def tune(name: str, make: Callable[[dict], Forecaster], grid: list[dict], train: pd.DataFrame,
         log: Callable[[str], None] = print) -> tuple[dict, pd.DataFrame]:
    """Grid search by mean validation RMSE. Returns (best config, table of every config)."""
    rows = []
    for i, cfg in enumerate(grid, 1):
        t0 = time.time()
        try:
            scores = validate(make, cfg, train)
        except Exception as exc:  # one failing configuration must not stop the search
            log(f"  {name} config {i}/{len(grid)} {cfg} failed: {exc}")
            scores = [np.nan] * N_FOLDS
        rows.append({"config": _cfg_str(cfg), **{f"val_rmse_fold{k + 1}": s for k, s in enumerate(scores)},
                     "val_rmse_mean": float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan,
                     "seconds": round(time.time() - t0, 1), "_cfg": cfg})
        log(f"  {name} {i}/{len(grid)} {_cfg_str(cfg)} -> val RMSE {rows[-1]['val_rmse_mean']:.3f} km")
    table = pd.DataFrame(rows).sort_values("val_rmse_mean").reset_index(drop=True)
    if table["val_rmse_mean"].isna().all():
        raise RuntimeError(f"Every {name} configuration failed.")
    best = table.iloc[0]["_cfg"]
    table["selected"] = table.index == 0
    return best, table.drop(columns="_cfg")


def _cfg_str(cfg: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in cfg.items())


def _future_index(train: pd.DataFrame, h: int) -> pd.DatetimeIndex:
    return pd.date_range(train.index[-1] + pd.Timedelta(weeks=1), periods=h, freq=FREQ)


# ------------------------------------------------------------------ 2. XGBoost on lag features (recursive)
def xgb_features(d: np.ndarray, t: int, n_lags: int, week: int) -> list[float]:
    """Features to predict the change of week ``t`` from changes before it: lags 1..n, rolling mean / sd,
    and the position in the year (sin / cos of the ISO week) for any yearly pattern."""
    past = d[:t]
    lags = past[-n_lags:][::-1]
    ang = 2 * np.pi * week / 52.18
    return [*lags, past[-4:].mean(), past[-13:].mean(), past[-13:].std(), np.sin(ang), np.cos(ang)]


def xgb_feature_names(n_lags: int) -> list[str]:
    return [f"lag_{k}" for k in range(1, n_lags + 1)] + ["mean_4w", "mean_13w", "sd_13w", "week_sin", "week_cos"]


def _xgb_regressor(cfg: dict):
    from xgboost import XGBRegressor

    return XGBRegressor(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                        learning_rate=cfg["learning_rate"], subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=3, reg_lambda=1.0, objective="reg:squarederror",
                        random_state=0, n_jobs=2)


def xgb_forecaster(cfg: dict, regressor_factory=_xgb_regressor) -> Forecaster:
    """Regress the weekly change on its own lags, then forecast recursively: each predicted week is fed back
    as a lag for the next one. The level is the last training value plus the cumulative predicted change."""
    n_lags = cfg["n_lags"]

    def run(train: pd.DataFrame, h: int) -> Fit:
        y = train["altitude_km"].to_numpy(dtype=float)
        d = np.diff(y)
        weeks = train.index[1:].isocalendar().week.to_numpy()
        start = max(n_lags, 13)
        X = np.array([xgb_features(d, t, n_lags, weeks[t]) for t in range(start, len(d))])
        model = regressor_factory(cfg).fit(X, d[start:])
        hist = list(d)
        fweeks = _future_index(train, h).isocalendar().week.to_numpy()
        preds = []
        for k in range(h):
            arr = np.asarray(hist)
            step = float(model.predict(np.array([xgb_features(arr, len(arr), n_lags, fweeks[k])]))[0])
            preds.append(step)
            hist.append(step)
        imp = getattr(model, "feature_importances_", None)
        extras = {"importance": pd.Series(imp, xgb_feature_names(n_lags)).sort_values(ascending=False)}
        if imp is None:
            extras = {}
        return Fit(y[-1] + np.cumsum(preds), extras=extras)

    return run


def parse_cfg(text: str) -> dict:
    """'n_lags=8, max_depth=5, learning_rate=0.1' -> {'n_lags': 8, 'max_depth': 5, 'learning_rate': 0.1}."""
    out = {}
    for part in text.split(","):
        k, v = (x.strip() for x in part.split("=", 1))
        num = float(v)
        out[k] = int(num) if num.is_integer() and "." not in v else num
    return out


def xgb_future(weekly: pd.DataFrame, cfg: dict, h: int, test_errors: np.ndarray | None = None,
               regressor_factory=None) -> pd.DataFrame:
    """Refit XGBoost with the tuned configuration on ALL weeks and forecast ``h`` weeks past the last one.

    XGBoost has no built-in prediction interval, so the band is empirical: at horizon k it is
    +/- 1.96 x the RMSE of XGBoost's own test-year errors over the first k weeks (``test_errors``, forecast minus
    actual, in horizon order). Beyond the 52 test weeks the last value is held. Columns: mean / lower / upper."""
    run = xgb_forecaster(cfg) if regressor_factory is None else xgb_forecaster(cfg, regressor_factory)
    mean = np.asarray(run(weekly, h).forecast, dtype=float)
    idx = _future_index(weekly, h)
    lower = upper = np.full(h, np.nan)
    if test_errors is not None:
        e = np.asarray(test_errors, dtype=float)
        e = e[~np.isnan(e)]
        if len(e):
            k = np.arange(1, h + 1)
            cum = np.array([np.sqrt(np.mean(e[:min(i, len(e))] ** 2)) for i in k])
            half = 1.96 * np.maximum(cum, 0.25)
            lower, upper = mean - half, mean + half
    return pd.DataFrame({"mean": mean, "lower": lower, "upper": upper}, idx)


XGB_GRID = [{"n_lags": L, "max_depth": md, "learning_rate": lr, "n_estimators": 300}
            for L in (8, 13, 26) for md in (2, 3, 5) for lr in (0.03, 0.1)]
XGB_DEFAULT = {"n_lags": 13, "max_depth": 6, "learning_rate": 0.3, "n_estimators": 100}  # xgboost's own defaults


# ------------------------------------------------------------------ 1 + 5. neural networks (PyTorch)
def _torch():
    import torch

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    return torch


def windows(arr: np.ndarray, lookback: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """All (input, target) pairs of length lookback / h from a 1-D array, oldest first."""
    if len(arr) < lookback + h:
        raise ValueError(f"Series of {len(arr)} weeks is too short for lookback {lookback} + horizon {h}.")
    w = np.lib.stride_tricks.sliding_window_view(arr, lookback + h)
    return w[:, :lookback].copy(), w[:, lookback:].copy()


def _train_net(net, X: np.ndarray, Y: np.ndarray, seed: int, lr: float = 2e-3, epochs: int = 200,
               batch: int = 32, patience: int = 30, weight_decay: float = 1e-4, warmup: int = 10):
    """Adam + MSE with early stopping on the most recent 15 % of windows (kept in time order).
    The best epoch is only tracked after ``warmup`` epochs: otherwise the untrained network at epoch 0
    (which outputs ~0, i.e. persistence) can win on a validation period whose drift differs from training.
    Returns (net with the best weights restored, history of train / validation loss per epoch)."""
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    n_val = max(8, int(0.15 * len(X)))
    Xt, Yt = torch.tensor(X[:-n_val], dtype=torch.float32), torch.tensor(Y[:-n_val], dtype=torch.float32)
    Xv, Yv = torch.tensor(X[-n_val:], dtype=torch.float32), torch.tensor(Y[-n_val:], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()
    best, best_state, wait, hist = np.inf, None, 0, []
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(net(Xt[idx]), Yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(net(Xv), Yv))
        hist.append((tot / len(Xt), v))
        if len(hist) <= warmup:
            continue
        if v < best - 1e-6:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, pd.DataFrame(hist, columns=["train_loss", "val_loss"])


def _rnn_net(cell: str, hidden: int, layers: int, h: int, dropout: float):
    torch = _torch()
    nn = torch.nn

    class RNNForecaster(nn.Module):
        """Reads a window of weekly changes, outputs the next h levels as offsets from the last observed level."""

        def __init__(self):
            super().__init__()
            rnn_cls = nn.LSTM if cell == "LSTM" else nn.GRU
            self.rnn = rnn_cls(1, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, h))

        def forward(self, x):                      # x: (batch, lookback)
            out, _ = self.rnn(x.unsqueeze(-1))      # (batch, lookback, hidden)
            return self.head(out[:, -1])            # (batch, h)

    return RNNForecaster()


def rnn_forecaster(cfg: dict, cell: str = "LSTM", seeds=(0,)) -> Forecaster:
    """LSTM / GRU, direct multi-horizon: input = last ``lookback`` weekly changes (divided by their sd),
    target = the next h levels minus the last level (same scale). One forward pass gives all h weeks,
    so errors do not compound as in a recursive forecast. Several seeds are averaged."""

    def run(train: pd.DataFrame, h: int) -> Fit:
        torch = _torch()
        y = train["altitude_km"].to_numpy(dtype=float)
        d = np.diff(y)
        scale = float(d.std()) or 1.0
        L = cfg["lookback"]
        X, Ylev = windows(y, L + 1, h)                       # L+1 levels give L changes
        Xd = np.diff(X, axis=1) / scale
        Yoff = (Ylev - X[:, -1:]) / scale
        x_last = torch.tensor(np.diff(y[-(L + 1):])[None, :] / scale, dtype=torch.float32)
        outs, hists = [], []
        for s in seeds:
            torch.manual_seed(s)
            net = _rnn_net(cell, cfg["hidden"], cfg.get("layers", 1), h, cfg.get("dropout", 0.1))
            net, hist = _train_net(net, Xd, Yoff, seed=s, lr=cfg.get("lr", 2e-3))
            with torch.no_grad():
                outs.append(net(x_last).numpy()[0])
            hists.append(hist)
        fc = y[-1] + np.mean(outs, axis=0) * scale
        spread = np.std(outs, axis=0) * scale if len(outs) > 1 else None
        return Fit(fc, extras={"history": hists[0], "seed_spread_km": spread})

    return run


RNN_GRID = [{"lookback": L, "hidden": hdim, "layers": 1, "dropout": 0.1, "lr": 2e-3}
            for L in (26, 52, 104) for hdim in (32, 64)]
RNN_DEFAULT = {"lookback": 52, "hidden": 64, "layers": 1, "dropout": 0.0, "lr": 1e-3}


def _patchtst_net(lookback: int, h: int, patch: int, stride: int, d_model: int, heads: int, layers: int,
                  dropout: float):
    torch = _torch()
    nn = torch.nn
    n_patch = (lookback + stride - patch) // stride + 1

    class PatchTST(nn.Module):
        """PatchTST (Nie et al., ICLR 2023), channel-independent, small: RevIN -> patches -> Transformer
        encoder -> flatten head -> reverse RevIN. Each patch of ``patch`` weeks is one token."""

        def __init__(self):
            super().__init__()
            self.pad = nn.ReplicationPad1d((0, stride))
            self.embed = nn.Linear(patch, d_model)
            self.pos = nn.Parameter(torch.randn(1, n_patch, d_model) * 0.02)
            layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.Flatten(1), nn.Dropout(dropout), nn.Linear(n_patch * d_model, h))
            self.gamma, self.beta = nn.Parameter(torch.ones(1)), nn.Parameter(torch.zeros(1))  # RevIN affine

        def forward(self, x):                                       # x: (batch, lookback) in km
            mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-4
            z = (x - mu) / sd * self.gamma + self.beta              # RevIN: remove the window's level and scale
            p = self.pad(z.unsqueeze(1)).unfold(-1, patch, stride).squeeze(1)   # (batch, n_patch, patch)
            out = self.head(self.encoder(self.embed(p) + self.pos))
            return ((out - self.beta) / (self.gamma + 1e-6)) * sd + mu          # back to km

    return PatchTST()


def patchtst_forecaster(cfg: dict, seeds=(0,)) -> Forecaster:
    """PatchTST, direct multi-horizon on the altitude level (RevIN handles the level). Loss is MSE in km."""

    def run(train: pd.DataFrame, h: int) -> Fit:
        torch = _torch()
        y = train["altitude_km"].to_numpy(dtype=float)
        L = cfg["lookback"]
        X, Y = windows(y, L, h)
        x_last = torch.tensor(y[None, -L:], dtype=torch.float32)
        outs, hists = [], []
        for s in seeds:
            torch.manual_seed(s)
            net = _patchtst_net(L, h, cfg["patch"], cfg["patch"] // 2, cfg["d_model"], cfg.get("heads", 4),
                                cfg.get("layers", 2), cfg.get("dropout", 0.2))
            net, hist = _train_net(net, X, Y, seed=s, lr=cfg.get("lr", 1e-3))
            with torch.no_grad():
                outs.append(net(x_last).numpy()[0])
            hists.append(hist)
        return Fit(np.mean(outs, axis=0), extras={"history": hists[0],
                                                  "seed_spread_km": np.std(outs, axis=0) if len(outs) > 1 else None})

    return run


PATCH_GRID = [{"lookback": L, "patch": p, "d_model": 32, "heads": 4, "layers": 2, "dropout": 0.2, "lr": 1e-3}
              for L in (52, 104) for p in (8, 16)]
PATCH_DEFAULT = {"lookback": 104, "patch": 16, "d_model": 64, "heads": 4, "layers": 3, "dropout": 0.0, "lr": 1e-3}


# ------------------------------------------------------------------ 3. Prophet, tuned
def prophet_forecaster(cfg: dict) -> Forecaster:
    def run(train: pd.DataFrame, h: int) -> Fit:
        from prophet import Prophet

        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                    changepoint_prior_scale=cfg["changepoint_prior_scale"],
                    seasonality_prior_scale=cfg["seasonality_prior_scale"],
                    changepoint_range=cfg.get("changepoint_range", 0.9), interval_width=0.95)
        m.fit(pd.DataFrame({"ds": train.index, "y": train["altitude_km"].to_numpy()}))
        fc = m.predict(m.make_future_dataframe(periods=h, freq=FREQ, include_history=False))
        return Fit(fc["yhat"].to_numpy(), fc["yhat_lower"].to_numpy(), fc["yhat_upper"].to_numpy())

    return run


PROPHET_GRID = [{"changepoint_prior_scale": c, "seasonality_prior_scale": s, "changepoint_range": r}
                for c in (0.005, 0.05, 0.5) for s in (0.1, 10.0) for r in (0.8, 0.95)]
PROPHET_DEFAULT = {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0, "changepoint_range": 0.9}  # = M2


# ------------------------------------------------------------------ 4a. AR-GARCH (volatility)
GARCH_VOLS = {"ARCH(1)": dict(vol="ARCH", p=1), "GARCH(1,1)": dict(vol="GARCH", p=1, q=1),
              "GJR-GARCH(1,1)": dict(vol="GARCH", p=1, o=1, q=1), "EGARCH(1,1)": dict(vol="EGARCH", p=1, o=1, q=1)}
GARCH_LAGS = (1, 2, 3, 4)


def _garch_fit(d: pd.Series, lags: int, vol: str):
    from arch import arch_model

    am = arch_model(d, mean="AR", lags=lags, dist="t", rescale=False, **GARCH_VOLS[vol])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return am.fit(disp="off", show_warning=False)


def garch_select(d: pd.Series) -> tuple[tuple[int, str], object, pd.DataFrame]:
    """AR(p) mean with each volatility model and Student-t errors; lowest BIC wins."""
    rows, fits = [], {}
    for lags in GARCH_LAGS:
        for vol in GARCH_VOLS:
            try:
                res = _garch_fit(d, lags, vol)
                fits[(lags, vol)] = res
                rows.append([f"AR({lags})", vol, res.aic, res.bic, res.loglikelihood])
            except Exception:
                rows.append([f"AR({lags})", vol, np.nan, np.nan, np.nan])
    table = pd.DataFrame(rows, columns=["mean", "volatility", "AIC", "BIC", "loglik"]).sort_values("BIC")
    best = min(fits, key=lambda k: fits[k].bic)
    return best, fits[best], table.reset_index(drop=True)


def _ar_mean_path(res, d: np.ndarray, lags: int, h: int) -> np.ndarray:
    """Deterministic AR mean forecast of the weekly change from the fitted parameters (Const, then AR lags)."""
    p = np.asarray(res.params, dtype=float)
    const, phi = p[0], p[1:1 + lags]
    hist = list(d[-lags:])
    out = []
    for _ in range(h):
        nxt = const + float(np.dot(phi, hist[::-1][:lags]))
        out.append(nxt)
        hist.append(nxt)
    return np.asarray(out)


def garch_forecaster(cfg: dict | None = None, sims: int = 2000, seed: int = 0) -> Forecaster:
    """AR-GARCH on the weekly change. Point forecast = AR mean integrated to km; the 95 % band comes from
    simulated change paths (with GARCH volatility and t errors) summed to levels."""

    def run(train: pd.DataFrame, h: int) -> Fit:
        y = train["altitude_km"]
        d = y.diff().dropna()
        (lags, vol), res, table = garch_select(d)
        mean_d = _ar_mean_path(res, d.to_numpy(), lags, h)
        fc = res.forecast(horizon=h, method="simulation", simulations=sims, reindex=False,
                          random_state=np.random.RandomState(seed))
        paths = float(y.iloc[-1]) + np.cumsum(fc.simulations.values[-1], axis=1)   # (sims, h)
        extras = {"spec": f"AR({lags})-{vol}, t errors", "selection": table,
                  "cond_vol": res.conditional_volatility, "vol_forecast": np.sqrt(fc.variance.values[-1]),
                  "params": res.params, "std_resid": res.std_resid, "aic": res.aic, "bic": res.bic,
                  "nu": float(res.params.get("nu", np.nan))}
        try:
            extras["arch_lm_std_resid"] = res.arch_lm_test(lags=10, standardized=True)
        except Exception:
            pass
        return Fit(float(y.iloc[-1]) + np.cumsum(mean_d), np.percentile(paths, 2.5, axis=0),
                   np.percentile(paths, 97.5, axis=0), extras)

    return run


def arch_effect_test(train: pd.DataFrame, lags: int = 10) -> dict:
    """Engle's ARCH-LM test on the residuals of a constant-volatility AR(2) for the weekly change.
    H0: no ARCH effect (constant variance). A small p justifies a GARCH-type volatility model."""
    from arch import arch_model

    d = train["altitude_km"].diff().dropna()
    res = arch_model(d, mean="AR", lags=2, vol="Constant", rescale=False).fit(disp="off", show_warning=False)
    t = res.arch_lm_test(lags=lags)
    return {"stat": float(t.stat), "p_value": float(t.pval), "lags": lags}


# ------------------------------------------------------------------ 4b. VAR on [Δ altitude, Δ F10.7]
def var_forecaster(cfg: dict | None = None, maxlags: int = 12) -> Forecaster:
    """Vector autoregression fitted by OLS on the weekly changes of altitude and solar flux; lag order by AIC.
    Also reports Granger causality (does past F10.7 help predict altitude change?) and the impulse response."""

    def run(train: pd.DataFrame, h: int) -> Fit:
        from statsmodels.tsa.api import VAR

        d2 = pd.DataFrame({"d_altitude": train["altitude_km"].diff(),
                           "d_f107": train["f107_sfu"].diff()}).dropna().asfreq(FREQ)
        model = VAR(d2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sel = model.select_order(maxlags=maxlags)
        p = max(1, int(sel.selected_orders["aic"]))
        res = model.fit(p)
        fc = res.forecast(d2.to_numpy()[-p:], h)
        mid, lo, hi = res.forecast_interval(d2.to_numpy()[-p:], h, alpha=0.05)
        gc = res.test_causality("d_altitude", ["d_f107"], kind="f")
        gc_rev = res.test_causality("d_f107", ["d_altitude"], kind="f")
        irf = res.irf(26).irfs[:, 0, 1]   # response of Δaltitude to a +1 sfu change in F10.7
        last = float(train["altitude_km"].iloc[-1])
        extras = {"order": p, "lag_table": pd.DataFrame(sel.ics).rename_axis("lag").reset_index(),
                  "granger_p": float(gc.pvalue), "granger_F": float(gc.test_statistic),
                  "granger_reverse_p": float(gc_rev.pvalue), "irf_cum_km_per_sfu": np.cumsum(irf),
                  "stable": bool(res.is_stable()), "aic": float(res.aic), "resid": res.resid["d_altitude"]}
        return Fit(last + np.cumsum(fc[:, 0]), extras=extras)

    return run


# ------------------------------------------------------------------ model significance
def diebold_mariano(actual: np.ndarray, f1: np.ndarray, f2: np.ndarray) -> tuple[float, float]:
    """Diebold-Mariano test on squared errors with the Harvey-Leybourne-Newbold small-sample correction and a
    Newey-West variance (bandwidth T^(1/3)), because multi-step errors from one origin are autocorrelated.
    Negative statistic: f1 is more accurate. Returns (statistic, two-sided p)."""
    m = ~np.isnan(actual) & ~np.isnan(f1) & ~np.isnan(f2)
    dlt = (actual[m] - f1[m]) ** 2 - (actual[m] - f2[m]) ** 2
    T = len(dlt)
    if T < 10 or np.allclose(dlt, 0):
        return np.nan, np.nan
    bw = int(np.floor(T ** (1 / 3)))
    dc = dlt - dlt.mean()
    lrv = dc @ dc / T + 2 * sum((1 - k / (bw + 1)) * (dc[k:] @ dc[:-k]) / T for k in range(1, bw + 1))
    if lrv <= 0:
        return np.nan, np.nan
    dm = dlt.mean() / np.sqrt(lrv / T)
    stat = dm * np.sqrt((T - 1) / T)  # Harvey-Leybourne-Newbold factor for h = 1
    return float(stat), float(2 * stats.t.sf(abs(stat), df=T - 1))


# ------------------------------------------------------------------ the whole Milestone 3 run
MODEL_SPECS = {
    # name: (available?, grid, default, maker(cfg, seeds) -> Forecaster)
    "XGBoost": (lambda: HAS_XGBOOST, XGB_GRID, XGB_DEFAULT, lambda c, s: xgb_forecaster(c)),
    "LSTM": (lambda: HAS_TORCH, RNN_GRID, RNN_DEFAULT, lambda c, s: rnn_forecaster(c, "LSTM", s)),
    "GRU": (lambda: HAS_TORCH, RNN_GRID, RNN_DEFAULT, lambda c, s: rnn_forecaster(c, "GRU", s)),
    "PatchTST": (lambda: HAS_TORCH, PATCH_GRID, PATCH_DEFAULT, lambda c, s: patchtst_forecaster(c, s)),
    "Prophet (tuned)": (lambda: HAS_PROPHET, PROPHET_GRID, PROPHET_DEFAULT, lambda c, s: prophet_forecaster(c)),
}


def run_advanced(weekly: pd.DataFrame, log: Callable[[str], None] = print,
                 only: set[str] | None = None) -> dict:
    """Tune, refit and score every available Milestone 3 model on the Milestone 2 split.

    Returns a bundle: preds (test weeks, one column per model + ``actual``), metrics (METRIC_COLUMNS),
    tuning tables, tuning summary (default vs tuned), validation RMSE per model, extras per model, notes.
    """
    train, test = train_test(weekly)
    h, idx = len(test), test.index
    preds = pd.DataFrame({"actual": test["altitude_km"].where(test["observed"])}, index=idx)
    bands, rows, tuning, summary, extras, val_rmse, notes, timing = {}, [], {}, [], {}, {}, {}, {}
    actual = preds["actual"].to_numpy(dtype=float)

    def score(name, fit: Fit, spec, aic=np.nan, lb=np.nan):
        preds[name] = np.asarray(fit.forecast, dtype=float)
        if fit.lower is not None:
            bands[name] = pd.DataFrame({"lower": fit.lower, "upper": fit.upper}, index=idx)
        rows.append(metric_row(preds["actual"], preds[name], name, FAMILY_M3.get(name, "Advanced"), spec, aic, lb))
        extras[name] = fit.extras

    for name, (available, grid, default, maker) in MODEL_SPECS.items():
        if only and name not in only:
            continue
        if not available():
            notes[name] = f"skipped: library {INSTALL_HINT}"
            log(f"{name}: skipped ({notes[name]})")
            continue
        t0 = time.time()
        log(f"{name}: tuning {len(grid)} configurations x {N_FOLDS} validation folds")
        best, table = tune(name, lambda c: maker(c, (0,)), grid, train, log)
        tuning[name] = table
        val_rmse[name] = float(table.iloc[0]["val_rmse_mean"])
        default_val = float(np.nanmean(validate(lambda c: maker(c, (0,)), default, train)))
        log(f"{name}: refitting best ({_cfg_str(best)}) on all {len(train)} training weeks")
        fit = maker(best, FINAL_SEEDS)(train, h)
        dfit = maker(default, FINAL_SEEDS)(train, h)
        score(name, fit, f"tuned: {_cfg_str(best)}")
        summary.append({"model": name, "default_config": _cfg_str(default), "default_val_rmse": default_val,
                        "tuned_config": _cfg_str(best), "tuned_val_rmse": val_rmse[name],
                        "default_test_rmse": _rmse(actual, np.asarray(dfit.forecast, dtype=float)),
                        "tuned_test_rmse": rows[-1][3]})
        preds[f"{name} (default)"] = np.asarray(dfit.forecast, dtype=float)
        timing[name] = round(time.time() - t0, 1)
        log(f"{name}: test RMSE {rows[-1][3]:.3f} km (default config {summary[-1]['default_test_rmse']:.3f} km), "
            f"{timing[name]} s")

    if HAS_ARCH and (not only or "AR-GARCH" in only):
        t0 = time.time()
        log("AR-GARCH: ARCH-LM test, BIC selection over 4 mean x 4 volatility specs, simulation band")
        try:
            lm = arch_effect_test(train)
            gf = garch_forecaster()
            val_rmse["AR-GARCH"] = float(np.nanmean(validate(lambda c: gf, {}, train)))
            fit = gf(train, h)
            lb = _lb(fit.extras["std_resid"])
            fit.extras["arch_lm"] = lm
            score("AR-GARCH", fit, fit.extras["spec"], fit.extras["aic"], lb)
            timing["AR-GARCH"] = round(time.time() - t0, 1)
            log(f"AR-GARCH: {fit.extras['spec']}, test RMSE {rows[-1][3]:.3f} km")
        except Exception as exc:
            notes["AR-GARCH"] = f"failed: {exc}"
            log(f"AR-GARCH failed: {exc}")
    elif not HAS_ARCH:
        notes["AR-GARCH"] = f"skipped: arch {INSTALL_HINT}"

    if HAS_STATSMODELS and "f107_sfu" in weekly and (not only or "VAR" in only):
        t0 = time.time()
        log("VAR: lag order by AIC (max 12), Granger causality, impulse response")
        try:
            vf = var_forecaster()
            val_rmse["VAR"] = float(np.nanmean(validate(lambda c: vf, {}, train)))
            fit = vf(train, h)
            score("VAR", fit, f"VAR({fit.extras['order']}) on Δ[altitude, F10.7], OLS",
                  fit.extras["aic"], _lb(fit.extras["resid"]))
            timing["VAR"] = round(time.time() - t0, 1)
            log(f"VAR: order {fit.extras['order']}, Granger p = {fit.extras['granger_p']:.3f}, "
                f"test RMSE {rows[-1][3]:.3f} km")
        except Exception as exc:
            notes["VAR"] = f"failed: {exc}"
            log(f"VAR failed: {exc}")

    # Ensemble of the three advanced models with the lowest VALIDATION error (chosen without the test year)
    top = sorted((m for m in val_rmse if m in preds), key=val_rmse.get)[:3]
    if len(top) >= 2:
        preds["Ensemble (top 3)"] = preds[top].mean(axis=1)
        score("Ensemble (top 3)", Fit(preds["Ensemble (top 3)"].to_numpy()), "mean of " + ", ".join(top))
        notes["Ensemble (top 3)"] = "members picked by validation RMSE, not by test RMSE"

    metrics = pd.DataFrame(rows, columns=METRIC_COLUMNS).sort_values("RMSE_km").reset_index(drop=True)
    metrics["val_RMSE_km"] = metrics["model"].map(val_rmse)
    return {"weekly": weekly, "preds": preds, "bands": bands, "metrics": metrics, "tuning": tuning,
            "tuning_summary": pd.DataFrame(summary), "val_rmse": val_rmse, "extras": extras, "notes": notes,
            "timing": timing, "ensemble_members": top,
            "split": {"train_weeks": len(train), "test_start": idx[0].date(), "test_end": idx[-1].date(),
                      "val_origins": [train.index[o].date() for o in cv_origins(len(train))]}}


def _lb(resid, lags: int = 10) -> float:
    if not HAS_STATSMODELS or resid is None:
        return np.nan
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = pd.Series(np.asarray(resid, dtype=float)).dropna()
    return float(acorr_ljungbox(r, lags=[lags]).iloc[0]["lb_pvalue"]) if len(r) > 20 else np.nan


def combine(m2_preds: pd.DataFrame, m2_table: pd.DataFrame, m3: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One prediction frame and one metric table for every model of Milestones 2 and 3 (same test weeks)."""
    p3 = m3["preds"].drop(columns=["actual"])
    p3 = p3[[c for c in p3.columns if not c.endswith("(default)")]]
    preds = m2_preds.join(p3, how="left")
    t2 = m2_table.assign(phase="Milestone 2", val_RMSE_km=np.nan)
    t3 = m3["metrics"].assign(phase="Milestone 3")
    table = pd.concat([t2, t3], ignore_index=True).sort_values("RMSE_km").reset_index(drop=True)
    return preds, table


def significance(preds: pd.DataFrame, table: pd.DataFrame, reference: list[str]) -> pd.DataFrame:
    """Diebold-Mariano test of every Milestone 3 model against each reference model (e.g. persistence and the
    best classical model). p < 0.05 means the accuracy difference is unlikely to be luck on this test year."""
    a = preds["actual"].to_numpy(dtype=float)
    rows = []
    for m in table.loc[table["phase"] == "Milestone 3", "model"]:
        for ref in reference:
            if ref in preds and m in preds and ref != m:
                s, p = diebold_mariano(a, preds[m].to_numpy(dtype=float), preds[ref].to_numpy(dtype=float))
                verdict = ("no significant difference" if not p < 0.05 else
                           f"{m} significantly better" if s < 0 else f"{ref} significantly better")
                rows.append([m, ref, s, p, verdict])
    return pd.DataFrame(rows, columns=["model", "versus", "DM_stat", "p_value", "verdict"])
