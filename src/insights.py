"""Milestone 3: turning forecasts into findings and actions for the people who plan ISS reboosts.

* error_by_horizon   how fast each model's error grows with weeks ahead (how far ahead to trust it)
* regime_errors      error in reboost weeks vs quiet decay weeks (where models fail, and why)
* reboost_alert      operational early warning: weeks until the station decays to a chosen altitude floor
* yearly_volatility  how the GARCH volatility moved with reboost frequency and the solar cycle
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.advanced_models import RISE_KM


def error_by_horizon(preds: pd.DataFrame, models: list[str], block: int = 4) -> pd.DataFrame:
    """Mean absolute error in blocks of ``block`` weeks ahead (rows: horizon block, columns: model)."""
    a = preds["actual"]
    out = {m: (preds[m] - a).abs().to_numpy() for m in models if m in preds}
    df = pd.DataFrame(out)
    df["block"] = (np.arange(len(df)) // block + 1) * block
    return df.groupby("block").mean()


def regime_errors(preds: pd.DataFrame, weekly: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """RMSE over test weeks that contain a reboost (weekly mean change > RISE_KM) and over quiet decay weeks."""
    change = weekly["altitude_km"].diff().reindex(preds.index)
    burn = change > RISE_KM
    rows = []
    for m in models:
        if m not in preds:
            continue
        e = preds[m] - preds["actual"]
        rows.append([m, float(np.sqrt(np.nanmean(e[burn] ** 2))), float(np.sqrt(np.nanmean(e[~burn] ** 2))),
                     int(burn.sum()), int((~burn).sum())])
    return pd.DataFrame(rows, columns=["model", "RMSE_reboost_weeks", "RMSE_quiet_weeks", "n_reboost", "n_quiet"])


def forecast_bias(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Mean error (forecast - actual, km) and the forecast's own drift over the test year (last - first week, km).
    A model can have a small RMSE simply because its drift matches the year's level change."""
    rows = []
    for m in models:
        if m in preds:
            f = preds[m]
            rows.append([m, float((f - preds["actual"]).mean()), float(f.iloc[-1] - f.iloc[0])])
    return pd.DataFrame(rows, columns=["model", "bias_km", "drift_km"])


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def reboost_alert(current_km: float, decay_km_per_day: float, floor_km: float, lead_weeks: int = 4,
                  as_of: pd.Timestamp | None = None) -> dict:
    """Early warning for reboost planning.

    If no burn happens, the station loses ``decay_km_per_day`` every day (drag only, the 'decay only' path).
    The weeks until it reaches ``floor_km`` is the window flight controllers have to schedule a reboost.
    A burn takes planning (propellant, docking schedule), so the alert turns amber ``lead_weeks`` before the
    floor and red when the floor is already reached.

    Design choice: we use the drag-only path, not a model's mean forecast. Mean forecasts already contain
    'average' future reboosts, which would hide exactly the risk this alert is meant to show.
    """
    margin = current_km - floor_km
    if decay_km_per_day <= 0 or np.isnan(decay_km_per_day):
        return {"status": "unknown", "weeks_left": np.nan, "latest_burn": None, "margin_km": margin,
                "message": "Decay rate not available."}
    weeks_left = margin / (decay_km_per_day * 7)
    status = "red" if weeks_left <= 0 else "amber" if weeks_left <= lead_weeks else "green"
    latest = (as_of + pd.Timedelta(weeks=max(weeks_left - lead_weeks, 0))) if as_of is not None else None
    msg = {"red": f"Below the {floor_km:.0f} km floor: a reboost is due now.",
           "amber": f"About {weeks_left:.1f} weeks to the {floor_km:.0f} km floor: inside the {lead_weeks}-week "
                    "planning window, schedule the next burn.",
           "green": f"About {weeks_left:.1f} weeks of margin above {floor_km:.0f} km at the current drag."}[status]
    return {"status": status, "weeks_left": weeks_left, "latest_burn": latest, "margin_km": margin, "message": msg}


def yearly_volatility(cond_vol: pd.Series, weekly: pd.DataFrame) -> pd.DataFrame:
    """Per year: mean GARCH conditional volatility of the weekly change, reboost weeks and mean F10.7."""
    change = weekly["altitude_km"].diff()
    df = pd.DataFrame({"vol": cond_vol, "burn": change > RISE_KM})
    if "f107_sfu" in weekly:
        df["f107"] = weekly["f107_sfu"]
    g = df.dropna(subset=["vol"]).groupby(df.dropna(subset=["vol"]).index.year)
    out = g.agg(mean_volatility_km=("vol", "mean"), reboost_weeks=("burn", "sum"))
    if "f107" in df:
        out["mean_f107_sfu"] = g["f107"].mean()
    return out.rename_axis("year").reset_index()


def key_findings(table: pd.DataFrame, m3: dict, regime: pd.DataFrame | None = None) -> list[str]:
    """Short findings computed from the results (used by the dashboard and the report)."""
    t = table.set_index("model")
    out = []
    best = table.iloc[0]
    adv = table[table["phase"] == "Milestone 3"]
    cls = table[table["family"].isin(["Classical", "Seasonal", "Exogenous", "Multivariate"]) &
                (table["phase"] == "Milestone 2")]
    if len(adv) and len(cls):
        a, c = adv.iloc[0], cls.iloc[0]
        rel = 1 - a["RMSE_km"] / c["RMSE_km"]
        out.append(f"**Best advanced model: {a['model']}** with RMSE {a['RMSE_km']:.3f} km, "
                   f"{'better' if rel > 0 else 'worse'} than the best classical model {c['model']} "
                   f"({c['RMSE_km']:.3f} km) by {abs(rel):.0%}.")
    if not len(adv) or best["model"] != adv.iloc[0]["model"]:
        out.append(f"**Lowest error overall: {best['model']}** ({best['RMSE_km']:.3f} km RMSE, MAPE {best['MAPE_pct']:.3f} %).")
    else:
        out.append(f"**{best['model']} is also the lowest error of all {len(table)} models** (MAPE {best['MAPE_pct']:.3f} %).")
    if "Persistence" in t.index:
        beat = int((adv["RMSE_km"] < t.loc["Persistence", "RMSE_km"]).sum())
        out.append(f"**{beat} of {len(adv)} advanced models beat persistence** "
                   f"({t.loc['Persistence', 'RMSE_km']:.3f} km), the bar any forecast must clear.")
    ts = m3.get("tuning_summary")
    if ts is not None and len(ts):
        g = (1 - ts["tuned_val_rmse"] / ts["default_val_rmse"]).set_axis(ts["model"]).sort_values(ascending=False)
        big = [f"{m} {v:.0%}" for m, v in g.items() if v >= 0.05]
        out.append(f"**Tuning mattered for {len(big)} of {len(g)} models** (validation error cut by "
                   f"{', '.join(big) or 'under 5 % everywhere'}); "
                   f"{'the others were already near their best with library defaults' if len(big) < len(g) else 'all improved'}.")
    if regime is not None and len(regime):
        r = regime.mean(numeric_only=True)
        out.append(f"**Reboost weeks are the hard part:** average RMSE {r['RMSE_reboost_weeks']:.2f} km in weeks "
                   f"with a burn vs {r['RMSE_quiet_weeks']:.2f} km in quiet weeks.")
    v = m3.get("extras", {}).get("VAR", {})
    if "granger_p" in v:
        sig = v["granger_p"] < 0.05
        out.append(f"**Solar flux {'does' if sig else 'does not'} Granger-cause altitude change** at the weekly "
                   f"scale ({_p(v['granger_p'])}): {'past F10.7 adds forecasting information' if sig else 'drag effects are absorbed by the reboost schedule'}.")
    g = m3.get("extras", {}).get("AR-GARCH", {})
    if "arch_lm" in g:
        out.append(f"**Volatility is not constant** (ARCH-LM {_p(g['arch_lm']['p_value'])}); "
                   f"{g['spec']} models the burn-driven bursts.")
    return out
