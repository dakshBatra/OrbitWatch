"""Part A of the hybrid model: continuous orbital decay between candidate reboosts.

For each interval between events, fit ``altitude = intercept + slope * t`` (t in days)
by ordinary least squares. Decay rate = -slope (km/day), x 30.44 for km/month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 30.44            # mean Gregorian month, used for every km/day -> km/month conversion
REFERENCE_KM_PER_MONTH = 2.0      # rough reference only; real decay varies with solar activity
INTERVAL_COLUMNS = ["interval_start", "interval_end", "duration_days", "n_obs", "start_altitude_km",
                    "end_altitude_km", "slope_km_per_day", "decay_km_per_month", "r2", "rmse_km",
                    "intercept_km", "flag"]


def fit_decay_intervals(daily: pd.DataFrame, events: pd.DataFrame, buffer_days: int = 1,
                        min_points: int = 7, min_r2: float = 0.5) -> pd.DataFrame:
    """Fit a straight line to every inter-event interval with at least ``min_points`` observed days.

    The maneuver transition is excluded: days from ``event_date - buffer_days`` to
    ``end_date + buffer_days`` belong to no interval. Flags:
    ``ok`` | ``net rise`` (slope > 0) | ``low R2`` (R2 < min_r2) | ``short`` (< 14 days).
    """
    obs = daily["altitude_km"].dropna()
    if obs.empty:
        return pd.DataFrame(columns=INTERVAL_COLUMNS)
    buf = pd.Timedelta(days=buffer_days)
    one = pd.Timedelta(days=1)
    starts = [obs.index[0]] + [pd.Timestamp(d) + buf + one for d in events["end_date"]]
    ends = [pd.Timestamp(d) - buf - one for d in events["event_date"]] + [obs.index[-1]]

    rows = []
    for start, end in zip(starts, ends):
        seg = obs[(obs.index >= start) & (obs.index <= end)]
        if len(seg) < min_points:
            continue
        t = (seg.index - seg.index[0]).days.to_numpy(dtype=float)
        y = seg.to_numpy()
        slope, intercept = np.polyfit(t, y, 1)
        resid = y - (intercept + slope * t)
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
        duration = int(t[-1]) + 1
        flag = ("net rise" if slope > 0 else "low R2" if not r2 >= min_r2
                else "short" if duration < 14 else "ok")
        rows.append([seg.index[0], seg.index[-1], duration, len(seg), y[0], y[-1], slope,
                     -slope * DAYS_PER_MONTH, r2, np.sqrt((resid ** 2).mean()), intercept, flag])
    out = pd.DataFrame(rows, columns=INTERVAL_COLUMNS)
    num = ["start_altitude_km", "end_altitude_km", "decay_km_per_month", "r2", "rmse_km", "intercept_km"]
    out[num] = out[num].astype(float).round(4)
    out["slope_km_per_day"] = out["slope_km_per_day"].astype(float).round(5)
    return out


def decay_summary(intervals: pd.DataFrame) -> dict:
    """Mean / median / spread of decay rates over the reliable (``ok``) intervals."""
    rates = intervals.loc[intervals["flag"] == "ok", "decay_km_per_month"]
    median = rates.median() if len(rates) else np.nan
    return {
        "intervals_fitted": len(intervals),
        "reliable_intervals": len(rates),
        "mean_km_per_month": rates.mean(),
        "median_km_per_month": median,
        "std_km_per_month": rates.std(),
        "min_km_per_month": rates.min(),
        "max_km_per_month": rates.max(),
        "reference_km_per_month": REFERENCE_KM_PER_MONTH,
        "median_minus_reference": median - REFERENCE_KM_PER_MONTH,
    }


def pooled_decay_rate(intervals: pd.DataFrame) -> float:
    """Time-weighted mean decay (km/day, positive = losing altitude) over reliable intervals.

    Weighting by observed days makes it total altitude lost / total time, the quantity that must
    balance mean jump / mean interval in the hybrid model. NaN if no interval is reliable.
    """
    ok = intervals[intervals["flag"] == "ok"]
    return float(-np.average(ok["slope_km_per_day"], weights=ok["n_obs"])) if len(ok) else float("nan")
