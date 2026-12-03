"""Descriptive (Milestone 1) analysis of the daily altitude series.

Nothing here fits or forecasts a model; it only describes the observed data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_change(daily: pd.DataFrame) -> pd.DataFrame:
    """Altitude change since the previous *observed* day.

    ``delta_km = altitude_t - altitude_prev``; ``gap_days`` is the number of days
    between the two observations (1 = consecutive days).
    """
    s = daily["altitude_km"].dropna()
    out = pd.DataFrame({"altitude_km": s, "delta_km": s.diff()})
    out["gap_days"] = s.index.to_series().diff().dt.days
    return out.dropna(subset=["delta_km"])


def rolling_stats(daily: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    """Rolling mean and standard deviation of altitude (time-based window)."""
    s = daily["altitude_km"]
    roll = s.rolling(f"{window_days}D", min_periods=max(2, window_days // 3))
    return pd.DataFrame({"altitude_km": s, "rolling_mean": roll.mean(), "rolling_std": roll.std()})


def non_reboost_changes(daily: pd.DataFrame, events: pd.DataFrame, buffer_days: int = 1) -> pd.DataFrame:
    """Daily changes on consecutive days, excluding days near candidate reboosts.

    This approximates the drag-driven daily decay that the sawtooth's slopes show.
    """
    changes = daily_change(daily)
    changes = changes[changes["gap_days"] == 1]
    mask = pd.Series(False, index=changes.index)
    for _, ev in events.iterrows():
        lo = ev["event_date"] - pd.Timedelta(days=buffer_days)
        hi = ev["end_date"] + pd.Timedelta(days=buffer_days)
        mask |= (changes.index >= lo) & (changes.index <= hi)
    return changes[~mask]


def classical_decomposition(series: pd.Series, period: int) -> pd.DataFrame:
    """Additive decomposition: series = trend + seasonal + residual.

    Trend is a centred moving average of length ``period``; the seasonal
    component is the mean detrended value at each position in the cycle.
    The input must be gap-free (interpolate first and say so).
    """
    if series.isna().any():
        raise ValueError("Series has gaps; interpolate before decomposing.")
    if len(series) < 2 * period:
        raise ValueError(f"Need at least {2 * period} points for period={period}; got {len(series)}.")
    trend = series.rolling(period, center=True).mean()
    detrended = series - trend
    position = np.arange(len(series)) % period
    seasonal_means = detrended.groupby(position).mean()
    seasonal = pd.Series((seasonal_means - seasonal_means.mean()).to_numpy()[position], index=series.index)
    return pd.DataFrame({
        "observed": series, "trend": trend, "seasonal": seasonal, "residual": series - trend - seasonal,
    })


def yearly_summary(daily: pd.DataFrame, events: pd.DataFrame, decay: pd.DataFrame) -> pd.DataFrame:
    """Per-year descriptive statistics for the dataset-description slide."""
    alt = daily["altitude_km"]
    by_year = alt.groupby(alt.index.year)
    summary = pd.DataFrame({
        "observed_days": by_year.count(),
        "missing_days": by_year.apply(lambda s: int(s.isna().sum())),
        "mean_altitude_km": by_year.mean(),
        "min_altitude_km": by_year.min(),
        "max_altitude_km": by_year.max(),
    })
    summary["candidate_reboosts"] = (
        events.groupby(pd.to_datetime(events["event_date"]).dt.year).size() if len(events) else 0
    )
    summary["median_daily_decay_km"] = decay["delta_km"].groupby(decay.index.year).median()
    summary.index.name = "year"
    return summary.fillna({"candidate_reboosts": 0}).round(3)
