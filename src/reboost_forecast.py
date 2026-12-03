"""Part B of the hybrid model: timing of reboost-like events, and the combined hybrid forecast.

The event model is empirical: it uses only the observed intervals between candidate
events. The probability of an event within ``h`` days, given ``e`` days since the
last one, is the conditional empirical probability

    P(T <= e + h | T > e) = #{intervals in (e, e + h]} / #{intervals > e}

No date produced here is an official NASA schedule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (7, 14, 30)
MIN_INTERVALS = 5      # fewer intervals -> estimates are labeled illustrative, no probability
MIN_AT_RISK = 3        # intervals longer than the elapsed time needed for a conditional probability


def event_intervals(events: pd.DataFrame) -> pd.Series:
    """Days between consecutive candidate event start dates (indexed by the later event)."""
    dates = pd.DatetimeIndex(pd.to_datetime(events["event_date"])).sort_values()
    return pd.Series(dates, index=dates).diff().dt.days.dropna().astype(int).rename("interval_days")


def interval_stats(intervals: pd.Series) -> dict:
    """Descriptive statistics of the inter-event intervals (days)."""
    return {"n_intervals": len(intervals), "mean_days": intervals.mean(), "median_days": intervals.median(),
            "std_days": intervals.std(), "min_days": intervals.min(), "max_days": intervals.max()}


def conditional_probability(intervals: pd.Series, elapsed_days: int, horizon_days: int) -> float | None:
    """Empirical P(next interval <= elapsed + horizon | next interval > elapsed); None if no interval exceeds elapsed."""
    at_risk = intervals[intervals > elapsed_days]
    if at_risk.empty:
        return None
    return float((at_risk <= elapsed_days + horizon_days).mean())


def forecast_next_event(events: pd.DataFrame, as_of: pd.Timestamp, horizons=HORIZONS) -> dict:
    """Naive next-event date, conditional 10-90 % window and window probabilities.

    ``as_of`` is the last observed day; elapsed time is measured from the last candidate event.
    """
    iv = event_intervals(events)
    fc = {"method": "Empirical inter-event intervals (conditional on time since last event)",
          "n_events": len(events), "n_intervals": len(iv), "as_of": pd.Timestamp(as_of).date()}
    if len(iv) < 2:
        fc["status"] = "insufficient: need at least 3 candidate events for any interval statistics"
        return fc
    last = pd.Timestamp(events["event_date"].max())
    elapsed = int((pd.Timestamp(as_of) - last).days)
    median = float(iv.median())
    at_risk = iv[iv > elapsed]
    fc.update(last_event=last.date(), elapsed_days=elapsed, median_interval_days=median,
              naive_next_date=(last + pd.Timedelta(days=round(median))).date(),
              intervals_longer_than_elapsed=len(at_risk))
    reliable = len(iv) >= MIN_INTERVALS
    fc["status"] = "ok" if reliable else f"illustrative only: fewer than {MIN_INTERVALS} intervals"
    if at_risk.empty:
        fc["status"] = "elapsed time exceeds every historical interval; no empirical window"
        return fc
    lo, hi = (at_risk.quantile([0.1, 0.9]) if reliable else (at_risk.min(), at_risk.max()))
    fc["window_start"] = (last + pd.Timedelta(days=round(lo))).date()
    fc["window_end"] = (last + pd.Timedelta(days=round(hi))).date()
    fc["window_rule"] = "10th-90th percentile of intervals longer than elapsed" if reliable else "min-max"
    for h in horizons:
        ok = reliable and len(at_risk) >= MIN_AT_RISK
        fc[f"p_within_{h}d"] = conditional_probability(iv, elapsed, h) if ok else None
    return fc


def hybrid_paths(last_altitude: float, decay_km_per_day: float, intervals, jumps, elapsed_days: int,
                 horizon_days: int, n_sims: int = 500, seed: int = 42) -> np.ndarray:
    """Monte Carlo altitude paths for days 1..horizon after the last observation.

    Each path = linear decay (Part A) + reboost jumps (Part B). The first event time is
    drawn from historical intervals longer than ``elapsed_days``; later gaps and jump
    sizes are resampled from history. With no intervals or jumps, every path is the
    no-reboost decay line. Shape: (n_sims, horizon_days).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, horizon_days + 1)
    base = last_altitude - decay_km_per_day * t
    iv, jumps = np.asarray(intervals, dtype=float), np.asarray(jumps, dtype=float)
    if iv.size == 0 or jumps.size == 0:
        return np.tile(base, (n_sims, 1))
    at_risk = iv[iv > elapsed_days]
    # shortcut: if elapsed exceeds every interval ("overdue"), assume the next event is tomorrow
    first = rng.choice(at_risk, n_sims) - elapsed_days if at_risk.size else np.ones(n_sims)
    k = int(np.ceil(horizon_days / max(iv.min(), 1))) + 1
    days = np.cumsum(np.column_stack([first, rng.choice(iv, (n_sims, k - 1))]), axis=1)
    added = np.zeros((n_sims, horizon_days + 2))
    cols = np.clip(days, 0, horizon_days + 1).astype(int)   # beyond-horizon events land in a dropped column
    np.add.at(added, (np.arange(n_sims)[:, None], cols), rng.choice(jumps, (n_sims, k)))
    return base + np.cumsum(added, axis=1)[:, 1:horizon_days + 1]
