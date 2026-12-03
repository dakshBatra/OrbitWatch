"""Candidate reboost detection.

Two methods:
1. Threshold rule (always available): a day whose mean altitude rose by more than
   ``threshold_km`` since the previous observed day is flagged.
2. Change-point detection (optional, needs ``ruptures``): PELT finds where the mean
   of the daily-change series shifts; segments with a net rise become candidates.

Every detection is a *candidate*: without NASA maneuver records it is not a
confirmed engine burn, so precision/recall are never computed here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.eda import daily_change

try:
    import ruptures as rpt
except ImportError:  # optional dependency; the threshold method still works
    rpt = None

EVENT_COLUMNS = ["event_date", "end_date", "altitude_before_km", "altitude_after_km",
                 "jump_km", "days_flagged", "score"]


class ChangePointUnavailable(RuntimeError):
    """Raised when change-point detection is requested but ``ruptures`` is not installed."""


def noise_scale(daily: pd.DataFrame) -> float:
    """Robust standard deviation (1.4826 x MAD) of consecutive-day altitude changes, in km."""
    changes = daily_change(daily)
    d = changes.loc[changes["gap_days"] == 1, "delta_km"]
    if d.empty:
        return float("nan")
    return float(1.4826 * (d - d.median()).abs().median())


def _events_from_days(daily: pd.DataFrame, days, min_separation_days: int,
                      min_jump_km: float) -> pd.DataFrame:
    """Merge flagged days closer than ``min_separation_days`` into events and measure each jump."""
    days = pd.DatetimeIndex(days).sort_values()
    if days.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    obs = daily["altitude_km"].dropna()
    group_id = (days.to_series().diff().dt.days > min_separation_days).cumsum().to_numpy()
    rows = []
    for g in np.unique(group_id):
        grp = days[group_id == g]
        start, end = grp[0], grp[-1]
        before = obs[obs.index < start]
        alt_before = before.iloc[-1] if len(before) else np.nan
        rows.append([start, end, alt_before, obs.loc[end], obs.loc[end] - alt_before, len(grp)])
    out = pd.DataFrame(rows, columns=EVENT_COLUMNS[:-1])
    out = out[out["jump_km"] >= min_jump_km].reset_index(drop=True)
    sigma = noise_scale(daily)
    # Detection score: jump size in units of day-to-day noise (larger = more clearly a jump).
    out["score"] = out["jump_km"] / sigma if sigma > 0 else np.nan
    num = ["altitude_before_km", "altitude_after_km", "jump_km", "score"]
    out[num] = out[num].astype(float).round(3)
    return out


def detect_threshold(daily: pd.DataFrame, threshold_km: float = 0.5, min_separation_days: int = 3,
                     min_jump_km: float = 0.0) -> pd.DataFrame:
    """Threshold detector: flag days with ``delta_km > threshold_km``.

    A burn usually spreads over two daily means, so flags closer than
    ``min_separation_days`` merge into one event. Events whose total jump is
    below ``min_jump_km`` are dropped.
    """
    changes = daily_change(daily)
    flagged = changes.index[changes["delta_km"] > threshold_km]
    return _events_from_days(daily, flagged, min_separation_days, min_jump_km)


def detect_changepoints(daily: pd.DataFrame, min_jump_km: float = 0.5, min_separation_days: int = 3,
                        penalty: float | None = None) -> pd.DataFrame:
    """Change-point detector (PELT, L2 cost) on the daily-change series.

    Segments whose mean daily change is positive and whose total rise exceeds
    ``min_jump_km`` become candidate events. The default penalty is BIC-like:
    ``2 * ln(n) * sigma^2`` with sigma the robust noise scale.
    """
    if rpt is None:
        raise ChangePointUnavailable("Change-point detection needs the optional package 'ruptures' "
                                     "(pip install ruptures). The threshold detector still works.")
    changes = daily_change(daily)
    x = changes["delta_km"].to_numpy()
    if len(x) < 10:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    if penalty is None:
        penalty = 2 * np.log(len(x)) * max(noise_scale(daily), 1e-3) ** 2
    breaks = rpt.Pelt(model="l2", min_size=1, jump=1).fit(x.reshape(-1, 1)).predict(pen=penalty)
    days, start = [], 0
    for end in breaks:
        seg = x[start:end]
        if seg.mean() > 0 and seg.sum() > min_jump_km:
            days.extend(changes.index[start:end])
        start = end
    return _events_from_days(daily, days, min_separation_days, min_jump_km)


def compare_event_sets(a: pd.DataFrame, b: pd.DataFrame, tolerance_days: int = 3) -> dict:
    """Count events found by both methods (start dates within ``tolerance_days``) or only one."""
    da, db = pd.DatetimeIndex(a["event_date"]), pd.DatetimeIndex(b["event_date"])
    matched_a = sum(bool(len(db)) and np.abs((db - d).days).min() <= tolerance_days for d in da)
    matched_b = sum(bool(len(da)) and np.abs((da - d).days).min() <= tolerance_days for d in db)
    return {"both": int(matched_a), "threshold_only": int(len(da) - matched_a),
            "changepoint_only": int(len(db) - matched_b)}
