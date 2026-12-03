"""OrbitWatch planning tools: reboost what-if plans, orbit lifetime without reboosts, year-vs-year comparison.

All three build on quantities the analysis already measures (the drag-only decay rate between burns, the
reboost events and F10.7). They are planning aids with simple physics, not an operational propagator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .decay_model import DAYS_PER_MONTH

# Rough thresholds for the lifetime estimator. Below ~200 km the orbit decays within days.
LIFETIME_LEVELS_KM = (380.0, 350.0, 300.0, 250.0, 200.0)
SOLAR_SCENARIOS = {"Solar minimum": 70.0, "Average Sun": 120.0, "Solar maximum": 190.0}


# ------------------------------------------------------------------ what-if reboost planner ----
def plan_path(start_km: float, start: pd.Timestamp, decay_km_per_day: float, burns: list[tuple],
              days: int) -> pd.Series:
    """Daily altitude for ``days`` days: steady drag plus the planned burns.

    ``burns`` holds (date, raise_km) pairs; a burn raises the altitude from its day on. Burns outside the
    window are ignored.
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    idx = pd.date_range(pd.Timestamp(start).normalize(), periods=days + 1, freq="D")
    t = np.arange(days + 1, dtype=float)
    path = start_km - decay_km_per_day * t
    for when, raise_km in burns:
        k = (pd.Timestamp(when).normalize() - idx[0]).days
        if 0 <= k <= days and raise_km > 0:
            path[k:] += raise_km
    return pd.Series(path, index=idx, name="altitude_km")


def auto_burns(start_km: float, start: pd.Timestamp, decay_km_per_day: float, floor_km: float,
               raise_km: float, days: int, margin_km: float = 0.0) -> list[tuple[pd.Timestamp, float]]:
    """Schedule a ``raise_km`` burn each time the drag-only path reaches ``floor_km + margin_km``."""
    if decay_km_per_day <= 0 or raise_km <= 0:
        return []
    trigger = floor_km + margin_km
    burns, h, day = [], start_km, 0
    while True:
        wait = max(int(np.ceil((h - trigger) / decay_km_per_day)), 0)
        day += wait
        if day > days:
            return burns
        burns.append((pd.Timestamp(start).normalize() + pd.Timedelta(days=day), raise_km))
        h = h - wait * decay_km_per_day + raise_km
        day += 1
        h -= decay_km_per_day


def plan_summary(path: pd.Series, burns: list[tuple], floor_km: float) -> dict:
    """What a plan achieves: lowest point, days under the floor, first breach, end altitude, burn totals."""
    below = path < floor_km
    inside = [(pd.Timestamp(d), r) for d, r in burns if path.index[0] <= pd.Timestamp(d) <= path.index[-1] and r > 0]
    years = max((path.index[-1] - path.index[0]).days, 1) / 365.25
    return {"min_km": float(path.min()), "min_date": path.idxmin(), "end_km": float(path.iloc[-1]),
            "days_below_floor": int(below.sum()),
            "first_breach": path.index[below.argmax()] if below.any() else None,
            "n_burns": len(inside), "total_raise_km": float(sum(r for _, r in inside)),
            "burns_per_year": len(inside) / years}


def burns_per_year(decay_km_per_day: float, raise_km: float) -> float:
    """Burns a year needed to cancel drag on average: altitude lost per year / altitude gained per burn."""
    if raise_km <= 0:
        return float("nan")
    return decay_km_per_day * 365.25 / raise_km


# ----------------------------------------------------------------------- orbit lifetime ----
def scale_height_km(f107: float) -> float:
    """Atmospheric density scale height near 400 km, rising with solar activity (about 50 km at
    F10.7 = 70 sfu to 70 km at 200 sfu). A rough approximation, enough for a what-if estimate."""
    return float(np.clip(50.0 + (f107 - 70.0) * 20.0 / 130.0, 40.0, 80.0))


def decay_at_flux(f107: float, slope: float, intercept: float, floor_km_per_month: float = 0.3) -> float:
    """Decay rate (km/month) at the current altitude for a given F10.7, from the fitted line
    decay = intercept + slope * F10.7 (Solar page). Never below ``floor_km_per_month``."""
    return float(max(intercept + slope * f107, floor_km_per_month))


def lifetime_path(start_km: float, decay_km_per_day: float, scale_km: float, days: int) -> np.ndarray:
    """Altitude with no reboosts when density grows as exp(-(h - h0) / H) while the station sinks.

    dh/dt = -r0 * exp(-(h - h0)/H)  =>  h(t) = h0 + H * ln(1 - r0 * t / H), with r0 the decay rate at h0.
    The path is NaN after the analytic re-entry time (t = H / r0).
    """
    t = np.arange(days + 1, dtype=float)
    arg = 1.0 - decay_km_per_day * t / scale_km
    with np.errstate(divide="ignore", invalid="ignore"):
        h = start_km + scale_km * np.log(arg)
    h[arg <= 0] = np.nan
    return h


def days_to_altitude(start_km: float, target_km: float, decay_km_per_day: float, scale_km: float) -> float:
    """Days until the no-reboost path first reaches ``target_km`` (closed form of ``lifetime_path``)."""
    if target_km >= start_km:
        return 0.0
    if decay_km_per_day <= 0:
        return float("inf")
    return float(scale_km * (1.0 - np.exp((target_km - start_km) / scale_km)) / decay_km_per_day)


def lifetime_table(start_km: float, start: pd.Timestamp, scenarios: dict[str, tuple[float, float]],
                   levels: tuple[float, ...] = LIFETIME_LEVELS_KM) -> pd.DataFrame:
    """Date each altitude is reached per scenario. ``scenarios``: name -> (decay km/day at start, H km)."""
    rows = []
    for name, (rate, h) in scenarios.items():
        for lvl in levels:
            if lvl >= start_km:
                continue
            d = days_to_altitude(start_km, lvl, rate, h)
            rows.append({"scenario": name, "altitude_km": lvl, "days": d, "months": d / DAYS_PER_MONTH,
                         "date": pd.Timestamp(start) + pd.Timedelta(days=d) if np.isfinite(d) else pd.NaT})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- year vs year ----
def year_profile(alt: pd.Series, year: int) -> pd.DataFrame:
    """Daily altitude of one calendar year indexed by day of year, plus the change since 1 January."""
    s = alt[alt.index.year == year].dropna()
    if s.empty:
        return pd.DataFrame(columns=["day_of_year", "date", "altitude_km", "change_km"])
    return pd.DataFrame({"day_of_year": s.index.day_of_year, "date": s.index, "altitude_km": s.to_numpy(),
                         "change_km": s.to_numpy() - s.iloc[0]})


def year_stats(alt: pd.Series, events: pd.DataFrame, intervals: pd.DataFrame, year: int,
               f107: pd.Series | None = None) -> dict:
    """Headline numbers for one calendar year."""
    s = alt[alt.index.year == year].dropna()
    ev = events[pd.to_datetime(events["end_date"]).dt.year == year] if len(events) else events
    ok = intervals[(intervals["flag"] == "ok") & (pd.to_datetime(intervals["interval_start"]).dt.year == year)]
    rate = (float(-np.average(ok["slope_km_per_day"], weights=ok["n_obs"])) * DAYS_PER_MONTH
            if len(ok) else float("nan"))
    flux = float("nan")
    if f107 is not None:
        fy = f107[f107.index.year == year].dropna()
        flux = float(fy.mean()) if len(fy) else float("nan")
    return {"year": year, "days": len(s),
            "mean_km": float(s.mean()) if len(s) else float("nan"),
            "min_km": float(s.min()) if len(s) else float("nan"),
            "max_km": float(s.max()) if len(s) else float("nan"),
            "net_change_km": float(s.iloc[-1] - s.iloc[0]) if len(s) > 1 else float("nan"),
            "reboosts": int(len(ev)), "total_raise_km": float(ev["jump_km"].sum()) if len(ev) else 0.0,
            "decay_km_per_month": rate, "drag_loss_km": rate * 12 if np.isfinite(rate) else float("nan"),
            "mean_f107_sfu": flux}
