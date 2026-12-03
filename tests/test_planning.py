import numpy as np
import pandas as pd
import pytest

from src.planning import (auto_burns, burns_per_year, days_to_altitude, decay_at_flux, lifetime_path,
                          lifetime_table, plan_path, plan_summary, scale_height_km, year_profile, year_stats)

T0 = pd.Timestamp("2026-01-01")


def test_plan_path_applies_drag_and_burns():
    p = plan_path(420.0, T0, 0.05, [(T0 + pd.Timedelta(days=10), 2.0)], days=20)
    assert len(p) == 21 and p.index[0] == T0
    assert p.iloc[9] == pytest.approx(420 - 0.45)
    assert p.iloc[10] == pytest.approx(420 - 0.5 + 2.0)
    assert p.iloc[-1] == pytest.approx(420 - 1.0 + 2.0)


def test_plan_path_ignores_burns_outside_window():
    p = plan_path(420.0, T0, 0.05, [(T0 - pd.Timedelta(days=3), 2.0), (T0 + pd.Timedelta(days=99), 2.0)], 20)
    assert p.iloc[-1] == pytest.approx(419.0)


def test_auto_burns_keep_path_above_floor():
    burns = auto_burns(412.0, T0, 0.05, floor_km=410.0, raise_km=2.0, days=365)
    p = plan_path(412.0, T0, 0.05, burns, 365)
    s = plan_summary(p, burns, 410.0)
    assert s["days_below_floor"] == 0
    assert s["n_burns"] == len(burns) > 0
    assert s["burns_per_year"] == pytest.approx(burns_per_year(0.05, 2.0), rel=0.15)


def test_plan_summary_reports_breach():
    p = plan_path(411.0, T0, 0.1, [], 30)
    s = plan_summary(p, [], 410.0)
    assert s["first_breach"] == T0 + pd.Timedelta(days=11)
    assert s["days_below_floor"] == 20 and s["n_burns"] == 0


def test_lifetime_closed_form_matches_path():
    rate, h = 0.05, scale_height_km(120.0)
    path = lifetime_path(420.0, rate, h, days=4000)
    d = days_to_altitude(420.0, 350.0, rate, h)
    k = int(np.ceil(d))
    assert path[k - 1] > 350.0 >= path[k]
    # decay accelerates: the first 10 km take longer than the next 10 km
    assert days_to_altitude(420, 410, rate, h) > days_to_altitude(410, 400, rate * np.exp(10 / h), h)


def test_more_solar_flux_shortens_lifetime():
    tbl = lifetime_table(420.0, T0, {"low": (0.03, scale_height_km(70)), "high": (0.08, scale_height_km(190))},
                         levels=(300.0,))
    low, high = tbl.set_index("scenario")["days"]
    assert high < low


def test_decay_at_flux_has_floor():
    assert decay_at_flux(150, 0.01, 0.2) == pytest.approx(1.7)
    assert decay_at_flux(0, 0.01, -5) == pytest.approx(0.3)


def test_year_profile_and_stats():
    idx = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    alt = pd.Series(420 - 0.05 * np.arange(len(idx)), index=idx)
    prof = year_profile(alt, 2025)
    assert prof["day_of_year"].iloc[0] == 1 and prof["change_km"].iloc[0] == 0
    events = pd.DataFrame({"end_date": [pd.Timestamp("2025-03-01")], "jump_km": [2.5]})
    iv = pd.DataFrame({"interval_start": [pd.Timestamp("2025-01-01")], "flag": ["ok"],
                       "slope_km_per_day": [-0.05], "n_obs": [100]})
    s = year_stats(alt, events, iv, 2025, pd.Series(150.0, index=idx))
    assert s["reboosts"] == 1 and s["total_raise_km"] == 2.5
    assert s["decay_km_per_month"] == pytest.approx(0.05 * 30.44)
    assert s["mean_f107_sfu"] == 150.0
