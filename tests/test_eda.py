import numpy as np
import pandas as pd
import pytest

from src.eda import classical_decomposition, daily_change, non_reboost_changes, yearly_summary
from src.preprocessing import clean_observations, to_daily
from src.reboost_detection import detect_threshold
from src.simulation import simulate_altitude


def _sawtooth():
    """60 days: -0.1 km/day, +2 km jump on day 30 (deterministic)."""
    alt = 420 - 0.1 * np.arange(60)
    alt[30:] += 2.0
    return pd.DataFrame({"altitude_km": alt}, index=pd.date_range("2024-01-01", periods=60, name="date"))


def test_daily_change_values():
    ch = daily_change(_sawtooth())
    assert ch["delta_km"].iloc[0] == pytest.approx(-0.1)
    assert ch.loc["2024-01-31", "delta_km"] == pytest.approx(1.9)


def test_daily_change_reports_gaps():
    d = _sawtooth()
    d.iloc[10:13, 0] = np.nan
    ch = daily_change(d)
    assert ch.loc["2024-01-14", "gap_days"] == 4
    assert ch.loc["2024-01-14", "delta_km"] == pytest.approx(-0.4)


def test_non_reboost_changes_excludes_event_days():
    d = _sawtooth()
    dec = non_reboost_changes(d, detect_threshold(d))
    assert (dec["delta_km"] < 0).all()
    assert dec["delta_km"].median() == pytest.approx(-0.1)


def test_decomposition_recovers_seasonal_signal():
    t = np.arange(120)
    s = pd.Series(10 + np.sin(2 * np.pi * t / 12), index=pd.date_range("2024-01-01", periods=120))
    dec = classical_decomposition(s, period=12)
    assert np.allclose(dec["seasonal"].iloc[24:36], np.sin(2 * np.pi * t[24:36] / 12), atol=0.05)
    with pytest.raises(ValueError):
        classical_decomposition(s.iloc[:20], period=12)


def test_pipeline_on_simulated_data_end_to_end():
    clean, rep = clean_observations(simulate_altitude(days=730))
    daily = to_daily(clean, rep)
    ev = detect_threshold(daily, threshold_km=0.5)
    assert rep.daily_points == 730
    assert 10 <= len(ev) <= 30   # 25-60 day spacing over 2 years
    summary = yearly_summary(daily, ev, non_reboost_changes(daily, ev))
    assert list(summary.index) == [2024, 2025]
    assert summary["candidate_reboosts"].sum() == len(ev)
