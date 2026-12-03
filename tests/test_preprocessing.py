import pytest
import pandas as pd

from src.preprocessing import clean_observations, interpolate_for_analysis, to_daily


def _raw():
    return pd.DataFrame({
        "timestamp": ["2024-01-01 00:00", "2024-01-01 12:00", "2024-01-01 12:00",  # duplicate
                      "not a date", "2024-01-02 06:00", "2024-01-04 06:00", "2024-01-05 00:00"],
        "altitude_km": [420.0, 419.9, 999.0, 419.0, "bad", 419.6, 900.0],
    })


def test_clean_reports_every_problem():
    clean, rep = clean_observations(_raw())
    assert rep.raw_rows == 7
    assert rep.invalid_timestamps == 1
    assert rep.invalid_altitudes == 1
    assert rep.out_of_range_altitudes == 2  # 999 (the duplicate) and 900
    assert rep.duplicate_timestamps == 0     # the duplicate was already out of range
    assert rep.clean_rows == 3
    assert clean["timestamp"].is_monotonic_increasing


def test_duplicates_keep_first():
    raw = pd.DataFrame({"timestamp": ["2024-01-01", "2024-01-01"], "altitude_km": [420.0, 419.0]})
    clean, rep = clean_observations(raw)
    assert rep.duplicate_timestamps == 1
    assert clean["altitude_km"].tolist() == [420.0]


def test_daily_keeps_gaps_as_nan():
    clean, rep = clean_observations(_raw())
    daily = to_daily(clean, rep)
    assert len(daily) == 4                    # 1st..4th Jan, complete index
    assert daily.loc["2024-01-01", "altitude_km"] == pytest.approx(419.95)
    assert daily.loc["2024-01-01", "n_obs"] == 2
    assert daily["altitude_km"].isna().sum() == 2  # 2nd and 3rd Jan had no valid data
    assert rep.missing_days == 2 and rep.daily_points == 2


def test_interpolation_fills_only_gaps():
    s = pd.Series([1.0, None, 3.0], index=pd.date_range("2024-01-01", periods=3))
    assert interpolate_for_analysis(s).tolist() == [1.0, 2.0, 3.0]
