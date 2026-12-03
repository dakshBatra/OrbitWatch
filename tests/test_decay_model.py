import numpy as np
import pandas as pd
import pytest

from src.decay_model import (DAYS_PER_MONTH, INTERVAL_COLUMNS, decay_summary, fit_decay_intervals,
                             pooled_decay_rate)
from src.reboost_detection import detect_threshold


def _sawtooth(rate=0.1, days=90, jump_days=(30, 60), jump=2.5):
    alt = 420 - rate * np.arange(days)
    for d in jump_days:
        alt[d:] += jump
    return pd.DataFrame({"altitude_km": alt}, index=pd.date_range("2024-01-01", periods=days, name="date"))


def test_known_linear_decay_gives_expected_slope():
    d = _sawtooth(rate=0.1)
    iv = fit_decay_intervals(d, detect_threshold(d))
    assert list(iv.columns) == INTERVAL_COLUMNS
    assert len(iv) == 3
    assert iv["slope_km_per_day"].to_numpy() == pytest.approx([-0.1] * 3)
    assert iv["decay_km_per_month"].to_numpy() == pytest.approx([0.1 * DAYS_PER_MONTH] * 3, abs=1e-3)
    assert (iv["r2"] > 0.999).all() and (iv["flag"] == "ok").all()


def test_maneuver_transition_is_excluded():
    d = _sawtooth()
    iv = fit_decay_intervals(d, detect_threshold(d), buffer_days=1)
    # jump flagged on 2024-01-31; 01-30 .. 02-01 is the excluded transition
    assert iv["interval_end"].iloc[0] == pd.Timestamp("2024-01-29")
    assert iv["interval_start"].iloc[1] == pd.Timestamp("2024-02-02")


def test_rising_and_noisy_intervals_are_flagged():
    rng = np.random.default_rng(0)
    rise = pd.DataFrame({"altitude_km": 400 + 0.05 * np.arange(30)}, index=pd.date_range("2024-01-01", periods=30))
    noisy = pd.DataFrame({"altitude_km": 400 + rng.normal(0, 1, 30)}, index=pd.date_range("2024-01-01", periods=30))
    none = detect_threshold(rise.iloc[:0])
    assert fit_decay_intervals(rise, none)["flag"].iloc[0] == "net rise"
    assert fit_decay_intervals(noisy, none)["flag"].iloc[0] in ("low R2", "net rise")


def test_short_intervals_are_skipped():
    d = _sawtooth(days=40, jump_days=(5, 35))
    iv = fit_decay_intervals(d, detect_threshold(d), min_points=7)
    assert len(iv) == 1   # only the 6 Jan - 3 Feb interval has >= 7 days


def test_summary_and_pooled_rate():
    iv = pd.DataFrame({"slope_km_per_day": [-0.1, -0.05, 0.02], "n_obs": [30, 10, 30],
                       "decay_km_per_month": [3.044, 1.522, -0.609], "flag": ["ok", "ok", "net rise"]})
    s = decay_summary(iv)
    assert s["reliable_intervals"] == 2
    assert s["median_km_per_month"] == pytest.approx((3.044 + 1.522) / 2)
    assert s["median_minus_reference"] == pytest.approx(s["median_km_per_month"] - 2.0)
    assert pooled_decay_rate(iv) == pytest.approx((0.1 * 30 + 0.05 * 10) / 40)
    assert np.isnan(pooled_decay_rate(iv[iv["flag"] != "ok"]))
