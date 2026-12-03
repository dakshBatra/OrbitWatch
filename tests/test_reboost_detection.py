import numpy as np
import pandas as pd
import pytest

import src.reboost_detection as rd
from src.reboost_detection import (EVENT_COLUMNS, ChangePointUnavailable, compare_event_sets,
                                   detect_changepoints, detect_threshold)


def _sawtooth(jumps=((30, 2.0),), days=60, noise=0.0, seed=0):
    """-0.1 km/day decay with +jump km on the given days (deterministic)."""
    rng = np.random.default_rng(seed)
    alt = 420 - 0.1 * np.arange(days) + rng.normal(0, noise, days)
    for day, size in jumps:
        alt[day:] += size
    return pd.DataFrame({"altitude_km": alt}, index=pd.date_range("2024-01-01", periods=days, name="date"))


def test_synthetic_jump_is_detected_once():
    ev = detect_threshold(_sawtooth(), threshold_km=0.5)
    assert len(ev) == 1
    assert ev["event_date"].iloc[0] == pd.Timestamp("2024-01-31")
    assert ev["altitude_before_km"].iloc[0] == pytest.approx(420 - 2.9)
    assert ev["jump_km"].iloc[0] == pytest.approx(1.9)


def test_jump_split_over_two_days_is_merged():
    d = _sawtooth(jumps=((30, 1.0), (31, 1.0)))
    ev = detect_threshold(d, threshold_km=0.5, min_separation_days=3)
    assert len(ev) == 1 and ev["days_flagged"].iloc[0] == 2
    assert ev["jump_km"].iloc[0] == pytest.approx(1.8)


def test_minimum_magnitude_drops_small_events():
    d = _sawtooth(jumps=((20, 0.8), (40, 2.5)))
    assert len(detect_threshold(d, threshold_km=0.5)) == 2
    ev = detect_threshold(d, threshold_km=0.5, min_jump_km=1.0)
    assert len(ev) == 1 and ev["jump_km"].iloc[0] == pytest.approx(2.4)


def test_score_is_jump_over_noise():
    ev = detect_threshold(_sawtooth(noise=0.02, seed=1), threshold_km=0.5)
    assert len(ev) == 1 and ev["score"].iloc[0] > 20


def test_no_events_returns_empty_table_with_export_columns():
    flat = pd.DataFrame({"altitude_km": [420.0] * 10}, index=pd.date_range("2024-01-01", periods=10))
    ev = detect_threshold(flat)
    assert ev.empty and list(ev.columns) == EVENT_COLUMNS
    assert ev.to_csv(index=False).strip() == ",".join(EVENT_COLUMNS)


def test_changepoint_unavailable_falls_back_cleanly(monkeypatch):
    monkeypatch.setattr(rd, "rpt", None)
    with pytest.raises(ChangePointUnavailable, match="ruptures"):
        detect_changepoints(_sawtooth())
    assert len(detect_threshold(_sawtooth())) == 1   # the main detector still works


def test_changepoint_finds_the_same_jumps():
    pytest.importorskip("ruptures")
    d = _sawtooth(jumps=((40, 2.0), (90, 2.5)), days=150, noise=0.03, seed=2)
    cp = detect_changepoints(d, min_jump_km=0.5)
    assert compare_event_sets(detect_threshold(d), cp) == {"both": 2, "threshold_only": 0, "changepoint_only": 0}
