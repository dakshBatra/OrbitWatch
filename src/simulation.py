"""Deterministic SIMULATED altitude series, for trying the app before real data arrives.

SIMULATED DATA - FOR DEMONSTRATION ONLY. NOT OBSERVED NASA TELEMETRY.
Do not use it in the synopsis: the dataset there must be real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIMULATED_LABEL = "SIMULATED DATA — FOR DEMONSTRATION ONLY. NOT OBSERVED NASA TELEMETRY."


def simulate_altitude(
    days: int = 1095,
    start_altitude_km: float = 420.0,
    decay_km_per_month: float = 2.0,
    reboost_every_days: tuple[int, int] = (25, 60),
    reboost_jump_km: tuple[float, float] = (1.5, 4.0),
    noise_km: float = 0.05,
    seed: int = 42,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    """Sawtooth: linear decay, random-interval positive jumps, small Gaussian noise.

    A semi-annual ripple (+/-30 %) on the decay rate mimics seasonal drag changes.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    rate = decay_km_per_month / 30.44 * (1 + 0.3 * np.sin(2 * np.pi * t / 182.6))
    jumps = np.zeros(days)
    day = int(rng.integers(*reboost_every_days))
    while day < days:
        jumps[day] = rng.uniform(*reboost_jump_km)
        day += int(rng.integers(*reboost_every_days))
    altitude = start_altitude_km - np.cumsum(rate) + np.cumsum(jumps) + rng.normal(0, noise_km, days)
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=days, freq="D", tz="UTC"),
        "altitude_km": altitude.round(4),
    })
