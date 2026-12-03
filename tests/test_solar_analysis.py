import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataFormatError
from src.solar_analysis import correlation, interval_solar, load_solar


def test_load_solar_with_aliases_and_fill_values():
    csv = b"date,f107_observed_sfu,f107_adjusted_sfu\n2024-01-01,150.0,148.0\n2024-01-02,-1,-1\n2024-01-03,170.0,168.0\n"
    s = load_solar("f107.csv", csv)
    assert s.tolist() == [150.0, 170.0]    # -1 fill value dropped
    with pytest.raises(DataFormatError, match="F10.7"):
        load_solar("bad.csv", b"date,ssn\n2024-01-01,100\n")


def test_interval_mean_and_correlation():
    f107 = pd.Series(np.arange(100, 160, dtype=float), index=pd.date_range("2024-01-01", periods=60))
    iv = pd.DataFrame({"interval_start": pd.date_range("2024-01-01", periods=6, freq="10D"),
                       "interval_end": pd.date_range("2024-01-10", periods=6, freq="10D"),
                       "decay_km_per_month": [1.0, 1.2, 1.5, 1.6, 2.0, 2.4]})
    out = interval_solar(iv, f107)
    assert out["f107_mean_sfu"].iloc[0] == pytest.approx(104.5) and (out["f107_days"] == 10).all()
    c = correlation(out["f107_mean_sfu"], out["decay_km_per_month"])
    assert c["n"] == 6 and c["spearman_rho"] == pytest.approx(1.0) and c["pearson_r"] > 0.95
    assert correlation(out["f107_mean_sfu"].head(4), out["decay_km_per_month"].head(4)) is None
