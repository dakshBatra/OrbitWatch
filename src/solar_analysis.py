"""Optional solar-activity analysis: does the decay rate track F10.7 solar radio flux?

Correlation only. Solar activity heats and expands the upper atmosphere, which raises
drag, but attitude, configuration and data quality also change the observed decay.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from src.data_loader import TIME_ALIASES, DataFormatError, _find_column

F107_ALIASES = ["f107", "f10.7", "f107_observed_sfu", "f107_obs", "observed_flux",
                "f107_adjusted_sfu", "adjusted_flux", "flux"]
MIN_PAIRS = 5


def load_solar(name: str, content: bytes) -> pd.Series:
    """Read a CSV with a date column and an F10.7 column (sfu) into a daily-indexed Series."""
    try:
        raw = pd.read_csv(io.BytesIO(content))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataFormatError(f"Could not read '{name}' as CSV: {exc}") from exc
    cols = {c.strip().lower(): c for c in raw.columns}
    tcol = _find_column(cols, TIME_ALIASES + ["month"])
    fcol = _find_column(cols, F107_ALIASES)
    if tcol is None or fcol is None:
        raise DataFormatError(f"Need a date column and an F10.7 column {F107_ALIASES}; got {list(raw.columns)}.")
    dates = pd.to_datetime(raw[tcol], errors="coerce", utc=True, format="mixed").dt.tz_convert(None)
    flux = pd.to_numeric(raw[fcol], errors="coerce")
    s = pd.Series(flux.to_numpy(), index=dates).where(lambda v: v > 0)  # negative = fill value
    s = s[s.index.notna()].dropna()
    if s.empty:
        raise DataFormatError(f"'{name}' has no valid date/F10.7 pairs.")
    return s.groupby(level=0).mean().sort_index().rename("f107_sfu")


def interval_solar(intervals: pd.DataFrame, f107: pd.Series) -> pd.DataFrame:
    """Add the mean F10.7 and the number of solar days inside each decay interval."""
    out = intervals.copy()
    sub = [f107[(f107.index >= s) & (f107.index <= e)] for s, e in zip(out["interval_start"], out["interval_end"])]
    out["f107_mean_sfu"] = [x.mean() if len(x) else np.nan for x in sub]
    out["f107_days"] = [len(x) for x in sub]
    return out


def correlation(x: pd.Series, y: pd.Series) -> dict | None:
    """Pearson and Spearman correlation (with p-values when SciPy is installed); None if < 5 pairs."""
    both = pd.concat([x, y], axis=1).dropna()
    if len(both) < MIN_PAIRS:
        return None
    a, b = both.iloc[:, 0], both.iloc[:, 1]
    res = {"n": len(both), "pearson_r": a.corr(b), "spearman_rho": a.rank().corr(b.rank()),
           "pearson_p": np.nan, "spearman_p": np.nan}
    try:
        from scipy import stats
        res["pearson_p"] = stats.pearsonr(a, b).pvalue
        res["spearman_p"] = stats.spearmanr(a, b).pvalue
    except ImportError:
        pass
    return res
