"""Validation, cleaning and daily aggregation of altitude observations."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

# Plausible band for ISS altitude since 1998 (it has flown roughly 330-425 km).
# Values outside it are almost always bad element sets or the wrong object.
DEFAULT_ALT_RANGE_KM = (300.0, 500.0)


@dataclass
class QualityReport:
    """Counts describing what cleaning did to the raw records."""

    raw_rows: int
    invalid_timestamps: int
    invalid_altitudes: int
    out_of_range_altitudes: int
    duplicate_timestamps: int
    clean_rows: int
    first_timestamp: str = ""
    last_timestamp: str = ""
    median_sampling_hours: float | None = None
    daily_points: int = 0
    missing_days: int = 0

    def as_frame(self) -> pd.DataFrame:
        """Two-column table for display or export."""
        return pd.DataFrame(list(asdict(self).items()), columns=["metric", "value"])


def clean_observations(
    df: pd.DataFrame, alt_range_km: tuple[float, float] = DEFAULT_ALT_RANGE_KM
) -> tuple[pd.DataFrame, QualityReport]:
    """Parse timestamps, drop invalid/implausible/duplicate rows, sort by time.

    Duplicate timestamps keep the first record. Nothing is interpolated here.
    """
    if not {"timestamp", "altitude_km"} <= set(df.columns):
        raise ValueError("Expected columns 'timestamp' and 'altitude_km'.")
    out = df.copy()
    raw_rows = len(out)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce", format="mixed")
    out["altitude_km"] = pd.to_numeric(out["altitude_km"], errors="coerce")

    bad_time = out["timestamp"].isna()
    bad_alt = out["altitude_km"].isna() & ~bad_time
    out = out[~bad_time & ~bad_alt]

    lo, hi = alt_range_km
    in_range = out["altitude_km"].between(lo, hi)
    out_of_range = int((~in_range).sum())
    out = out[in_range]

    dup = out["timestamp"].duplicated(keep="first")
    out = out[~dup].sort_values("timestamp").reset_index(drop=True)

    report = QualityReport(
        raw_rows=raw_rows,
        invalid_timestamps=int(bad_time.sum()),
        invalid_altitudes=int(bad_alt.sum()),
        out_of_range_altitudes=out_of_range,
        duplicate_timestamps=int(dup.sum()),
        clean_rows=len(out),
    )
    if len(out):
        report.first_timestamp = str(out["timestamp"].iloc[0])
        report.last_timestamp = str(out["timestamp"].iloc[-1])
    if len(out) > 1:
        report.median_sampling_hours = round(out["timestamp"].diff().median().total_seconds() / 3600, 2)
    return out, report


def to_daily(df: pd.DataFrame, report: QualityReport | None = None) -> pd.DataFrame:
    """Aggregate to daily (UTC) mean altitude on a complete daily index.

    Days without observations stay NaN (``n_obs == 0``) - they are not invented.
    """
    if df.empty:
        return pd.DataFrame(columns=["altitude_km", "n_obs"])
    s = df.set_index("timestamp")
    agg = {c: "mean" for c in ("altitude_km", "perigee_km", "apogee_km") if c in s.columns}
    daily = s[list(agg)].resample("D").mean()
    daily["n_obs"] = s["altitude_km"].resample("D").count()
    daily.index = daily.index.tz_convert(None)  # calendar dates (UTC)
    daily.index.name = "date"
    if report is not None:
        report.daily_points = int(daily["altitude_km"].notna().sum())
        report.missing_days = int(daily["altitude_km"].isna().sum())
    return daily


def interpolate_for_analysis(series: pd.Series) -> pd.Series:
    """Time-interpolate gaps. Use ONLY where a method needs a gap-free series
    (e.g. decomposition) and label the result as interpolated."""
    return series.interpolate(method="time", limit_direction="both")
