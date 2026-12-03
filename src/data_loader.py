"""Load ISS orbit data from CSV or TLE files and convert it to altitude.

Supported inputs (column names are case-insensitive):

1. Space-Track ``gp_history`` CSV (OMM fields): ``EPOCH``, ``MEAN_MOTION``, ``ECCENTRICITY``
2. Two-line element (TLE) text file: 2-line or 3-line format
3. Altitude CSV: a date/timestamp column + ``altitude_km``
4. Position CSV: a date/timestamp column + geocentric ``x_km``, ``y_km``, ``z_km``

Every loader returns a DataFrame with at least ``timestamp`` and ``altitude_km``.
Timestamps are left raw here; :mod:`src.preprocessing` parses and validates them.
"""
from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

MU_EARTH_KM3_S2 = 398600.4418   # Earth's gravitational parameter (WGS-84)
EARTH_EQUATORIAL_RADIUS_KM = 6378.137  # WGS-84; used for TLE-derived altitude
EARTH_MEAN_RADIUS_KM = 6371.0   # used only for x/y/z position input

TIME_ALIASES = ["timestamp", "date", "datetime", "time", "epoch", "utc"]
ALTITUDE_ALIASES = ["altitude_km", "altitude", "alt_km", "height_km", "alt"]
XYZ_ALIASES = {axis: [f"{axis}_km", axis] for axis in ("x", "y", "z")}


class DataFormatError(ValueError):
    """Raised when an input file cannot be interpreted."""


def mean_motion_to_altitude(mean_motion_rev_day, eccentricity) -> pd.DataFrame:
    """Convert TLE mean motion (rev/day) and eccentricity to altitudes in km.

    Kepler's third law gives the semi-major axis ``a = (mu / n^2)^(1/3)`` with
    ``n`` in rad/s. Mean altitude is ``a - R_eq``; perigee/apogee use ``a(1 -/+ e)``.
    This ignores the small SGP4 mean-element corrections (a few km at most,
    nearly constant), which is acceptable for studying altitude *changes*.
    """
    n = pd.to_numeric(pd.Series(mean_motion_rev_day), errors="coerce").to_numpy(dtype=float)
    e = pd.to_numeric(pd.Series(eccentricity), errors="coerce").to_numpy(dtype=float)
    n_rad_s = n * 2 * np.pi / 86400.0
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.cbrt(MU_EARTH_KM3_S2 / n_rad_s**2)
    return pd.DataFrame({
        "altitude_km": a - EARTH_EQUATORIAL_RADIUS_KM,
        "perigee_km": a * (1 - e) - EARTH_EQUATORIAL_RADIUS_KM,
        "apogee_km": a * (1 + e) - EARTH_EQUATORIAL_RADIUS_KM,
    })


def _tle_epoch(field: str) -> datetime:
    """Convert a TLE epoch field ``YYDDD.DDDDDDDD`` to a UTC datetime."""
    year = int(field[:2])
    year += 2000 if year < 57 else 1900  # TLE convention: 57-99 => 1900s
    day_of_year = float(field[2:])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=day_of_year - 1)


def parse_tle_text(text: str) -> pd.DataFrame:
    """Parse 2-line or 3-line TLE text into ``timestamp, mean_motion, eccentricity``.

    Malformed line pairs are skipped and counted in ``df.attrs['skipped_lines']``.
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    rows, skipped = [], 0
    for line1, line2 in zip(lines, lines[1:]):
        if not (line1.startswith("1 ") and line2.startswith("2 ")):
            continue
        try:
            rows.append({
                "timestamp": _tle_epoch(line1[18:32].strip()),
                "mean_motion": float(line2[52:63]),
                "eccentricity": float("0." + line2[26:33].strip()),
            })
        except (ValueError, IndexError):
            skipped += 1
    if not rows:
        raise DataFormatError("No valid TLE line pairs (lines starting with '1 ' and '2 ') were found.")
    df = pd.DataFrame(rows)
    df.attrs["skipped_lines"] = skipped
    return df


def _find_column(columns: dict[str, str], aliases: list[str]) -> str | None:
    """Return the original column name matching the first alias, if any."""
    return next((columns[a] for a in aliases if a in columns), None)


def standardize_columns(raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Map a raw DataFrame to ``timestamp`` + ``altitude_km`` (+ extras).

    Returns the standardized frame and a short description of the input kind.
    """
    cols = {c.strip().lower(): c for c in raw.columns}
    time_col = _find_column(cols, TIME_ALIASES)
    if time_col is None:
        raise DataFormatError(
            f"No time column found. Expected one of {TIME_ALIASES}; got {list(raw.columns)}."
        )
    out = pd.DataFrame({"timestamp": raw[time_col]})

    if "mean_motion" in cols:
        ecc = raw[cols["eccentricity"]] if "eccentricity" in cols else 0.0
        alt = mean_motion_to_altitude(raw[cols["mean_motion"]], ecc)
        return pd.concat([out, alt.set_index(out.index)], axis=1), "TLE/OMM orbital elements (altitude derived from mean motion)"

    alt_col = _find_column(cols, ALTITUDE_ALIASES)
    if alt_col is not None:
        out["altitude_km"] = pd.to_numeric(raw[alt_col], errors="coerce")
        return out, "Altitude CSV"

    xyz = {axis: _find_column(cols, names) for axis, names in XYZ_ALIASES.items()}
    if all(xyz.values()):
        # Valid only for geocentric coordinates in km (e.g. J2000/ECI or ECEF).
        pos = np.column_stack([pd.to_numeric(raw[xyz[a]], errors="coerce") for a in "xyz"])
        out["altitude_km"] = np.linalg.norm(pos, axis=1) - EARTH_MEAN_RADIUS_KM
        return out, "Geocentric x/y/z position CSV (altitude = |r| - 6371 km)"

    raise DataFormatError(
        "Could not find altitude data. Provide MEAN_MOTION (+ECCENTRICITY), "
        f"an altitude column {ALTITUDE_ALIASES}, or x_km/y_km/z_km. Columns found: {list(raw.columns)}."
    )


def load_file(name: str, content: bytes) -> tuple[pd.DataFrame, str]:
    """Load an uploaded or local file (by name + bytes). Never modifies the source."""
    text = content.decode("utf-8-sig", errors="replace")
    first = text.lstrip()[:2]
    if name.lower().endswith((".tle", ".txt")) or first in ("1 ", "0 "):
        df = parse_tle_text(text)
        alt = mean_motion_to_altitude(df["mean_motion"], df["eccentricity"])
        return pd.concat([df[["timestamp"]], alt], axis=1), "TLE text file (altitude derived from mean motion)"
    try:
        raw = pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataFormatError(f"Could not read '{name}' as CSV: {exc}") from exc
    if raw.empty:
        raise DataFormatError(f"'{name}' contains no rows.")
    return standardize_columns(raw)
