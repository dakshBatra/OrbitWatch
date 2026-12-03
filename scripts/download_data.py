"""Download every dataset this project uses into ``data/``.

Run from the project root:  ``python scripts/download_data.py``

Datasets (all free):
1. ISS (NORAD 25544) TLE history, 1998 -> today, from IAU CPS SatChecker
   (archives Space-Track + CelesTrak element sets; no login).
   -> data/iss_25544_tle_history.csv   (EPOCH, MEAN_MOTION, ECCENTRICITY, ...)
2. Optional: the same history straight from Space-Track ``gp_history``
   (needs a free account; set SPACETRACK_USER / SPACETRACK_PASS env vars and pass --spacetrack).
   -> data/iss_25544_gp_history.csv
3. Daily F10.7 solar radio flux (Penticton, via LASP LISIRD)  -> data/external/f107_daily.csv
4. Monthly sunspot number + F10.7 (NOAA SWPC)                -> data/external/solar_cycle_monthly.csv
5. Daily total sunspot number (SILSO, Royal Obs. Belgium)    -> data/external/sunspots_daily.csv

Solar files go in data/external/ so the app's data/ file list only shows ISS datasets.
Each file is skipped if it already exists (use --force to re-download).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXT_DIR = DATA_DIR / "external"
USER_AGENT = "orbitwatch student project (python urllib)"

SATCHECKER_URL = "https://satchecker.cps.iau.org/tools/get-tle-data/?id=25544&id_type=catalog"
SPACETRACK_LOGIN = "https://www.space-track.org/ajaxauth/login"
SPACETRACK_QUERY = ("https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/25544/"
                    "EPOCH/1998-11-20--{today}/orderby/EPOCH%20asc/format/csv")
LISIRD_F107_URL = "https://lasp.colorado.edu/lisird/latis/dap/penticton_radio_flux.csv?time%3E=1998-01-01"
SWPC_MONTHLY_URL = "https://services.swpc.noaa.gov/json/solar-cycle/observed-solar-cycle-indices.json"
SILSO_DAILY_URL = "https://www.sidc.be/SILSO/INFO/sndtotcsv.php"


def fetch(url: str, timeout: int = 300, opener=None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with (opener.open if opener else urllib.request.urlopen)(req, timeout=timeout) as resp:
        return resp.read()


def jd_to_datetime(jd: pd.Series) -> pd.Series:
    """Julian Date -> UTC timestamp (JD 2440587.5 = 1970-01-01 00:00 UTC)."""
    return pd.to_datetime((jd - 2440587.5) * 86400.0, unit="s", utc=True)


# ------------------------------------------------------------ ISS TLEs ----
def tles_to_frame(records: list[dict]) -> pd.DataFrame:
    """SatChecker JSON records -> Space-Track-like columns the app understands."""
    df = pd.DataFrame(records)
    l1, l2 = df["tle_line1"].str.rstrip(), df["tle_line2"].str.rstrip()
    out = pd.DataFrame({
        "EPOCH": pd.to_datetime(df["epoch"].str.replace(" UTC", ""), utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "MEAN_MOTION": pd.to_numeric(l2.str[52:63], errors="coerce"),          # rev/day
        "ECCENTRICITY": pd.to_numeric("0." + l2.str[26:33].str.strip(), errors="coerce"),
        "INCLINATION": pd.to_numeric(l2.str[8:16], errors="coerce"),
        "BSTAR_FIELD": l1.str[53:61].str.strip(),   # TLE drag term, raw TLE notation
        "DATA_SOURCE": df["data_source"],
        "TLE_LINE1": l1,
        "TLE_LINE2": l2,
    })
    return out.sort_values("EPOCH").reset_index(drop=True)


def download_satchecker(dest: Path) -> None:
    print("  requesting ~16 MB of JSON (about 10-60 s)...")
    payload = json.loads(fetch(SATCHECKER_URL, timeout=600))
    df = tles_to_frame(payload["data"])
    df.to_csv(dest, index=False)
    print(f"  {len(df):,} element sets, {df['EPOCH'].iloc[0]} -> {df['EPOCH'].iloc[-1]}")


def download_spacetrack(dest: Path) -> None:
    user, pw = os.environ.get("SPACETRACK_USER"), os.environ.get("SPACETRACK_PASS")
    if not (user and pw):
        raise RuntimeError("Set SPACETRACK_USER and SPACETRACK_PASS environment variables first.")
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    body = urllib.parse.urlencode({"identity": user, "password": pw}).encode()
    opener.open(urllib.request.Request(SPACETRACK_LOGIN, data=body, headers={"User-Agent": USER_AGENT}), timeout=60)
    content = fetch(SPACETRACK_QUERY.format(today=pd.Timestamp.utcnow().strftime("%Y-%m-%d")), 900, opener)
    if content.lstrip()[:1] == b"<":
        raise RuntimeError("Space-Track returned HTML (login failed?), not CSV.")
    dest.write_bytes(content)
    rows = content.count(b"\n") - 1
    print(f"  {rows:,} rows. Space-Track asks you to run gp_history queries only once.")


# --------------------------------------------------------- solar data ----
def download_f107_daily(dest: Path) -> None:
    raw = pd.read_csv(io.BytesIO(fetch(LISIRD_F107_URL)))
    raw.columns = ["jd", "f107_observed_sfu", "f107_adjusted_sfu"]
    raw["timestamp"] = jd_to_datetime(raw["jd"])
    # Penticton measures 3x per day; the 20:00 UT value is the official daily flux.
    daily = raw.set_index("timestamp")[["f107_observed_sfu", "f107_adjusted_sfu"]].resample("D").median()
    daily.index = daily.index.tz_convert(None).rename("date")
    daily.dropna(how="all").round(1).to_csv(dest)
    print(f"  {daily.notna().any(axis=1).sum():,} days")


def download_swpc_monthly(dest: Path) -> None:
    df = pd.DataFrame(json.loads(fetch(SWPC_MONTHLY_URL)))
    df = df.rename(columns={"time-tag": "month"}).replace(-1.0, pd.NA)
    df[df["month"] >= "1998-01"].to_csv(dest, index=False)
    print(f"  {len(df):,} months total (saved 1998 onward)")


def download_silso_daily(dest: Path) -> None:
    cols = ["year", "month", "day", "decimal_year", "sunspot_number", "std_dev", "n_observations", "provisional"]
    df = pd.read_csv(io.BytesIO(fetch(SILSO_DAILY_URL)), sep=";", header=None, names=cols, skipinitialspace=True)
    df.insert(0, "date", pd.to_datetime(df[["year", "month", "day"]]))
    df = df[df["date"] >= "1998-01-01"].replace({"sunspot_number": {-1: pd.NA}})
    df[["date", "sunspot_number", "std_dev", "n_observations", "provisional"]].to_csv(dest, index=False)
    print(f"  {len(df):,} days")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--spacetrack", action="store_true", help="also download from Space-Track (needs account)")
    ap.add_argument("--no-solar", action="store_true", help="skip the solar-activity files")
    args = ap.parse_args()

    EXT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("ISS TLE history (SatChecker)", DATA_DIR / "iss_25544_tle_history.csv", download_satchecker)]
    if args.spacetrack:
        jobs.append(("ISS gp_history (Space-Track)", DATA_DIR / "iss_25544_gp_history.csv", download_spacetrack))
    if not args.no_solar:
        jobs += [
            ("Daily F10.7 solar flux (LISIRD/Penticton)", EXT_DIR / "f107_daily.csv", download_f107_daily),
            ("Monthly solar cycle indices (NOAA SWPC)", EXT_DIR / "solar_cycle_monthly.csv", download_swpc_monthly),
            ("Daily sunspot number (SILSO)", EXT_DIR / "sunspots_daily.csv", download_silso_daily),
        ]

    failures = 0
    for label, dest, func in jobs:
        print(f"[{label}] -> {dest.relative_to(ROOT)}")
        if dest.exists() and not args.force:
            print("  already exists, skipped (use --force to refresh)")
            continue
        try:
            func(dest)
        except Exception as exc:  # keep going so one dead server doesn't block the rest
            failures += 1
            print(f"  FAILED: {exc}")
    print("Done." if not failures else f"Done with {failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
