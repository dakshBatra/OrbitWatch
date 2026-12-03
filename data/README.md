# Data

Put your dataset in this folder. The app lists every `.csv`, `.txt` or `.tle` file here under
**Sidebar → Source → File in data/ folder**. Source files are only read, never modified.

## Quick start: download everything with one command (no login)
From the project root, with the virtual environment active:

```
python scripts/download_data.py
```

| File | Source | Content |
|---|---|---|
| `iss_25544_tle_history.csv` | [IAU CPS SatChecker](https://satchecker.cps.iau.org) TLE archive (copies of Space-Track + CelesTrak element sets) | ~49,000 ISS element sets, 1998-11 → today. Columns `EPOCH`, `MEAN_MOTION`, `ECCENTRICITY`, `INCLINATION`, `BSTAR_FIELD`, `DATA_SOURCE`, raw TLE lines |
| `external/f107_daily.csv` | [LASP LISIRD](https://lasp.colorado.edu/lisird/) Penticton 10.7 cm radio flux | Daily F10.7 observed and adjusted (sfu), 1998 → today (Milestone 3 solar driver) |
| `external/solar_cycle_monthly.csv` | [NOAA SWPC](https://www.swpc.noaa.gov/products/solar-cycle-progression) | Monthly sunspot number and F10.7, observed and smoothed |
| `external/sunspots_daily.csv` | [SILSO](https://www.sidc.be/SILSO/datafiles), Royal Observatory of Belgium | Daily total sunspot number |

The SatChecker file holds about 5,000 epochs twice (once from each upstream source). The cleaning
step's duplicate-timestamp rule removes the copies. Files in `external/` are not listed in the app sidebar.
Space-Track (below) is still the primary source to cite. Add `--spacetrack` to fetch it directly once you have
an account: set `SPACETRACK_USER` and `SPACETRACK_PASS` in your terminal first. Do not save them in a file.

## Recommended real dataset: ISS orbital element history (Space-Track.org)

| Item | Value |
|---|---|
| Object | ISS (ZARYA), NORAD catalog number **25544** |
| Provider | [Space-Track.org](https://www.space-track.org) (U.S. Space Force). Free account required |
| Class | `gp_history`: every published general-perturbations element set (TLE/OMM) |
| Format | CSV. Columns used: `EPOCH` (UTC), `MEAN_MOTION` (rev/day), `ECCENTRICITY` |
| Frequency | Irregular, usually several element sets per day. The app aggregates them to **daily means** |
| Size | 2016-01-01 → today gives ≈ 3,900 daily points (≥ 500 required) |

### Steps
1. Create a free account: <https://www.space-track.org/auth/createAccount> and accept the user agreement.
2. Log in, then open this URL **in the same browser**. It downloads one CSV:

   ```
   https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/25544/EPOCH/2016-01-01--2026-10-18/orderby/EPOCH%20asc/format/csv
   ```
3. Save it here as `data/iss_25544_gp_history.csv`.

**Download it once and keep the file.** Space-Track asks users to query `gp_history` for an
object only once and to store the result. It also restricts redistribution, so cite it as
*"Orbital data: Space-Track.org"*. The `.gitignore` keeps the file out of git.

### How altitude is derived
For each element set, Kepler's third law gives the semi-major axis from the mean motion *n*:

```
n_rad_s = MEAN_MOTION × 2π / 86400
a       = (μ / n_rad_s²)^(1/3)          μ = 398600.4418 km³/s²
h_mean  = a − 6378.137 km                (WGS-84 equatorial radius)
h_perigee = a(1 − e) − 6378.137,  h_apogee = a(1 + e) − 6378.137
```

This is a *mean* altitude. It ignores SGP4 mean-element corrections, so its absolute level can be off
by a few km, but the error is nearly constant. Daily changes (decay, reboost jumps) are what this project studies.

## Other accepted formats
| Format | Required columns (case-insensitive) |
|---|---|
| Altitude CSV | `timestamp`/`date`/`datetime`/`epoch` + `altitude_km`/`altitude`/`alt_km`/`height_km` |
| Position CSV | time column + `x_km`, `y_km`, `z_km`. Must be **geocentric, in km**; altitude = \|r\| − 6371 km |
| TLE text | standard 2-line or 3-line TLE file (`.txt` or `.tle`) |

Example altitude CSV:
```
date,altitude_km
2024-01-01,418.92
2024-01-02,418.85
```

Position data in other frames or units (e.g. NASA OEM files in another reference frame, or metres)
must be converted first. Note that the NASA ISS trajectory file
(<https://spotthestation.nasa.gov/trajectory_data.cfm>) is a ~15-day **prediction**, not a historical record of
reboosts. Do not use it as the main dataset.

Archived ISS position datasets (e.g. ISS COORDS, when accessible) can be used through the position-CSV
format above, but only after checking their frame, units and time system. Whatever the source, a predicted
trajectory must never be treated as a historical record of actual reboosts.

## Solar activity (Solar Activity Analysis page)
- NOAA SWPC solar cycle / F10.7 data: <https://www.swpc.noaa.gov/products/solar-cycle-progression>
- LASP LISIRD Penticton F10.7 (used by `scripts/download_data.py`): <https://lasp.colorado.edu/lisird/>
- SILSO sunspot numbers: <https://www.sidc.be/SILSO/datafiles>

The page reads `external/f107_daily.csv` automatically, or you can upload any CSV with a date column
(`date`/`timestamp`/`time`/`month`) and an F10.7 column (`f107`, `f10.7`, `f107_observed_sfu`, `f107_adjusted_sfu`, …)
in solar flux units. Negative values (fill values) are ignored. This is **measured** data. The app never simulates solar flux.

## Simulated demo
**Sidebar → Simulated demo** generates a seeded synthetic sawtooth (365 days by default; decay rate, length
and seed are adjustable) so you can try the app without data. Download it from **Data Explorer → Original input file**.
It is labeled *SIMULATED DATA — NOT OBSERVED NASA TELEMETRY* everywhere. **Do not use it in the synopsis.**
