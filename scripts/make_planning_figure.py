"""Draw the OrbitWatch planning-tools figure (reboost planner, orbit lifetime, year vs year) from the real data.

    python scripts/make_planning_figure.py

Uses the app's default settings (2016 onward, 0.5 km threshold, 3-day merge) and saves
reports/milestone3/figures/fig15_planning_tools.png plus the numbers it shows in planning_tools.csv.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_file  # noqa: E402
from src.decay_model import DAYS_PER_MONTH, fit_decay_intervals, pooled_decay_rate  # noqa: E402
from src.planning import (SOLAR_SCENARIOS, auto_burns, burns_per_year, decay_at_flux, lifetime_path,  # noqa: E402
                          lifetime_table, plan_path, plan_summary, scale_height_km, year_profile, year_stats)
from src.preprocessing import clean_observations, to_daily  # noqa: E402
from src.reboost_detection import detect_threshold  # noqa: E402
from src.solar_analysis import interval_solar, load_solar  # noqa: E402

OUT = ROOT / "reports" / "milestone3"


def main(start: str = "2016-01-01", floor_km: float = 410.0, burn_km: float = 2.0, year_a: int = 2016,
         year_b: int = 2025) -> None:
    tle = ROOT / "data" / "iss_25544_tle_history.csv"
    raw, _ = load_file(tle.name, tle.read_bytes())
    clean, report = clean_observations(raw)
    daily = to_daily(clean, report).loc[start:]
    alt = daily["altitude_km"].dropna()
    events = detect_threshold(daily, 0.5, 3, 0.0)
    intervals = fit_decay_intervals(daily, events)
    rate = pooled_decay_rate(intervals)
    solar = ROOT / "data" / "external" / "f107_daily.csv"
    f107 = load_solar(solar.name, solar.read_bytes())
    merged = interval_solar(intervals[intervals["flag"] == "ok"], f107)
    merged = merged[merged["f107_days"] > 0]
    slope, intercept = np.polyfit(merged["f107_mean_sfu"], merged["decay_km_per_month"], 1)
    now_km, now = float(alt.iloc[-1]), alt.index[-1]
    f_now = float(f107[f107.index <= now].dropna().iloc[-81:].mean())

    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) reboost planner, automatic burns at floor + 0.5 km
    days = 365
    burns = auto_burns(now_km, now, rate, floor_km, burn_km, days, 0.5)
    path = plan_path(now_km, now, rate, burns, days)
    s = plan_summary(path, burns, floor_km)
    recent = alt[alt.index > now - pd.Timedelta(days=180)]
    ax[0].plot(recent.index, recent, color="#1F5FBF", lw=1, label="observed")
    ax[0].plot(path.index, path, color="#2E8B57", lw=1.6, label=f"plan: {s['n_burns']} burns of {burn_km:.0f} km")
    ax[0].plot(path.index, now_km - rate * np.arange(len(path)), color="#C2364A", lw=1, ls="--", label="no burns")
    ax[0].scatter([d for d, _ in burns], path.reindex([d for d, _ in burns]), marker="^", color="#E06A00", zorder=3,
                  s=28)
    ax[0].axhline(floor_km, color="#E06A00", ls=":", lw=1)
    ax[0].set_title(f"(a) Reboost planner: {floor_km:.0f} km floor, {rate * DAYS_PER_MONTH:.2f} km/month drag",
                    fontsize=9)
    ax[0].set_ylabel("Altitude (km)")
    ax[0].legend(fontsize=7, frameon=False, loc="lower left")
    ax[0].tick_params(axis="x", labelsize=7, rotation=30)

    # (b) orbit lifetime with no reboosts
    def r_at(f):
        return rate * decay_at_flux(f, slope, intercept) / decay_at_flux(f_now, slope, intercept)

    scen = {f"now ({f_now:.0f} sfu)": f_now, **{k.lower(): v for k, v in SOLAR_SCENARIOS.items()}}
    params = {k: (r_at(f), scale_height_km(f)) for k, f in scen.items()}
    tbl = lifetime_table(now_km, now, params)
    horizon = int(tbl["days"].max() * 1.03)
    for (name, (r_, h_)), col in zip(params.items(), ["#1F5FBF", "#2E8B57", "#B08D57", "#C2364A"]):
        hp = lifetime_path(now_km, r_, h_, horizon)
        keep = np.isfinite(hp) & (hp >= 180)
        ax[1].plot(now + pd.to_timedelta(np.arange(horizon + 1)[keep], unit="D"), hp[keep], color=col,
                   lw=1.8 if name.startswith("now") else 1.2, label=name)
    for lvl in (350, 300, 250, 200):
        ax[1].axhline(lvl, color="0.6", ls=":", lw=0.7)
    ax[1].set_title("(b) Orbit lifetime if reboosts stopped", fontsize=9)
    ax[1].set_ylabel("Altitude (km)")
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].tick_params(axis="x", labelsize=7)

    # (c) year vs year
    for y, col in ((year_a, "#1F5FBF"), (year_b, "#E06A00")):
        prof = year_profile(alt, y)
        st = year_stats(alt, events, intervals, y, f107)
        ax[2].plot(prof["day_of_year"], prof["change_km"], color=col, lw=1.2,
                   label=f"{y}: {st['decay_km_per_month']:.2f} km/mo drag, {st['reboosts']} reboosts, "
                         f"F10.7 {st['mean_f107_sfu']:.0f}")
    ms = pd.date_range("2025-01-01", periods=12, freq="MS")
    ax[2].set_xticks(ms.day_of_year, ms.strftime("%b"), fontsize=7)
    ax[2].set_title(f"(c) Year vs year: {year_a} against {year_b}", fontsize=9)
    ax[2].set_ylabel("Change since 1 Jan (km)")
    ax[2].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "fig15_planning_tools.png")
    plt.close(fig)

    piv = tbl.pivot(index="altitude_km", columns="scenario", values="months").round(1)
    sa, sb = (year_stats(alt, events, intervals, y, f107) for y in (year_a, year_b))
    rows = [("drag_km_per_month", rate * DAYS_PER_MONTH), ("current_f107_sfu", f_now), ("altitude_now_km", now_km),
            ("as_of", f"{now:%Y-%m-%d}"), ("plan_burns_12_months", s["n_burns"]),
            ("burns_per_year_2km", burns_per_year(rate, burn_km))]
    rows += [(f"months_to_{int(a)}km_{c}", piv.loc[a, c]) for a in piv.index for c in piv.columns]
    rows += [(f"{k}_{y}", st[k]) for y, st in ((year_a, sa), (year_b, sb))
             for k in ("decay_km_per_month", "reboosts", "mean_f107_sfu", "total_raise_km")]
    pd.DataFrame(rows, columns=["quantity", "value"]).to_csv(OUT / "planning_tools.csv", index=False)
    print(pd.DataFrame(rows, columns=["quantity", "value"]).to_string(index=False))


if __name__ == "__main__":
    main()
