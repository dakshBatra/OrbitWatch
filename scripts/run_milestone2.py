"""Run the full Milestone 2 pipeline; save every table, figure and the dashboard bundle to reports/milestone2/.

    python scripts/run_milestone2.py               # everything (AutoTS takes several minutes)
    python scripts/run_milestone2.py --skip-autots # classical models + Prophet only

Uses the same data and defaults as the dashboard: data/iss_25544_tle_history.csv from 2016-01-01,
altitude range 300-500 km, data/external/f107_daily.csv for F10.7.
Outputs: *.csv tables, figures/*.png (for the presentation) and results.pkl (the dashboard loads it, so the
Milestone 2 pages open instantly during the demo instead of refitting SARIMA and AutoTS).
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_file  # noqa: E402
from src.evaluation import acf_pacf, stationarity_tests  # noqa: E402
from src.library_models import HAS_AUTOTS, HAS_PROPHET, comparison, run_all  # noqa: E402
from src.modelling import (SEASON, anomalies, assumption_tests, eda_summary, residual_table,  # noqa: E402
                           seasonal_strength, weekly_series)
from src.preprocessing import clean_observations, to_daily  # noqa: E402
from src.solar_analysis import load_solar  # noqa: E402

OUT = ROOT / "reports" / "milestone2"
RESULTS_FILE = OUT / "results.pkl"


def figures(weekly: pd.DataFrame, preds: pd.DataFrame, table: pd.DataFrame, bundle: dict, out: Path) -> None:
    """Six presentation figures (matplotlib, white background so they print and project well)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    y = weekly["altitude_km"]

    an = anomalies(weekly)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(y.index, y, lw=1, color="#1f77b4", label="Weekly mean altitude")
    ax.scatter(an.index, y.reindex(an.index), color="#ff7f0e", s=18, zorder=3, label="Unusual week (|robust z| > 3.5)")
    ax.set(title="ISS weekly mean altitude, 2016-2026", ylabel="Altitude (km)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig1_weekly_series.png"); plt.close(fig)

    c = acf_pacf(y, nlags=60)
    bound = 1.96 / np.sqrt(len(y) - 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, col in zip(axes, ["acf", "pacf"]):
        ax.bar(c["lag"], c[col], width=0.6, color="#1f77b4")
        ax.axhline(bound, ls=":", color="#d62728"); ax.axhline(-bound, ls=":", color="#d62728")
        ax.set(title=f"{col.upper()} of the weekly change", xlabel="Lag (weeks)")
    fig.tight_layout(); fig.savefig(out / "fig2_acf_pacf.png"); plt.close(fig)

    models = [m for m in table["model"] if m in preds][:12]
    hist = y[y.index > preds.index[0] - pd.Timedelta(weeks=26)]
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(models) / cols)), cols, figsize=(12, 2.4 * np.ceil(len(models) / cols)),
                             sharex=True, sharey=True, squeeze=False)
    rmse = table.set_index("model")["RMSE_km"]
    for ax, m in zip(axes.flat, models):
        ax.plot(hist.index, hist, color="0.55", lw=1)
        ax.plot(preds.index, preds[m], color="#d62728", lw=1.3, ls="--")
        ax.axvline(preds.index[0], color="0.3", ls=":", lw=0.8)
        ax.set_title(f"{m}  (RMSE {rmse[m]:.2f} km)", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    fig.suptitle("Forecast for the held-out test year (grey: observed, red dashed: forecast)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig3_forecasts_by_model.png"); plt.close(fig)

    t = table[table["family"] != "Counterfactual"].sort_values("RMSE_km", ascending=False)  # ~10 km would flatten the rest
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.2))
    ax.barh(t["model"], t["RMSE_km"], color="#1f77b4", label="RMSE")
    ax.barh(t["model"], t["MAE_km"], color="#ff7f0e", height=0.4, label="MAE")
    for i, v in enumerate(t["RMSE_km"]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    ax.set(title="Test-year error by model (km, lower is better)", xlabel="km")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "fig4_error_metrics.png"); plt.close(fig)

    if "Prophet" in preds:
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.plot(y.index, y, color="0.55", lw=1, label="Observed")
        ax.fill_between(preds.index, preds["prophet_lower"], preds["prophet_upper"], color="#1f77b4", alpha=0.2, label="80 % interval")
        ax.plot(preds.index, preds["Prophet"], color="#1f77b4", lw=1.5, label="Prophet forecast")
        for cp in bundle["prophet"][1]["changepoints"].index:
            ax.axvline(cp, color="#ff7f0e", ls=":", lw=0.8)
        ax.set(title="Prophet: test-year forecast and significant trend changepoints (dotted)", ylabel="Altitude (km)")
        ax.legend(frameon=False, loc="lower left")
        fig.tight_layout(); fig.savefig(out / "fig5_prophet.png"); plt.close(fig)

    res = bundle["info"]["residuals"]
    classical = [m for m in table["model"] if m in res]
    if classical:
        best = classical[0]
        r = res[best]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
        axes[0].plot(r.index, r, lw=0.8, color="#1f77b4"); axes[0].axhline(0, color="0.3", lw=0.8)
        axes[0].set(title=f"{best}: residuals over time", ylabel="km")
        axes[0].xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        axes[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        from statsmodels.tsa.stattools import acf
        a = acf(r, nlags=30)[1:]
        axes[1].bar(np.arange(1, 31), a, width=0.6, color="#1f77b4")
        b = 1.96 / np.sqrt(len(r))
        axes[1].axhline(b, ls=":", color="#d62728"); axes[1].axhline(-b, ls=":", color="#d62728")
        axes[1].set(title="Residual ACF", xlabel="Lag (weeks)")
        axes[2].hist(r, bins=40, color="#1f77b4"); axes[2].set(title="Residual distribution", xlabel="km")
        fig.tight_layout(); fig.savefig(out / "fig6_residuals_best_model.png"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--skip-autots", action="store_true")
    ap.add_argument("--autots-generations", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tle = ROOT / "data" / "iss_25544_tle_history.csv"
    raw, _ = load_file(tle.name, tle.read_bytes())
    clean, report = clean_observations(raw)
    daily = to_daily(clean, report).loc[args.start:]
    solar = ROOT / "data" / "external" / "f107_daily.csv"
    f107 = load_solar(solar.name, solar.read_bytes()) if solar.exists() else None
    weekly = weekly_series(daily, f107)
    weekly.to_csv(OUT / "weekly_series.csv")
    print(f"Weekly series: {len(weekly)} weeks, {int((~weekly['observed']).sum())} interpolated")

    # 1. EDA
    eda_summary(weekly).to_csv(OUT / "eda_summary.csv", index=False)
    anomalies(weekly).to_csv(OUT / "anomalies.csv")
    assumption_tests(weekly).to_csv(OUT / "assumption_tests.csv", index=False)
    pd.DataFrame([seasonal_strength(weekly["altitude_km"])]).to_csv(OUT / "seasonal_strength.csv", index=False)

    # 2. stationarity and ACF/PACF
    st = [stationarity_tests(weekly["altitude_km"], SEASON).assign(variable="altitude")]
    if f107 is not None:
        st.append(stationarity_tests(weekly["f107_sfu"]).assign(variable="F10.7"))
    pd.concat(st).to_csv(OUT / "stationarity.csv", index=False)
    acf_pacf(weekly["altitude_km"], nlags=60).to_csv(OUT / "acf_pacf.csv", index=False)
    print(pd.concat(st).round(4).to_string(index=False))

    # 3-5. classical models, Prophet, AutoTS
    print("Fitting AR ... VARIMA, Holt-Winters, Prophet" + ("" if args.skip_autots else " and AutoTS") +
          " (SARIMA with a 52-week season and AutoTS take a few minutes)...")
    if not HAS_PROPHET:
        print("Prophet not installed: skipped.")
    if not HAS_AUTOTS:
        print("AutoTS not installed: skipped.")
    bundle = run_all(weekly, daily, autots=not args.skip_autots, autots_generations=args.autots_generations)
    preds, table = comparison(bundle)
    info = bundle["info"]

    for k, v in info.items():
        if k.endswith("_aic_table"):
            v.to_csv(OUT / f"aic_{k.removesuffix('_aic_table').lower()}.csv", index=False)
    residual_table(info["residuals"]).to_csv(OUT / "residual_diagnostics.csv", index=False)
    if bundle["prophet"] is not None:
        bundle["prophet"][1]["changepoints"].rename("rate_change").to_csv(OUT / "prophet_changepoints.csv")
    if bundle["autots"] is not None:
        _, board, ainfo = bundle["autots"]
        board.to_csv(OUT / "autots_leaderboard.csv", index=False)
        pd.Series({k: str(v) for k, v in ainfo.items()}).to_csv(OUT / "autots_best.csv", header=["value"])
    table.to_csv(OUT / "model_comparison.csv", index=False)
    preds.to_csv(OUT / "test_predictions.csv")
    skip = ("_aic_table", "residuals")
    pd.Series({k: str(v) for k, v in info.items() if not k.endswith(skip)}).to_csv(OUT / "model_info.csv", header=["value"])
    with RESULTS_FILE.open("wb") as f:
        pickle.dump(bundle, f)
    figures(weekly, preds, table, bundle, OUT / "figures")

    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(table.round(3).to_string(index=False))
    print(f"Done in {time.time() - t0:.0f} s. Tables, figures and results.pkl saved to {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252, which has no "Δ"
    np.seterr(all="ignore")
    main()
