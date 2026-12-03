"""Milestone 3: advanced models (LSTM, GRU, XGBoost, tuned Prophet, AR-GARCH, VAR, PatchTST), compared with the
classical models of Milestone 2 on exactly the same 52-week test year.

    python scripts/run_milestone3.py              # everything (about 10-20 minutes on a laptop CPU)
    python scripts/run_milestone3.py --only XGBoost,VAR   # a quick subset

Reuses the Milestone 2 results (reports/milestone2/results.pkl) when they were made from the same weekly series,
otherwise refits the classical models first. Writes tables, figures and results.pkl to reports/milestone3/.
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

from src.advanced_models import combine, run_advanced, significance  # noqa: E402
from src.data_loader import load_file  # noqa: E402
from src.insights import error_by_horizon, key_findings, reboost_alert, regime_errors, yearly_volatility  # noqa: E402
from src.library_models import comparison, run_all  # noqa: E402
from src.modelling import weekly_series  # noqa: E402
from src.preprocessing import clean_observations, to_daily  # noqa: E402
from src.solar_analysis import load_solar  # noqa: E402

OUT = ROOT / "reports" / "milestone3"
M2_RESULTS = ROOT / "reports" / "milestone2" / "results.pkl"
RESULTS_FILE = OUT / "results.pkl"
CLASSICAL = {"Classical", "Seasonal", "Exogenous", "Multivariate"}
ADVANCED_ORDER = ["LSTM", "GRU", "PatchTST", "XGBoost", "Prophet (tuned)", "AR-GARCH", "VAR", "Ensemble (top 3)"]


def load_weekly(start: str = "2016-01-01"):
    tle = ROOT / "data" / "iss_25544_tle_history.csv"
    raw, _ = load_file(tle.name, tle.read_bytes())
    clean, report = clean_observations(raw)
    daily = to_daily(clean, report).loc[start:]
    solar = ROOT / "data" / "external" / "f107_daily.csv"
    f107 = load_solar(solar.name, solar.read_bytes()) if solar.exists() else None
    return daily, weekly_series(daily, f107)


def milestone2_bundle(weekly: pd.DataFrame, daily: pd.DataFrame) -> dict:
    if M2_RESULTS.exists():
        try:
            with M2_RESULTS.open("rb") as f:
                b = pickle.load(f)
            if b["weekly"].equals(weekly):
                print("Milestone 2 results reused from reports/milestone2/results.pkl")
                return b
        except Exception as exc:  # written by another library version
            print(f"Could not reuse Milestone 2 results ({exc}); refitting")
    print("Refitting the Milestone 2 classical models and Prophet (a few minutes)...")
    return run_all(weekly, daily, autots=False)


def build_all(weekly, daily, only=None) -> dict:
    """Everything the dashboard and the report need, in one picklable bundle."""
    m2 = milestone2_bundle(weekly, daily)
    m2_preds, m2_table = comparison(m2)
    m3 = run_advanced(weekly, only=only)
    preds, table = combine(m2_preds, m2_table, m3)
    best_classical = table[table["family"].isin(CLASSICAL)].iloc[0]["model"]
    sig = significance(preds, table, ["Persistence", best_classical])
    adv = [m for m in ADVANCED_ORDER if m in preds]
    focus = [m for m in dict.fromkeys(adv + [best_classical, "Hybrid (M1 model)", "Persistence"]) if m in preds]
    horizon = error_by_horizon(preds, focus)
    regime = regime_errors(preds, weekly, focus)
    vol = None
    g = m3["extras"].get("AR-GARCH", {})
    if "cond_vol" in g:
        vol = yearly_volatility(g["cond_vol"], weekly)
    decay = m2["info"].get("hybrid", {}).get("decay_km_per_day", np.nan)
    alert = reboost_alert(float(weekly["altitude_km"].iloc[-1]), decay, 410.0, 4, weekly.index[-1])
    return {"weekly": weekly, "m2_info": m2["info"], "m3": m3, "preds": preds, "table": table,
            "best_classical": best_classical, "significance": sig, "horizon": horizon, "regime": regime,
            "yearly_volatility": vol, "alert": alert, "findings": key_findings(table, m3, regime),
            "decay_km_per_day": decay}


def save_tables(b: dict) -> None:
    m3 = b["m3"]
    b["table"].to_csv(OUT / "all_models_comparison.csv", index=False)
    m3["metrics"].to_csv(OUT / "advanced_comparison.csv", index=False)
    b["preds"].to_csv(OUT / "test_predictions_all.csv")
    m3["preds"].to_csv(OUT / "advanced_test_predictions.csv")
    m3["tuning_summary"].to_csv(OUT / "tuning_summary.csv", index=False)
    for name, t in m3["tuning"].items():
        t.to_csv(OUT / f"tuning_{name.split(' ')[0].lower()}.csv", index=False)
    b["significance"].to_csv(OUT / "diebold_mariano.csv", index=False)
    b["horizon"].to_csv(OUT / "error_by_horizon.csv")
    b["regime"].to_csv(OUT / "regime_errors.csv", index=False)
    if b["yearly_volatility"] is not None:
        b["yearly_volatility"].to_csv(OUT / "garch_yearly_volatility.csv", index=False)
    g = m3["extras"].get("AR-GARCH", {})
    if "selection" in g:
        g["selection"].to_csv(OUT / "garch_selection.csv", index=False)
    v = m3["extras"].get("VAR", {})
    if v:
        v["lag_table"].to_csv(OUT / "var_lag_selection.csv", index=False)
        pd.Series({"order": v["order"], "granger_F": v["granger_F"], "granger_p (F10.7 -> altitude)": v["granger_p"],
                   "granger_p (altitude -> F10.7)": v["granger_reverse_p"], "stable": v["stable"],
                   "cum_irf_26w_km_per_sfu": float(v["irf_cum_km_per_sfu"][-1])}).to_csv(OUT / "var_info.csv",
                                                                                          header=["value"])
    pd.Series(m3["notes"], dtype=object).to_csv(OUT / "notes.csv", header=["note"])
    pd.Series(m3["timing"]).to_csv(OUT / "timing_seconds.csv", header=["seconds"])
    (OUT / "key_findings.md").write_text("\n".join(f"- {f}" for f in b["findings"]), encoding="utf-8")


def figures(b: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    preds, table, m3, weekly = b["preds"], b["table"], b["m3"], b["weekly"]
    y = weekly["altitude_km"]
    rmse = table.set_index("model")["RMSE_km"]
    adv = [m for m in ADVANCED_ORDER if m in preds]
    hist = y[y.index > preds.index[0] - pd.Timedelta(weeks=26)]

    # fig7: every advanced model on the test year
    cols = 4
    rows = int(np.ceil(len(adv) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.6 * rows), sharex=True, sharey=True, squeeze=False)
    seen = pd.concat([hist, preds["actual"]] + [preds[m] for m in adv])
    lo, hi = float(seen.min()) - 1.5, float(seen.max()) + 1.5   # a wide GARCH band must not flatten every panel
    for ax, m in zip(axes.flat, adv):
        ax.plot(hist.index, hist, color="0.55", lw=1)
        ax.plot(preds.index, preds["actual"], color="0.35", lw=1)
        band = m3["bands"].get(m)
        if band is not None:
            ax.fill_between(preds.index, band["lower"].clip(lo, hi), band["upper"].clip(lo, hi), color="#6E56CF",
                            alpha=0.15, lw=0)
        ax.set_ylim(lo, hi)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
        ax.plot(preds.index, preds[m], color="#6E56CF", lw=1.4, ls="--")
        ax.axvline(preds.index[0], color="0.3", ls=":", lw=0.8)
        ax.set_title(f"{m}  (RMSE {rmse[m]:.2f} km)", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(adv):]:
        ax.axis("off")
    fig.suptitle("Milestone 3 models on the held-out test year (grey: observed, dashed: forecast, band: 95 %, clipped)",
                 fontsize=11)
    fig.tight_layout(); fig.savefig(out / "fig7_advanced_forecasts.png"); plt.close(fig)

    # fig8: one ranking of every model
    t = table[table["family"] != "Counterfactual"].sort_values("RMSE_km", ascending=False)
    colors = ["#6E56CF" if p == "Milestone 3" else "#0F8A6A" if f in CLASSICAL else "#9AA3B5"
              for p, f in zip(t["phase"], t["family"])]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(t) + 1.3))
    ax.barh(t["model"], t["RMSE_km"], color=colors)
    for i, v in enumerate(t["RMSE_km"]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=7.5)
    if "Persistence" in rmse:
        ax.axvline(rmse["Persistence"], color="#E06A00", ls=":", lw=1)
        ax.text(rmse["Persistence"], len(t) - 0.4, " persistence", color="#E06A00", fontsize=8)
    ax.set(title="Test-year RMSE, all models (violet: Milestone 3, green: classical, grey: baselines / Prophet / AutoTS)",
           xlabel="RMSE (km, lower is better)")
    ax.title.set_fontsize(9)
    fig.tight_layout(); fig.savefig(out / "fig8_all_models_rmse.png"); plt.close(fig)

    # fig9: GARCH volatility
    g = m3["extras"].get("AR-GARCH", {})
    if "cond_vol" in g:
        d = y.diff()
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
        axes[0].bar(d.index, d, width=5, color=np.where(d > 0.2, "#E06A00", "#1F5FBF"))
        axes[0].set(title="Weekly altitude change (orange: reboost weeks)", ylabel="km")
        axes[1].plot(g["cond_vol"].index, g["cond_vol"], color="#C2364A", lw=1.2)
        axes[1].set(title=f"{g['spec']}: conditional volatility of the weekly change", ylabel="km")
        fig.tight_layout(); fig.savefig(out / "fig9_garch_volatility.png"); plt.close(fig)

    # fig10: error growth with horizon
    hz = b["horizon"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    best_m = table[table["phase"] == "Milestone 3"].iloc[0]["model"]
    for m in hz.columns:
        style = dict(lw=2.6, color="#6E56CF") if m == best_m else dict(lw=1.1, alpha=0.7)
        ax.plot(hz.index, hz[m], marker="o", ms=3, label=m, **style)
    ax.set(title="Mean absolute error by forecast horizon (4-week blocks)", xlabel="Weeks ahead", ylabel="MAE (km)")
    ax.legend(ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig10_error_by_horizon.png"); plt.close(fig)

    # fig11: tuning gain
    ts = m3["tuning_summary"]
    if len(ts):
        x = np.arange(len(ts))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
        for ax, (a, c, title) in zip(axes, [("default_val_rmse", "tuned_val_rmse", "Validation RMSE (inside training)"),
                                           ("default_test_rmse", "tuned_test_rmse", "Test-year RMSE")]):
            ax.bar(x - 0.2, ts[a], 0.4, color="#9AA3B5", label="library default")
            ax.bar(x + 0.2, ts[c], 0.4, color="#6E56CF", label="tuned")
            ax.set_xticks(x, ts["model"], rotation=20, fontsize=8)
            ax.set(title=title, ylabel="km")
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig11_tuning_gain.png"); plt.close(fig)

    # fig12: neural network training curves
    nets = [m for m in ("LSTM", "GRU", "PatchTST") if "history" in m3["extras"].get(m, {})]
    if nets:
        fig, axes = plt.subplots(1, len(nets), figsize=(3.6 * len(nets), 3), squeeze=False)
        for ax, m in zip(axes.flat, nets):
            hst = m3["extras"][m]["history"]
            ax.plot(hst["train_loss"], label="train", color="#1F5FBF")
            ax.plot(hst["val_loss"], label="early-stop validation", color="#E06A00")
            ax.set(title=f"{m} training (seed 0)", xlabel="epoch", ylabel="MSE")
            ax.set_yscale("log")
        axes.flat[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / "fig12_training_curves.png"); plt.close(fig)

    # fig13: VAR impulse response
    v = m3["extras"].get("VAR", {})
    if "irf_cum_km_per_sfu" in v:
        irf = np.asarray(v["irf_cum_km_per_sfu"]) * 10
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(np.arange(len(irf)), irf, marker="o", ms=3, color="#C2364A")
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set(title=f"VAR({v['order']}): altitude response to a +10 sfu jump in F10.7\n(Granger p = {v['granger_p']:.3f})",
               xlabel="Weeks after the jump", ylabel="Cumulative change (km)")
        fig.tight_layout(); fig.savefig(out / "fig13_var_irf.png"); plt.close(fig)

    # fig14: headline comparison
    best_adv = table[table["phase"] == "Milestone 3"].iloc[0]["model"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(hist.index, hist, color="0.35", lw=1.4, label="Observed")
    ax.plot(preds.index, preds["actual"], color="0.35", lw=1.4)
    for m, c in [(best_adv, "#6E56CF"), (b["best_classical"], "#0F8A6A"), ("Hybrid (M1 model)", "#E06A00"),
                 ("Persistence", "#9AA3B5")]:
        if m in preds:
            ax.plot(preds.index, preds[m], lw=1.6, ls="--", color=c, label=f"{m} ({rmse[m]:.2f} km)")
    ax.axvline(preds.index[0], color="0.3", ls=":", lw=0.8)
    ax.set(title="Test year: best advanced vs best classical vs hybrid vs persistence", ylabel="Altitude (km)")
    ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out / "fig14_headline_comparison.png"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--only", default="", help="comma-separated subset, e.g. XGBoost,VAR")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    daily, weekly = load_weekly(args.start)
    print(f"Weekly series: {len(weekly)} weeks ({weekly.index[0]:%d %b %Y} to {weekly.index[-1]:%d %b %Y})")
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    b = build_all(weekly, daily, only)
    save_tables(b)
    with RESULTS_FILE.open("wb") as f:
        pickle.dump(b, f)
    figures(b, OUT / "figures")

    cols = ["model", "phase", "family", "RMSE_km", "MAE_km", "MAPE_pct", "val_RMSE_km"]
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print("\nAll models on the test year:")
        print(b["table"][cols].round(3).to_string(index=False))
        print("\nTuning (default vs tuned):")
        print(b["m3"]["tuning_summary"].round(3).to_string(index=False))
        print("\nDiebold-Mariano:")
        print(b["significance"].round(3).to_string(index=False))
    print("\nKey findings:\n" + "\n".join(f"- {f}" for f in b["findings"]))
    print(f"\nAlert: {b['alert']['message']}")
    print(f"Done in {time.time() - t0:.0f} s. Results in {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    np.seterr(all="ignore")
    main()
