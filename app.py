"""OrbitWatch: forecasting the ISS altitude sawtooth (Streamlit UI only).

All calculations live in ``src/``; look and feel live in ``ui.py`` and ``assets/style.css``.
Run from the project root:  streamlit run app.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data_loader import DataFormatError, load_file
from src.decay_model import (DAYS_PER_MONTH, REFERENCE_KM_PER_MONTH, decay_summary,
                             fit_decay_intervals, pooled_decay_rate)
from src.eda import (classical_decomposition, daily_change, non_reboost_changes, rolling_stats,
                     yearly_summary)
from src.advanced_models import HAS_XGBOOST, parse_cfg, xgb_future
from src.insights import forecast_bias, key_findings, reboost_alert
from src.evaluation import HAS_STATSMODELS, STATSMODELS_HINT, acf_pacf, stationarity_tests
from src.library_models import HAS_AUTOTS, INSTALL_HINT, autots_search, comparison, run_all
from src.modelling import (FUTURE_MODELS, SEASON, anomalies, assumption_tests, eda_summary, future_forecast,
                           residual_table, seasonal_strength, train_test, weekly_series)
from src.planning import (LIFETIME_LEVELS_KM, SOLAR_SCENARIOS, auto_burns, burns_per_year, decay_at_flux,
                          lifetime_path, lifetime_table, plan_path, plan_summary, scale_height_km, year_profile,
                          year_stats)
from src.preprocessing import clean_observations, interpolate_for_analysis, to_daily
from src.reboost_detection import (ChangePointUnavailable, compare_event_sets, detect_changepoints,
                                   detect_threshold)
from src.reboost_forecast import (HORIZONS, event_intervals, forecast_next_event, hybrid_paths,
                                  interval_stats)
from src.simulation import SIMULATED_LABEL, simulate_altitude
from src.solar_analysis import correlation, interval_solar, load_solar
from ui import (ALERT, BURN, FIT, LILAC, MUTED, ORBIT, ORBIT_BAND, PAPER, SAND, TEXT, apply_theme, callout, chart,
                findings, footer, hero, page_header, readouts, sawtooth_3d, sawtooth_svg, solar_3d, source_line, steps,
                style, table)

TITLE = "OrbitWatch"
SUBTITLE = "Forecasting the ISS Altitude Sawtooth with Classical, Machine-Learning and Deep-Learning Models"
ROOT = Path(__file__).parent
DATA_DIR, SOLAR_FILE = ROOT / "data", ROOT / "data" / "external" / "f107_daily.csv"
RESULTS_FILE = ROOT / "reports" / "milestone2" / "results.pkl"  # written by scripts/run_milestone2.py

# Display names for model families and models (the analysis code keeps its own short keys).
FAMILY = {"Classical": "Classical", "Seasonal": "Seasonal", "Exogenous": "With F10.7", "Multivariate": "Multivariate",
          "Library (4)": "Prophet", "AutoTS (5)": "AutoTS", "Baseline": "Baseline", "Counterfactual": "Counterfactual"}
MODEL_NAMES = {"Hybrid (M1 model)": "Hybrid model"}
CLASSICAL = {"Classical", "Seasonal", "With F10.7", "Multivariate"}
LIBRARY = {"Prophet", "AutoTS"}

st.set_page_config(page_title="OrbitWatch", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()
st.logo(str(ROOT / "assets" / "logo.svg"), icon_image=str(ROOT / "assets" / "icon.svg"), size="large")


# ------------------------------------------------------------- caching ----
@st.cache_data(show_spinner="Loading and cleaning data…")
def prepare(name: str, content: bytes, alt_lo: float, alt_hi: float):
    """Load -> clean -> daily. Cached on the file bytes and settings."""
    raw, kind = load_file(name, content)
    clean, report = clean_observations(raw, (alt_lo, alt_hi))
    return raw, to_daily(clean, report), report, kind


@st.cache_data(show_spinner="Running change-point detection…")
def cached_changepoints(daily: pd.DataFrame, min_jump: float, separation: int) -> pd.DataFrame:
    return detect_changepoints(daily, max(min_jump, 0.1), separation)


@st.cache_data(show_spinner="Loading F10.7…")
def cached_f107() -> pd.Series:
    return load_solar(SOLAR_FILE.name, SOLAR_FILE.read_bytes())


@st.cache_data(show_spinner="Running ADF and KPSS tests…")
def cached_weekly_stationarity(series: pd.Series, seasonal_period: int | None):
    return stationarity_tests(series, seasonal_period)


@st.cache_data(show_spinner="Fitting AR … VARIMA, Holt-Winters and Prophet (first run: a few minutes)…")
def cached_bundle(weekly: pd.DataFrame, daily: pd.DataFrame) -> dict:
    return run_all(weekly, daily)


@st.cache_resource(show_spinner="Loading saved model results…")
def load_saved(mtime: float) -> dict | None:
    """Our own pickle from scripts/run_milestone2.py; ``mtime`` reloads it when the script runs again."""
    try:
        with RESULTS_FILE.open("rb") as f:
            return pickle.load(f)
    except Exception:  # stale or partial file from another library version: fall back to fitting live
        return None


@st.cache_data(show_spinner="Refitting on every week and forecasting ahead…")
def cached_future(weekly: pd.DataFrame, orders: dict, model: str, h: int) -> pd.DataFrame:
    return future_forecast(weekly, orders, model, h)


@st.cache_data(show_spinner="Refitting tuned XGBoost on every week…")
def cached_xgb_future(weekly: pd.DataFrame, cfg_text: str, h: int, test_errors: tuple) -> pd.DataFrame:
    return xgb_future(weekly, parse_cfg(cfg_text), h, np.array(test_errors))


@st.cache_data(show_spinner=False)
def cached_autots(weekly: pd.DataFrame):
    train, test = train_test(weekly)
    return autots_search(train["altitude_km"], len(test))


def csv_bytes(df: pd.DataFrame, index: bool = False) -> bytes:
    return df.to_csv(index=index).encode()


def fmt(v, spec: str = ".2f", none: str = "n/a") -> str:
    return none if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def fmt_p(p) -> str:
    return fmt(p, ".3f") if p is None or np.isnan(p) or p >= 0.001 else "< 0.001"


def p_text(p) -> str:
    """'p = 0.451' or 'p < 0.001'."""
    s = fmt_p(p)
    return f"p {s}" if s.startswith("<") else f"p = {s}"


# ------------------------------------------------------------- sidebar ----
st.sidebar.header("Data source")
st.sidebar.caption("These settings apply to every page.")
local_files = sorted(p for p in DATA_DIR.glob("*") if p.suffix.lower() in {".csv", ".txt", ".tle"})
modes = (["File in data/ folder"] if local_files else []) + ["Upload a file", "Simulated demo (not real)"]
mode = st.sidebar.radio("Source", modes, label_visibility="collapsed")

name = content = None
is_simulated = False
if mode == "File in data/ folder":
    chosen = st.sidebar.selectbox("File", local_files, format_func=lambda p: p.name)
    name, content = chosen.name, chosen.read_bytes()
elif mode == "Upload a file":
    up = st.sidebar.file_uploader("Space-Track CSV, TLE text, or altitude / x-y-z CSV", type=["csv", "txt", "tle"])
    if up is not None:
        name, content = up.name, up.getvalue()
else:
    is_simulated = True
    with st.sidebar.expander("Simulation settings", expanded=False):
        sim_days = st.slider("Days", 365, 2000, 365, 5)
        sim_rate = st.slider("Nominal decay (km/month)", 0.5, 4.0, 2.0, 0.1)
        sim_seed = st.number_input("Random seed", 0, 9999, 42)
    sim = simulate_altitude(days=sim_days, decay_km_per_month=sim_rate, seed=int(sim_seed))
    name, content = "simulated_iss_altitude.csv", sim.to_csv(index=False).encode()

st.sidebar.header("Analysis settings")
alt_lo, alt_hi = st.sidebar.slider("Plausible altitude range (km)", 250.0, 550.0, (300.0, 500.0), 5.0)
threshold = st.sidebar.slider("Reboost threshold: daily rise above (km)", 0.1, 3.0, 0.5, 0.1,
                              help="Best value depends on noise, sampling and aggregation.")
min_jump = st.sidebar.slider("Minimum event size (km)", 0.0, 3.0, 0.0, 0.1,
                             help="Drop merged events whose total jump is smaller than this.")
separation = st.sidebar.slider("Merge rises closer than (days)", 1, 10, 3)
window = st.sidebar.slider("Rolling window (days)", 7, 180, 30)

# ---------------------------------------------------------------- data ----
daily = raw = report = kind = None
load_error = None
if content is not None:
    try:
        raw, daily_all, report, kind = prepare(name, content, alt_lo, alt_hi)
    except (DataFormatError, ValueError) as exc:
        load_error = f"Could not use {name}: {exc}"
    else:
        obs_all = daily_all["altitude_km"].dropna()
        if len(obs_all) < 2:
            load_error = "Fewer than 2 valid daily points after cleaning. Check the file and the altitude range."
        else:
            first, last = obs_all.index[0].date(), obs_all.index[-1].date()
            default_start = max(first, pd.Timestamp("2016-01-01").date())
            default_start = first if default_start >= last else default_start
            rng = st.sidebar.date_input("Analysis period", (default_start, last), min_value=first,
                                        max_value=last, help="Starts in 2016 by default for long real records.")
            start, end = rng if len(rng) == 2 else (default_start, last)
            daily = daily_all.loc[str(start):str(end)]
            if is_simulated:
                kind = "Simulated (deterministic, seeded)"

# Shared results, computed once per run for every page.
alt = events = intervals = dsum = decay_changes = changes = forecast = iv_days = None
rate = np.nan
if daily is not None and daily["altitude_km"].notna().sum() >= 30:
    alt = daily["altitude_km"].dropna()
    events = detect_threshold(daily, threshold, separation, min_jump)
    intervals = fit_decay_intervals(daily, events)
    dsum = decay_summary(intervals)
    decay_changes = non_reboost_changes(daily, events)
    changes = daily_change(daily)
    forecast = forecast_next_event(events, alt.index[-1])
    iv_days = event_intervals(events)
    rate = pooled_decay_rate(intervals)
    if np.isnan(rate):
        rate = -float(decay_changes["delta_km"].median())


def require_data() -> None:
    """Stop a page with a clear next step when there is nothing to analyse."""
    if load_error:
        st.error(load_error)
        st.stop()
    if daily is None:
        st.info("Choose a dataset in the sidebar (open it with the arrow at the top left): a file in data/, an "
                "upload, or the simulated demo.")
        st.stop()
    if alt is None:
        st.error(f"Only {int(daily['altitude_km'].notna().sum())} observed days in the selected period. "
                 "Widen the analysis period in the sidebar to at least 30 days.")
        st.stop()


def header(title: str, lede: str) -> None:
    page_header(title, lede)
    require_data()
    source_line(name, kind, is_simulated, SIMULATED_LABEL,
                f"{alt.index[0]:%d %b %Y} to {alt.index[-1]:%d %b %Y}, {len(alt):,} daily points.")
    if len(alt) < 500:
        st.warning(f"Only {len(alt)} daily points in this period; widen it in the sidebar for reliable results.")


def altitude_figure(title: str = "ISS altitude over time") -> go.Figure:
    fig = go.Figure(go.Scatter(x=alt.index, y=alt, name="Daily mean altitude", line=dict(color=ORBIT, width=1.4),
                               hovertemplate="%{x|%d %b %Y}<br>%{y:.2f} km<extra></extra>"))
    if len(events):
        fig.add_trace(go.Scatter(x=events["end_date"], y=events["altitude_after_km"], mode="markers",
                                 name="Candidate reboost",
                                 marker=dict(color=BURN, symbol="triangle-up", size=8, line=dict(color=PAPER, width=0.8)),
                                 customdata=events["jump_km"],
                                 hovertemplate="%{x|%d %b %Y}<br>jump +%{customdata:.2f} km<extra></extra>"))
    return style(fig, title, "Altitude (km)")


# ------------------------------------------------------- weekly series and model results ----
def weekly_data() -> pd.DataFrame:
    """Weekly mean altitude (+ weekly F10.7) of the current analysis period."""
    return weekly_series(daily, cached_f107() if SOLAR_FILE.exists() else None)


def model_weekly() -> pd.DataFrame:
    """Weekly series for modelling; stops the page if statsmodels or history is missing."""
    if not HAS_STATSMODELS:
        st.error(f"This page needs statsmodels. {STATSMODELS_HINT}")
        st.stop()
    weekly = weekly_data()
    try:
        train_test(weekly)
    except ValueError as exc:
        st.error(f"{exc} Widen the analysis period in the sidebar.")
        st.stop()
    return weekly


def saved_matches(weekly: pd.DataFrame) -> dict | None:
    saved = load_saved(RESULTS_FILE.stat().st_mtime) if RESULTS_FILE.exists() else None
    return saved if saved is not None and saved["weekly"].equals(weekly) else None


def model_results() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """(bundle, test predictions, metric table with display names). Uses the saved run of
    scripts/run_milestone2.py when it was made from exactly this weekly series; otherwise fits live."""
    weekly = model_weekly()
    bundle = saved_matches(weekly)
    if bundle is not None:
        when = pd.Timestamp(RESULTS_FILE.stat().st_mtime, unit="s").tz_localize("UTC").tz_convert("Asia/Kolkata")
        st.caption(f"Model results from the saved run of {when:%d %b %Y, %H:%M} IST.")
    else:
        bundle = dict(cached_bundle(weekly, daily))
        st.caption("Models fitted live for this analysis period. Run `python scripts/run_milestone2.py` once to save "
                   "them (including AutoTS) so this page opens instantly.")
    key = (weekly.index[0], weekly.index[-1])
    if bundle.get("autots") is None and st.session_state.get("autots_key") == key:
        bundle["autots"] = st.session_state["autots_result"]
    preds, tbl = comparison(bundle)
    tbl = tbl.assign(model=tbl["model"].replace(MODEL_NAMES), family=tbl["family"].replace(FAMILY))
    return bundle, preds.rename(columns=MODEL_NAMES), tbl


def metric_table(tbl: pd.DataFrame, rows: pd.DataFrame | None = None, highlight_best: bool = True) -> None:
    show = (rows if rows is not None else tbl)
    df = show.rename(columns={"model": "Model", "family": "Type", "spec": "Specification", "RMSE_km": "RMSE (km)",
                              "MAE_km": "MAE (km)", "MAPE_pct": "MAPE (%)", "LjungBox_p": "Ljung-Box p"})
    df = df[["Model", "Type", "Specification", "RMSE (km)", "MAE (km)", "MAPE (%)", "AIC", "Ljung-Box p"]]
    best = show.reset_index(drop=True)
    best = int(best.index[best["family"].isin(CLASSICAL)][0]) if highlight_best and best["family"].isin(CLASSICAL).any() else None
    table(df, {"RMSE (km)": ".3f", "MAE (km)": ".3f", "MAPE (%)": ".3f", "AIC": ".1f", "Ljung-Box p": fmt_p},
          highlight=best, caption="Highlighted: best classical model. Ljung-Box p > 0.05 means no autocorrelation is "
                                  "left in the residuals; AIC compares models only within one family.")


# ---------------------------------------------------------------- pages ----
def overview() -> None:
    if alt is None:
        page_header(TITLE, "Watching the space station fall, get boosted, and fall again: a decade of its altitude, "
                           "forecast and turned into plans.")
        if load_error:
            st.error(load_error)
        else:
            st.info("Choose a dataset in the sidebar. The simulated demo works without any files.")
        return
    recent_iv = interval_stats(iv_days)["median_days"] if len(iv_days) else np.nan
    med = dsum["median_km_per_month"]
    finding = (f"Between burns, drag pulls the station down by about {med:.1f} km a month. Flight controllers raise "
               f"it again every {recent_iv:.0f} days or so, by {events['jump_km'].median():.1f} km at a time."
               if not np.isnan(med) and len(iv_days) else
               "Too few clear reboosts in this period to summarise the sawtooth. Try a longer period.")
    p14 = forecast.get("p_within_14d")
    hud = [("Altitude", f"{alt.iloc[-1]:.1f}", "km", "o"),
           ("Decay", fmt(med, ".2f"), "km/mo", ""),
           ("Reboosts", f"{len(events)}", "", "b"),
           ("Burn ≤ 14 d", "n/a" if p14 is None else f"{p14:.0%}", "", "f")]
    hero(TITLE, f"Watching the space station fall, get boosted, and fall again. {alt.index[0]:%Y}–{alt.index[-1]:%Y} "
                f"of altitude data, forecast with 23 models and turned into reboost plans.", sawtooth_svg(alt, events), finding,
         altitude_km=float(alt.iloc[-1]), hud=hud)

    items = [("Latest altitude", f"{alt.iloc[-1]:.1f}", "km", f"{alt.index[-1]:%d %b %Y}", "orbit"),
             ("Median decay rate", fmt(med, ".2f"), "km/month", "between reboosts", ""),
             ("Reboosts found", len(events), "", f"since {alt.index[0]:%b %Y}", "burn"),
             ("Next reboost within 14 days", "n/a" if p14 is None else f"{p14:.0%}", "", "chance, from past gaps", "")]
    saved = saved_matches(weekly_data()) if HAS_STATSMODELS and RESULTS_FILE.exists() else None
    if saved is not None:
        _, tbl = comparison(saved)
        tbl = tbl.assign(family=tbl["family"].replace(FAMILY))
        bc = tbl[tbl["family"].isin(CLASSICAL)].iloc[0]
        items.append(("Best classical forecast", bc["model"], "", f"RMSE {bc['RMSE_km']:.2f} km over a year", "fit"))
    m3b = load_m3(M3_FILE.stat().st_mtime) if M3_FILE.exists() else None
    m3_note = "Run scripts/run_milestone3.py"
    if m3b is not None:
        a3 = m3b["table"][m3b["table"]["phase"] == "Milestone 3"].iloc[0]
        m3_note = f"Best advanced: {a3['model']}, {a3['RMSE_km']:.2f} km"
        items.append(("Best advanced forecast", a3["model"], "", f"RMSE {a3['RMSE_km']:.2f} km over a year", "lilac"))
    readouts(items)
    source_line(name, kind, is_simulated, SIMULATED_LABEL,
                f"{alt.index[0]:%d %b %Y} to {alt.index[-1]:%d %b %Y}, {len(alt):,} daily points.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Why watch the orbit")
        st.markdown("At about 420 km the International Space Station still brushes the top of the atmosphere. That "
                    "faint drag costs it a kilometre or more every month, so every few weeks a docked vehicle fires "
                    "its engines and pushes the station back up. Plotted over time, the altitude is a **sawtooth**: "
                    "slow slides down, sudden steps up. How steep the slides are depends on the Sun.")
        st.html('<p class="analogy">Like a ball rolling down a long, gentle slope, with someone carrying it back up '
                'every few weeks. OrbitWatch measures the slope, learns when the carry happens, and asks which models '
                'can tell where the ball will be a year from now.</p>')
    with c2:
        st.subheader("What OrbitWatch does")
        st.markdown(
            "- **Measures** the drag between burns and links it to solar activity (F10.7).\n"
            "- **Finds** every reboost in ten years of orbital data and estimates when the next one is due.\n"
            "- **Forecasts** the altitude a year ahead with 23 models, from ARIMA and Prophet to XGBoost, LSTM and "
            "a PatchTST transformer, all scored on the same held-out year.\n"
            "- **Plans**: a reboost planner, an orbit-lifetime estimator and a year-vs-year comparison turn the "
            "numbers into decisions.")
    st.subheader("How it works")
    steps([("Load", "TLE history; altitude from mean motion"),
           ("Clean", "Validate, de-duplicate, range-check, daily mean"),
           ("Explore", "Trends, gaps, anomalies, seasonality"),
           ("Find reboosts", "Sudden daily rises become events"),
           ("Model decay", "A line through each stretch between burns"),
           ("Prepare", "Weekly series, stationarity tests, orders"),
           ("Forecast", "Classical models on one held-out year"),
           ("Advance", "LSTM, GRU, PatchTST, XGBoost, GARCH, VAR"),
           ("Compare", "RMSE, MAE, MAPE, Diebold–Mariano"),
           ("Plan", "Reboost planner, orbit lifetime, early warning")])
    st.subheader("Explore the analysis")
    best = f"Best classical: {bc['model']}, {bc['RMSE_km']:.2f} km" if saved is not None else "Fifteen approaches compared"
    tiles = [("Data", "Source, cleaning and the shape of the record", f"{len(alt):,} daily points"),
             ("Reboosts", "Burns found, and the drag measured between them", f"{len(events)} reboosts, {fmt(med)} km/month"),
             ("Solar", "Drag against solar radio flux", "F10.7, 2016 to today"),
             ("Compare", "Any two years side by side", "Altitude, burns, drag, Sun"),
             ("Models", "Classical forecasts scored on one held-out year", best),
             ("Advanced", "Deep learning, boosting, GARCH, VAR, PatchTST", m3_note),
             ("Forecast", "Chance of a burn in the coming weeks", "n/a" if p14 is None else f"{p14:.0%} within 14 days"),
             ("Future", "Altitude forecast up to a year ahead", "Tuned XGBoost and classical models"),
             ("Planner", "Plan burns and test them against a floor", "Automatic or hand-picked dates"),
             ("Lifetime", "If reboosts stopped today", "Months to 350, 300 and 200 km"),
             ("Insights", "Early warning, where models fail", "Actions, limitations, future scope"),
             ("About", "Background, objectives, related work, references", "Author and sources")]
    for r in range(0, len(tiles), 4):
        for col, (key, desc, note) in zip(st.columns(4, gap="small"), tiles[r:r + 4]):
            with col.container(border=True, key=f"tile_{key.lower()}"):
                st.page_link(PAGES[key], label=PAGES[key].title)
                st.html(f'<p class="tile-d">{desc}</p><p class="tile-n">{note}</p>')


# ---------------------------------------------------------------- data ----
def data_page() -> None:
    header("Data", "Where the altitude record comes from, how clean it is, and how it behaves day to day and week "
                   "to week.")
    t0, t1, t2 = st.tabs(["Dataset", "Daily record", "Weekly series"])
    with t0:
        dataset_tab()
    with t1:
        daily_record()
    with t2:
        weekly_eda()


def dataset_tab() -> None:
    weekly = weekly_data()
    readouts([("Raw element sets", f"{report.raw_rows:,}", "", "rows in the file", ""),
              ("After cleaning", f"{report.clean_rows:,}", "", "valid, unique epochs", "fit"),
              ("Daily points", f"{len(alt):,}", "", "in the analysis period (≥ 500 needed)", "orbit"),
              ("Weekly points", f"{len(weekly):,}", "", "the modelling series", "")])
    if is_simulated:
        st.markdown("The current source is the **simulated demo**, built by `src/simulation.py` with a fixed seed. "
                    "Choose the file in data/ in the sidebar for the real record.")
    st.markdown(
        "| Attribute | Value |\n|---|---|\n"
        "| Object | International Space Station (ZARYA), NORAD catalogue number 25544 |\n"
        "| Source | Two-line element (TLE / OMM) history from the [IAU CPS SatChecker](https://satchecker.cps.iau.org) "
        "archive, which mirrors [Space-Track.org](https://www.space-track.org) and [CelesTrak](https://celestrak.org) |\n"
        "| Licence and terms | Space-Track data is free with an account; its user agreement asks users to cite "
        "*Orbital data: Space-Track.org* and not to redistribute raw files. CelesTrak data is public |\n"
        "| Nature of data | Published orbital elements of the ISS. The analysed variable is the **mean altitude**, "
        "derived from mean motion with Kepler's third law |\n"
        f"| Time index | `EPOCH` in UTC, irregular (median {report.median_sampling_hours or 0:.1f} h between element sets), "
        "aggregated to calendar days and to Sunday-ending weeks |\n"
        f"| Period | File: {pd.Timestamp(report.first_timestamp):%d %b %Y} to {pd.Timestamp(report.last_timestamp):%d %b %Y}. "
        f"Analysis: {alt.index[0]:%d %b %Y} to {alt.index[-1]:%d %b %Y} |\n"
        f"| Volume | {report.raw_rows:,} raw rows; {len(alt):,} observed days; {len(weekly):,} weeks |\n"
        "| File format | CSV (`data/iss_25544_tle_history.csv`) |\n"
        f"| Quality notes | {report.duplicate_timestamps:,} duplicate epochs (both mirrors) and "
        f"{report.out_of_range_altitudes} out-of-range altitudes removed; "
        f"{int(daily['altitude_km'].isna().sum())} days without data kept as gaps; reboost jumps are genuine "
        "events and are kept |\n"
        "| Solar driver | Daily F10.7 radio flux (sfu) from [LASP LISIRD](https://lasp.colorado.edu/lisird/), "
        "Penticton observatory |")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("**Data dictionary**")
        st.markdown(
            "| Column | Unit | Type | Meaning |\n|---|---|---|---|\n"
            "| `date` | UTC day | date (index) | Calendar day of the daily series |\n"
            "| `altitude_km` | km | float | Daily mean altitude above the equatorial radius |\n"
            "| `perigee_km` | km | float | Lowest point of the orbit, a(1 − e) − R |\n"
            "| `apogee_km` | km | float | Highest point of the orbit, a(1 + e) − R |\n"
            "| `n_obs` | count | int | Valid element sets that day (0 = missing day) |\n"
            "| `observed` | – | bool | Weekly series: False when the week was interpolated |\n"
            "| `f107_sfu` | sfu | float | Weekly mean F10.7 solar radio flux |")
    with c2:
        st.markdown("**How altitude is derived**")
        st.latex(r"n = \frac{2\pi \cdot \text{MEAN\_MOTION}}{86400}, \qquad a = \left(\frac{\mu}{n^{2}}\right)^{1/3}")
        st.latex(r"h = a - 6378.137\ \text{km}, \qquad \mu = 398600.4418\ \text{km}^3/\text{s}^2")
        st.caption("A mean altitude: it ignores SGP4 corrections, so its absolute level can be off by a few km, but "
                   "the bias is nearly constant. Changes (decay, reboost jumps) are what this analysis studies.")


def daily_record() -> None:
    readouts([
        ("Daily observations", f"{len(alt):,}", "", f"{alt.index[0]:%d %b %Y} to {alt.index[-1]:%d %b %Y}", "orbit"),
        ("Missing days", f"{int(daily['altitude_km'].isna().sum()):,}", "", "kept as gaps, never filled", ""),
        ("Lowest / highest", f"{alt.min():.1f} / {alt.max():.1f}", "km", "", ""),
        ("Total change", f"{alt.iloc[-1] - alt.iloc[0]:+.2f}", "km", "first to last day", ""),
    ])
    chart(altitude_figure())

    st.subheader("Quality")
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        q = report.as_frame().astype(str)
        q.iloc[:, 0] = q.iloc[:, 0].str.replace("_", " ").str.capitalize()
        q.columns = ["Check", "Value"]
        table(q, numeric=set(), caption="Cleaning report for the whole file. Rows are dropped, never invented; "
                                        "duplicate epochs keep the first record.")
    with c2:
        snap = daily.dropna(subset=["altitude_km"]).head(8).round(3).reset_index()
        snap.iloc[:, 0] = pd.to_datetime(snap.iloc[:, 0]).dt.strftime("%d %b %Y")
        snap.columns = [{"altitude_km": "Altitude (km)", "perigee_km": "Perigee (km)", "apogee_km": "Apogee (km)",
                         "n_obs": "Records"}.get(str(c), str(c).replace("_", " ").capitalize()) for c in snap.columns]
        table(snap, {"Records": "d"}, caption="First daily rows (Records = valid element sets that day).")
    obs = daily["n_obs"]
    fig = go.Figure(go.Bar(x=obs.index, y=obs, name="Records per day", marker_color=SAND))
    missing = obs[obs == 0]
    fig.add_trace(go.Scatter(x=missing.index, y=[0] * len(missing), mode="markers", name="Day with no valid data",
                             marker=dict(color=ALERT, symbol="line-ns-open", size=14)))
    chart(style(fig, "Missing data: raw records per day", "Records"))

    st.subheader("Movement")
    fig = go.Figure(go.Scatter(x=changes.index, y=changes["delta_km"], mode="lines", name="Daily change",
                               line=dict(color=ORBIT, width=1)))
    fig.add_hline(y=threshold, line_dash="dot", line_color=BURN, annotation_text="reboost threshold")
    chart(style(fig, "Daily altitude change Δh = h(t) − h(t−1)", "Δ altitude (km)"))
    roll = rolling_stats(daily, window)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    fig.add_trace(go.Scatter(x=roll.index, y=roll["altitude_km"], name="Altitude", line=dict(color=SAND, width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=roll.index, y=roll["rolling_mean"], name=f"{window}-day mean",
                             line=dict(color=ORBIT, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=roll.index, y=roll["rolling_std"], name=f"{window}-day std",
                             line=dict(color=BURN, width=1.5)), 2, 1)
    fig.update_yaxes(title_text="Altitude (km)", row=1, col=1)
    fig.update_yaxes(title_text="Std (km)", row=2, col=1)
    chart(style(fig, f"Rolling mean and standard deviation ({window}-day window)", None))
    c1, c2 = st.columns(2, gap="medium")
    chart(style(px.histogram(changes, x="delta_km", nbins=120, color_discrete_sequence=[ORBIT]),
                "Histogram of daily altitude changes", "Days", "Δ altitude (km)"), c1)
    chart(style(px.box(decay_changes, y="delta_km", points=False, color_discrete_sequence=[ORBIT]),
                "Daily change on days without a reboost", "Δ altitude (km)", ""), c2)
    st.caption("Most days show a small loss (drag). The thin right tail of large rises is the reboosts.")

    st.subheader("Seasonality")
    month = decay_changes.assign(month=decay_changes.index.month)
    chart(style(px.box(month, x="month", y="delta_km", points=False, color_discrete_sequence=[ORBIT]),
                "Daily altitude change by calendar month (days without a reboost)", "Δ altitude (km/day)", "Month"))
    period = st.radio("Decomposition period", [365, 182], horizontal=True,
                      format_func=lambda p: f"{p} days ({'annual' if p == 365 else 'semi-annual'})")
    rate_series = decay_changes["delta_km"].resample("D").mean()
    try:
        dec = classical_decomposition(interpolate_for_analysis(rate_series), period)
    except ValueError as exc:
        st.warning(f"Decomposition skipped: {exc}")
    else:
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                            subplot_titles=["Observed (daily decay)", "Trend", "Seasonal", "Residual"])
        for i, col in enumerate(["observed", "trend", "seasonal", "residual"], 1):
            fig.add_trace(go.Scatter(x=dec.index, y=dec[col], line=dict(color=ORBIT, width=1), showlegend=False), i, 1)
        fig = style(fig, f"Additive decomposition of the daily decay rate (period {period} days)", None)
        fig.update_layout(height=720)
        fig.update_annotations(font=dict(color=MUTED, size=12))
        chart(fig)
        st.caption(f"Reboost days and gaps ({int(rate_series.isna().sum())} days) were linearly interpolated for "
                   "this plot only, because decomposition needs a gap-free series.")
    with st.expander("Year-by-year summary"):
        st.dataframe(yearly_summary(daily, events, decay_changes))
    d = st.columns([1, 1, 2])
    d[0].download_button("Download original file", content, file_name=name)
    d[1].download_button("Download cleaned daily CSV", csv_bytes(daily, True), "iss_daily_altitude_clean.csv", "text/csv")


def weekly_eda() -> None:
    weekly = weekly_data()
    y = weekly["altitude_km"]
    dy = y.diff().dropna()
    an = anomalies(weekly)
    ss = seasonal_strength(y)
    readouts([("Weekly points", len(weekly), "", f"{int((~weekly['observed']).sum())} empty weeks interpolated", "orbit"),
              ("Unusual weeks", len(an), "", f"{int((an['change_km'] > 0).sum())} rises, {int((an['change_km'] < 0).sum())} drops", "burn"),
              ("Seasonal strength", f"{ss['seasonal']:.2f}", "", "0 = none, 1 = all; 52-week period", ""),
              ("Trend strength", f"{ss['trend']:.2f}", "", "share of variation in the trend", "fit")])
    fig = go.Figure(go.Scatter(x=y.index, y=y, name="Weekly mean altitude", line=dict(color=ORBIT, width=1.4)))
    fig.add_trace(go.Scatter(x=an.index, y=y.reindex(an.index), mode="markers", name="Unusual week (|robust z| > 3.5)",
                             marker=dict(color=BURN, size=8), customdata=an["change_km"],
                             hovertemplate="%{x|%d %b %Y}<br>change %{customdata:+.2f} km<extra></extra>"))
    chart(style(fig, "Weekly mean altitude with unusual weeks", "Altitude (km)"))
    callout("What the weekly series shows",
            f"A **sawtooth on a slow trend**: trend strength {ss['trend']:.2f} against seasonal strength "
            f"{ss['seasonal']:.2f}. The {int((an['change_km'] > 0).sum())} large rises are reboost burns, genuine "
            "events rather than errors, so they are **kept and flagged, never removed**.")
    c1, c2 = st.columns(2, gap="medium")
    chart(style(go.Figure(go.Histogram(x=dy, xbins=dict(size=0.25), marker_color=ORBIT)),
                "Distribution of the weekly change", "Weeks", "Weekly change (km)"), c1)
    mon = dy.groupby(dy.index.month).mean()
    chart(style(go.Figure(go.Bar(x=[pd.Timestamp(2000, m, 1).strftime("%b") for m in mon.index], y=mon,
                                 marker_color=ORBIT)), "Mean weekly change by calendar month", "km/week", "Month"), c2)
    if "f107_sfu" in weekly:
        chart(style(go.Figure(go.Scatter(x=weekly.index, y=weekly["f107_sfu"], line=dict(color=BURN, width=1.2),
                                         name="F10.7")),
                    "Weekly mean F10.7 solar flux, the drag driver (an input to ARIMAX, SARIMAX and VARIMA)", "sfu"))
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("**Descriptive statistics**")
        e = eda_summary(weekly)
        e.columns = ["Series", "n", "Mean", "Std", "Min", "Median", "Max", "Skew", "Excess kurtosis"]
        table(e, {"n": "d"})
    with c2:
        st.markdown("**Unusual weeks** (robust z = (Δ − median) / (1.4826·MAD))")
        u = an.reset_index().rename(columns={an.index.name or "index": "Week", "change_km": "Change (km)",
                                             "robust_z": "Robust z", "kind": "Kind"})
        u["Week"] = pd.to_datetime(u["Week"]).dt.strftime("%d %b %Y")
        st.dataframe(u.round(2), hide_index=True, height=260)


# ------------------------------------------------------------ reboosts and decay ----
def reboost_decay_page() -> None:
    header("Reboosts and decay",
           "The two halves of the sawtooth: the burns that raise the station, and the steady drag that lowers it "
           "in between.")
    t1, t2 = st.tabs(["Reboosts", "Decay between burns"])
    with t1:
        reboosts_tab()
    with t2:
        decay_tab()


def reboosts_tab() -> None:
    st.markdown(f"A day counts as a candidate reboost when its mean altitude is more than **{threshold} km** above "
                f"the previous observed day. Rises within {separation} days merge into one event.")
    readouts([("Candidate reboosts", len(events), "", "threshold rule", "burn"),
              ("Median jump", fmt(events["jump_km"].median() if len(events) else np.nan), "km", "", ""),
              ("Median gap", fmt(np.median(iv_days) if len(iv_days) else np.nan, ".0f"), "days", "between events", ""),
              ("Smallest event kept", f"{min_jump:.1f}", "km", "minimum event size", "")])
    chart(altitude_figure("Candidate reboosts on the altitude series"))
    chart(sawtooth_3d(alt, events))
    st.caption("Each ribbon is one calendar year, coloured from low (violet) to high (ice blue) altitude; orange "
               "diamonds are candidate reboosts. Drag to rotate, scroll to zoom, double-click to reset.")
    st.dataframe(events, hide_index=True, height=300)
    st.caption("Score = jump divided by the day-to-day noise (1.4826 × median absolute deviation). These are "
               "candidates, not confirmed engine burns.")
    st.download_button("Download candidate events CSV", csv_bytes(events), "candidate_reboosts.csv", "text/csv")

    st.subheader("Second opinion: change-point detection")
    try:
        cp = cached_changepoints(daily, min_jump if min_jump > 0 else threshold, separation)
    except ChangePointUnavailable as exc:
        st.info(str(exc))
    else:
        cmp = compare_event_sets(events, cp, separation)
        readouts([("Change-point events", len(cp), "", "PELT", ""), ("Found by both", cmp["both"], "", "", "fit"),
                  ("Threshold only", cmp["threshold_only"], "", "", ""),
                  ("Change-point only", cmp["changepoint_only"], "", "", "")])
        st.caption("PELT (L2 cost, BIC-style penalty) splits the daily-change series where its mean shifts; "
                   "segments with a net rise become candidates. Agreement raises confidence but is not ground truth.")
        with st.expander("Change-point events"):
            st.dataframe(cp, hide_index=True)

    st.subheader("What can go wrong")
    st.markdown(
        "- **False positive:** a rise caused by a bad element set, a change of data source, or a gap that hides "
        "several days. A higher threshold reduces these.\n"
        "- **False negative:** a small burn (for example part of a debris-avoidance maneuver) below the threshold, or "
        "a burn during a data gap. A lower threshold catches more, at the cost of more false positives.\n"
        "- Precision and recall are not reported: they need verified maneuver dates, and none are used here.")


def decay_tab() -> None:
    st.markdown(f"A straight line through each stretch between reboosts. Decay = −slope (km/day) × {DAYS_PER_MONTH} "
                "days. Only intervals of at least 14 days with R² ≥ 0.5 enter the statistics.")
    readouts([
        ("Reliable intervals", f"{dsum['reliable_intervals']} / {dsum['intervals_fitted']}", "", "≥ 14 days, R² ≥ 0.5", "fit"),
        ("Median decay", fmt(dsum["median_km_per_month"]), "km/month", "", "orbit"),
        ("Mean ± std", f"{fmt(dsum['mean_km_per_month'])} ± {fmt(dsum['std_km_per_month'])}", "km/month", "", ""),
        ("Against the reference", fmt(dsum["median_minus_reference"], "+.2f"), "km/month", "reference 2 km/month", ""),
    ])
    if dsum["reliable_intervals"] == 0:
        st.warning("No reliable interval: too few events, or intervals too short or noisy. Try another threshold "
                   "or a longer period.")
    fig = go.Figure(go.Scatter(x=alt.index, y=alt, name="Daily mean altitude", line=dict(color=SAND, width=1)))
    for ok, color, label in ((True, FIT, "Decay fit (reliable)"), (False, ALERT, "Decay fit (flagged)")):
        sub = intervals[(intervals["flag"] == "ok") == ok]
        xs, ys = [], []
        for _, r in sub.iterrows():
            xs += [r["interval_start"], r["interval_end"], None]
            ys += [r["intercept_km"], r["intercept_km"] + r["slope_km_per_day"] * (r["duration_days"] - 1), None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label, line=dict(color=color, width=2.5)))
    chart(style(fig, "Altitude with a regression line for each interval", "Altitude (km)"))

    c1, c2 = st.columns([2, 1], gap="large")
    ok_rates = intervals.loc[intervals["flag"] == "ok", "decay_km_per_month"]
    fig = px.histogram(x=ok_rates, nbins=30, color_discrete_sequence=[ORBIT])
    fig.add_vline(x=REFERENCE_KM_PER_MONTH, line_dash="dot", line_color=BURN, annotation_text="2 km/month reference")
    chart(style(fig, "Decay rates of the reliable intervals", "Intervals", "Decay (km/month)"), c1)
    med_day = decay_changes["delta_km"].median()
    with c2:
        callout("Cross-check",
                f"The median daily change on days without a reboost is {med_day:.4f} km/day, about "
                f"**{-med_day * DAYS_PER_MONTH:.2f} km/month**. The 2 km/month figure is a reference, not a constant: "
                "drag rises with solar activity, and the station's attitude and configuration also matter.")
    with st.expander("All decay intervals"):
        st.dataframe(intervals, hide_index=True)
        st.caption("Short or noisy intervals give unreliable slopes; they stay in the table, flagged.")
    st.download_button("Download decay intervals CSV", csv_bytes(intervals), "decay_intervals.csv", "text/csv")


# ---------------------------------------------------------- preprocessing and stationarity ----
def stationarity_page() -> None:
    header("Preprocessing and stationarity",
           "Turning the daily record into a model-ready weekly series, testing whether it is stationary, and "
           "choosing model orders from the evidence.")
    weekly = model_weekly()
    y = weekly["altitude_km"]
    dy = y.diff().dropna()
    f107 = weekly["f107_sfu"] if "f107_sfu" in weekly else None
    t1, t2, t3 = st.tabs(["Preparing the series", "Stationarity tests", "Assumptions and parameters"])

    with t1:
        tr, te = train_test(weekly)
        steps([("Clean", "Range check 300–500 km, duplicate epochs dropped"),
               ("Daily", "UTC daily mean; empty days stay empty"),
               ("Weekly", f"Sunday-ending weekly mean: {len(weekly)} weeks"),
               ("Fill", f"{int((~weekly['observed']).sum())} empty weeks time-interpolated, never scored"),
               ("Align", "Weekly mean F10.7 on the same index" if f107 is not None else "F10.7 not found"),
               ("Split", f"Train {len(tr)} weeks, test the last {len(te)}")])
        st.markdown(
            "- **Why weekly?** Daily means still carry TLE noise and burns that straddle two days; a weekly mean keeps "
            "every reboost visible while giving a 52-week season a whole number of steps.\n"
            f"- **Split:** train {tr.index[0]:%d %b %Y} to {tr.index[-1]:%d %b %Y}, test {te.index[0]:%d %b %Y} to "
            f"{te.index[-1]:%d %b %Y}. Chronological, never shuffled; the test year is never seen during fitting.\n"
            "- **No scaling.** Differencing happens inside each model and forecasts are integrated back to km, so "
            "every error is in kilometres.")
        snap = weekly.head(8).round(3).reset_index()
        snap.columns = ["Week ending", "Altitude (km)", "Observed", *(["F10.7 (sfu)"] if f107 is not None else [])]
        snap["Week ending"] = pd.to_datetime(snap["Week ending"]).dt.strftime("%d %b %Y")
        table(snap, caption="The first weeks of the model-ready series (Observed = False marks an interpolated week).")
        st.download_button("Download weekly series CSV", csv_bytes(weekly, True), "weekly_series.csv", "text/csv")

    with t2:
        stt = [cached_weekly_stationarity(y, SEASON).assign(variable="Altitude")]
        if f107 is not None:
            stt.append(cached_weekly_stationarity(f107, None).assign(variable="F10.7"))
        stt = pd.concat(stt)
        lvl = stt[(stt["variable"] == "Altitude") & (stt["series"] == "level")].iloc[0]
        d1 = stt[(stt["variable"] == "Altitude") & (stt["series"] == "first difference")].iloc[0]
        callout("Decision",
                f"Level: ADF p = {lvl['ADF_p']:.3f}, KPSS p = {lvl['KPSS_p']:.3f}, so **{lvl['verdict']}**. "
                f"First difference: ADF p = {d1['ADF_p']:.3f}, KPSS p = {d1['KPSS_p']:.3f}, so **{d1['verdict']}**. "
                "The models therefore use **d = 1**; the differenced series needs no seasonal difference, so **D = 0**.",
                "fit")
        show = stt[["variable", "series", "n", "ADF_stat", "ADF_p", "KPSS_stat", "KPSS_p", "verdict"]]
        show.columns = ["Variable", "Series", "n", "ADF statistic", "ADF p", "KPSS statistic", "KPSS p", "Verdict"]
        table(show, {"n": "d", "ADF statistic": ".2f", "ADF p": fmt_p, "KPSS statistic": ".3f", "KPSS p": ".3f"},
              caption="ADF: H₀ unit root (p < 0.05 → stationary). KPSS: H₀ stationary (p > 0.05 → stationary). "
                      "KPSS p-values are capped at its table limits, 0.01 and 0.10.")
        corr = acf_pacf(y, nlags=60)
        fig = make_subplots(rows=1, cols=2, subplot_titles=["ACF of weekly change", "PACF of weekly change"])
        bound = 1.96 / np.sqrt(len(dy))
        for i, col in enumerate(["acf", "pacf"], 1):
            fig.add_trace(go.Bar(x=corr["lag"], y=corr[col], marker_color=ORBIT, showlegend=False), 1, i)
            for b in (bound, -bound):
                fig.add_hline(y=b, line_dash="dot", line_color=BURN, row=1, col=i)
        fig.update_annotations(font=dict(color=MUTED, size=12))
        chart(style(fig, "Autocorrelation of the weekly change (dotted: ±1.96/√n)", None, "Lag (weeks)"))
        st.caption("Significant spikes at the first few lags motivate low-order AR and MA terms; no large spike at lag "
                   "52 confirms the weak yearly season.")

    with t3:
        st.markdown("**Assumption tests on the weekly change**")
        at = assumption_tests(weekly)
        at.columns = ["Assumption", "Test", "Statistic", "p-value", "Conclusion"]
        table(at, {"Statistic": ".2f", "p-value": fmt_p})
        st.markdown("**Each model's assumptions, how its parameters are chosen, and why it fits this problem**")
        params = pd.DataFrame([
            ["AR(p)", "Weekly change", "Stationary; linear in past values", "p = 1…8 by AIC", "This week's decay resembles last week's"],
            ["MA(q)", "Weekly change", "Stationary; shocks last q weeks", "q = 1…8 by AIC", "A burn's effect fades over a few weeks"],
            ["ARMA(p,q)", "Weekly change", "Both of the above", "p, q = 1…4 by AIC", "Combines persistence and shocks"],
            ["ARIMA(p,1,q)", "Level", "One unit root, no drift", "p, q = 0…4 by AIC", "The level is non-stationary (ADF/KPSS)"],
            ["SARIMA", "Level", "Pattern repeats every 52 weeks", "(P,0,Q)52 by AIC", "Tests whether drag has a yearly rhythm"],
            ["Holt-Winters", "Level", "Level + damped trend + season", "α, β, γ, φ by MLE", "A smooth-trend benchmark"],
            ["ARIMAX", "Level + F10.7", "Linear effect of a known input", "ARIMA order + β", "Solar flux heats the air and raises drag"],
            ["SARIMAX", "Level + F10.7", "SARIMA plus the input", "SARIMA order + β", "Season and solar driver together"],
            ["VARIMA", "Δ altitude, Δ F10.7", "Both I(1); joint dynamics", "(p,q) grid by AIC", "Altitude and flux inform each other"],
            ["Prophet", "Level", "Piecewise trend + Fourier season", "Changepoint prior 0.05", "Trend breaks such as the 2019 raise"],
            ["AutoTS", "Level", "None fixed", "Genetic search, 2 validations", "An automatic, unbiased model choice"],
        ], columns=["Model", "Fitted on", "Key assumption", "Parameters chosen by", "Why it suits the ISS"])
        table(params, numeric=set(), caption="AIC = 2k − 2 ln L rewards fit and penalises extra parameters.")


# ---------------------------------------------------------------- models ----
def models_page() -> None:
    header("Forecast models",
           "Eleven models and four baselines, each trained on the training weeks and scored on the same 52 weeks it "
           "never saw.")
    bundle, preds, tbl = model_results()
    info, y = bundle["info"], bundle["weekly"]["altitude_km"]
    rmse = tbl.set_index("model")["RMSE_km"]
    classical = tbl[tbl["family"].isin(CLASSICAL)]
    best = classical.iloc[0]
    readouts([("Test year", f"{info['test_start']:%d %b %Y}", "", f"to {info['test_end']:%d %b %Y}, 52 weeks", ""),
              ("Best classical model", best["model"], "", f"RMSE {best['RMSE_km']:.3f} km", "fit"),
              ("Skill vs persistence", f"{1 - best['RMSE_km'] / rmse['Persistence']:+.0%}", "",
               "1 − RMSE / RMSE(persistence)", "orbit"),
              ("Best overall", tbl.iloc[0]["model"], "", f"RMSE {tbl.iloc[0]['RMSE_km']:.3f} km", "burn")])
    t1, t2, t3, t4, t5 = st.tabs(["Comparison", "Forecasts", "Residuals", "Prophet", "AutoTS"])

    with t1:
        metric_table(tbl)
        metric = st.segmented_control("Metric", ["RMSE_km", "MAE_km", "MAPE_pct"], default="RMSE_km",
                                      format_func=lambda m: m.split("_")[0]) or "RMSE_km"
        bars = tbl[tbl["family"] != "Counterfactual"].sort_values(metric, ascending=False)
        colors = [FIT if f in CLASSICAL else LILAC if f in LIBRARY else SAND for f in bars["family"]]
        unit = "%" if metric == "MAPE_pct" else "km"
        rb = go.Figure(go.Bar(x=bars[metric], y=bars["model"], orientation="h", marker_color=colors,
                              text=bars[metric].round(3), textposition="outside"))
        rb.add_vline(x=float(bars.set_index("model").loc["Persistence", metric]), line_dash="dot", line_color=BURN,
                     annotation_text="persistence")
        rb = style(rb, f"Test {metric.split('_')[0]} by model ({unit}, lower is better)", None,
                   f"{metric.split('_')[0]} ({unit})")
        rb.update_layout(height=520)
        chart(rb)
        st.caption("Green: classical models · violet: Prophet and AutoTS · grey: baselines. The 'decay only' "
                   "counterfactual (no reboosts) is in the table but left out of the chart.")
        hyb = rmse.get("Hybrid model", np.nan)
        jump = info.get("hybrid", {}).get("mean_jump_km", np.nan)
        callout("Reading the comparison",
                f"The best classical model, **{best['model']}**, misses the test year by {best['RMSE_km']:.2f} km RMSE, "
                f"against {rmse['Persistence']:.2f} km for simply holding the last value and {fmt(hyb)} km for the "
                f"hybrid decay-plus-reboost model. Reboosts are **decisions by flight controllers** (mean jump "
                f"{fmt(jump)} km), so a model that sees only past altitude treats them as random shocks and smooths the "
                f"sawtooth into a line: its error cannot drop below about half a jump ({fmt(jump / 2)} km). SARIMA vs "
                f"ARIMA ({fmt(rmse.get('SARIMA'))} vs {fmt(rmse.get('ARIMA'))} km) shows how little the weak yearly "
                "season adds"
                + (f"; ARIMAX estimates **{info['arimax_beta']:+.4f} km per sfu** of F10.7 (p = "
                   f"{info['arimax_beta_p']:.2f})." if "arimax_beta" in info else "."), "fit")
        for k, v in info["notes"].items():
            st.caption(f"{k}: {v}")
        with st.expander("Selected orders and AIC tables"):
            cols = st.columns(3)
            for i, (k, v) in enumerate((k, v) for k, v in info.items() if k.endswith("_aic_table")):
                with cols[i % 3]:
                    st.markdown(f"**{k.removesuffix('_aic_table')}**")
                    st.dataframe(v.assign(order=v["order"].astype(str)).round(2), hide_index=True, height=210)
            if "holt_winters_params" in info:
                st.markdown(f"**Holt-Winters parameters:** {info['holt_winters_params']}")
        d = st.columns([1, 1, 2])
        d[0].download_button("Download comparison CSV", csv_bytes(tbl), "model_comparison.csv", "text/csv")
        d[1].download_button("Download test predictions CSV", csv_bytes(preds, True), "test_predictions.csv", "text/csv")

    with t2:
        models = [m for m in tbl["model"] if m in preds]
        default = [m for m in ["VARIMA", "Holt-Winters", "ARIMA", "SARIMA", "Prophet", "Hybrid model", "Persistence"]
                   if m in models]
        shown = st.multiselect("Models to plot", models, default=default)
        hist = y[y.index > preds.index[0] - pd.Timedelta(weeks=52)]
        fig = go.Figure(go.Scatter(x=hist.index, y=hist, name="Observed", line=dict(color=TEXT, width=1.6)))
        palette = [ORBIT, BURN, FIT, LILAC, ALERT, SAND, "#2B9BB0"]
        for i, m in enumerate(shown):
            fig.add_trace(go.Scatter(x=preds.index, y=preds[m], name=m,
                                     line=dict(color=palette[i % len(palette)], width=1.8, dash="dash")))
        fig.add_vline(x=preds.index[0], line_dash="dot", line_color=MUTED, annotation_text="forecast origin")
        fig = style(fig, "Actual and forecast altitude in the test year", "Altitude (km)")
        fig.update_layout(height=480)
        chart(fig)
        st.markdown("**Every model at a glance**")
        grid = models[:12]
        rows = int(np.ceil(len(grid) / 3))
        fig = make_subplots(rows=rows, cols=3, shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.08,
                            subplot_titles=[f"{m} · {rmse[m]:.2f} km" for m in grid])
        fam = tbl.set_index("model")["family"]
        for i, m in enumerate(grid):
            r, c = i // 3 + 1, i % 3 + 1
            color = FIT if fam[m] in CLASSICAL else LILAC if fam[m] in LIBRARY else SAND
            fig.add_trace(go.Scatter(x=preds.index, y=preds["actual"], line=dict(color=TEXT, width=1), showlegend=False), r, c)
            fig.add_trace(go.Scatter(x=preds.index, y=preds[m], line=dict(color=color, width=1.8, dash="dash"),
                                     showlegend=False), r, c)
        fig = style(fig, "Test year: actual (dark) and forecast (dashed), RMSE in each title", None, "")
        fig.update_layout(height=240 * rows)
        fig.update_annotations(font=dict(color=MUTED, size=12))
        chart(fig)

    with t3:
        res = info.get("residuals", {})
        if not res:
            st.info("No residuals stored with these results.")
        else:
            rt = residual_table(res)
            bad = rt.loc[rt["LjungBox_p"] <= 0.05, "model"].tolist()
            callout("Do the models leave white noise?",
                    f"**{len(rt) - len(bad)} of {len(rt)}** fitted models leave residuals with no remaining "
                    "autocorrelation (Ljung-Box p > 0.05), so the AIC-selected orders are adequate"
                    + (f"; **{', '.join(bad)}** does not." if bad else ".")
                    + " No model has normal residuals: the heavy right tail is the reboost weeks.", "fit")
            show = rt.copy()
            show.columns = ["Model", "n", "Mean (km)", "Std (km)", "Ljung-Box p", "Jarque-Bera p", "Verdict"]
            table(show, {"n": "d", "Mean (km)": ".3f", "Std (km)": ".3f", "Ljung-Box p": fmt_p, "Jarque-Bera p": fmt_p})
            pick = st.selectbox("Model", list(res), index=list(res).index(best["model"]) if best["model"] in res else 0)
            r = res[pick]
            from statsmodels.tsa.stattools import acf
            ra = acf(r, nlags=30)[1:]
            fig = make_subplots(rows=1, cols=3, subplot_titles=["Residuals over time", "Residual ACF", "Distribution"])
            fig.add_trace(go.Scatter(x=r.index, y=r, line=dict(color=ORBIT, width=1), showlegend=False), 1, 1)
            fig.add_trace(go.Bar(x=np.arange(1, 31), y=ra, marker_color=ORBIT, showlegend=False), 1, 2)
            for b in (1.96 / np.sqrt(len(r)), -1.96 / np.sqrt(len(r))):
                fig.add_hline(y=b, line_dash="dot", line_color=BURN, row=1, col=2)
            fig.add_trace(go.Histogram(x=r, nbinsx=40, marker_color=ORBIT, showlegend=False), 1, 3)
            fig.update_annotations(font=dict(color=MUTED, size=12))
            chart(style(fig, f"{pick}: in-sample residuals", None, ""))

    with t4:
        prophet_tab(bundle, preds, tbl, y)
    with t5:
        autots_tab(bundle, preds, tbl)


def future_page() -> None:
    header("Future forecast",
           "The models refitted on every week up to the latest data and projected forward: the altitude expected in "
           "the coming weeks, with 95 % intervals.")
    bundle, _, tbl = model_results()
    weekly, info = bundle["weekly"], bundle["info"]
    y = weekly["altitude_km"]
    rmse = tbl.set_index("model")["RMSE_km"].copy()
    c = st.columns([2, 1])
    choices = [m for m in FUTURE_MODELS if m in rmse.index]
    XGB = "XGBoost (tuned)"
    m3b = load_m3(M3_FILE.stat().st_mtime) if M3_FILE.exists() else None
    xgb_cfg = None
    if m3b is not None and HAS_XGBOOST and "XGBoost" in m3b["m3"].get("tuning", {}):
        grid = m3b["m3"]["tuning"]["XGBoost"]
        xgb_cfg = grid.loc[grid["selected"], "config"].iloc[0]
        rmse[XGB] = float(m3b["table"].set_index("model").loc["XGBoost", "RMSE_km"])
        xgb_err = tuple((m3b["preds"]["XGBoost"] - m3b["preds"]["actual"]).to_numpy())
        choices = [XGB] + choices
    best = min((m for m in choices if m != "Holt-Winters"), key=lambda m: rmse[m])  # open on a model with an interval
    model = c[0].segmented_control("Model", choices, default=best) or best
    weeks = c[1].slider("Weeks ahead", 4, 52, 26, 2)
    orders = {k: info[k] for k in ("AR_order", "MA_order", "ARMA_order", "ARIMA_order", "SARIMA_seasonal_order")
              if k in info}
    if model == XGB:
        fc = cached_xgb_future(weekly, xgb_cfg, weeks, xgb_err)
    else:
        fc = cached_future(weekly, orders, model, weeks)

    hybrid = None
    if len(iv_days) >= 2:  # Milestone 1 hybrid: decay + Monte Carlo reboosts, as weekly means over the same weeks
        days = (fc.index[-1] - alt.index[-1]).days
        paths = hybrid_paths(alt.iloc[-1], rate, iv_days, events["jump_km"].to_numpy(), forecast["elapsed_days"], days)
        dates = pd.date_range(alt.index[-1] + pd.Timedelta(days=1), periods=days, freq="D")
        hybrid = pd.Series(paths.mean(axis=0), dates).resample("W").mean().reindex(fc.index)

    in4 = fc["mean"].iloc[min(3, len(fc) - 1)]
    readouts([("Forecast origin", f"{y.index[-1]:%d %b %Y}", "", f"last week: {y.iloc[-1]:.2f} km", ""),
              ("In 4 weeks", f"{in4:.2f}", "km", f"{model}, {in4 - y.iloc[-1]:+.2f} km", "orbit"),
              (f"In {weeks} weeks", f"{fc['mean'].iloc[-1]:.2f}", "km",
               "no interval" if fc["upper"].isna().all() else
               f"95 % {fc['lower'].iloc[-1]:.1f} to {fc['upper'].iloc[-1]:.1f} km", "fit"),
              ("Test-year RMSE", f"{rmse[model]:.2f}", "km", "how far off it was on the held-out year", "burn")])

    hist = y[y.index > y.index[-1] - pd.Timedelta(weeks=104)]
    fig = go.Figure(go.Scatter(x=hist.index, y=hist, name="Observed (weekly mean)", line=dict(color=TEXT, width=1.6)))
    if fc["upper"].notna().any():
        fig.add_trace(go.Scatter(x=fc.index, y=fc["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc["lower"], fill="tonexty", fillcolor=ORBIT_BAND, line=dict(width=0),
                                 name="≈95 % band (test-year errors)" if model == XGB else "95 % interval"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["mean"], name=f"{model} forecast", line=dict(color=ORBIT, width=2.2, dash="dash")))
    if hybrid is not None:
        fig.add_trace(go.Scatter(x=fc.index, y=hybrid, name="Hybrid model (expected path)",
                                 line=dict(color=BURN, width=1.8, dash="dot")))
    fig.add_vline(x=y.index[-1], line_dash="dot", line_color=MUTED, annotation_text="forecast origin")
    fig = style(fig, f"Forecast of ISS altitude for the next {weeks} weeks", "Altitude (km)")
    fig.update_layout(height=500)
    chart(fig)

    callout("How this differs from the Models page",
            "On **Models**, each model is trained up to Oct 2025 and scored on a year it never saw: that is the "
            "**validation**. Here the same model, with the same orders, is **refitted on all the data** and forecasts "
            "weeks that have not happened yet. The interval widens with the horizon because every step adds "
            "uncertainty. A model that sees only past altitude cannot know when flight controllers will fire the "
            "next reboost, so it forecasts a smooth line through the sawtooth; the hybrid model adds expected "
            "reboosts from the past gaps and jumps.", "orbit")
    if model == XGB:
        st.caption(f"Tuned XGBoost ({xgb_cfg}) refitted on every week and forecast recursively. XGBoost has no "
                   "built-in interval: the band is ±1.96 × its own test-year RMSE up to each horizon, an empirical "
                   "approximation.")
    if model == "Holt-Winters":
        st.caption("Holt-Winters gives point forecasts only: statsmodels has no closed-form interval for it.")
    st.caption("ARIMAX, SARIMAX and VARIMA are left out here: forecasting ahead with them needs future F10.7 values, "
               "which would themselves have to be forecast.")

    out = fc.rename(columns={"mean": f"{model}_km", "lower": "lower_95_km", "upper": "upper_95_km"})
    if hybrid is not None:
        out["hybrid_km"] = hybrid
    out.index.name = "week_ending"
    with st.expander("Forecast values, week by week"):
        st.dataframe(out.round(3), height=320)
    st.download_button("Download future forecast CSV", csv_bytes(out, True), f"future_forecast_{model}.csv", "text/csv")


def prophet_tab(bundle: dict, preds: pd.DataFrame, tbl: pd.DataFrame, y: pd.Series) -> None:
    if bundle["prophet"] is None:
        st.info(f"Prophet {INSTALL_HINT}")
        return
    fc, pinfo = bundle["prophet"]
    rank = int(tbl.index[tbl["model"] == "Prophet"][0]) + 1
    r = tbl.set_index("model").loc["Prophet"]
    readouts([("Prophet RMSE", f"{r['RMSE_km']:.3f}", "km", f"rank {rank} of {len(tbl)}", "lilac"),
              ("MAE", f"{r['MAE_km']:.3f}", "km", "", ""), ("MAPE", f"{r['MAPE_pct']:.3f}", "%", "", ""),
              ("Trend changepoints", pinfo["n_changepoints"], "", "rate change ≥ 0.01", "burn")])
    fig = go.Figure(go.Scatter(x=y.index, y=y, name="Observed", line=dict(color=SAND, width=1.2)))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["yhat_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["yhat_lower"], fill="tonexty", fillcolor="rgba(110,86,207,0.14)",
                             line=dict(width=0), name="80 % interval"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["yhat"], name="Prophet forecast", line=dict(color=LILAC, width=2)))
    for cp in pinfo["changepoints"].index:
        fig.add_vline(x=cp, line_dash="dot", line_color=BURN, opacity=0.5)
    chart(style(fig, "Prophet: forecast for the test year, with significant trend changepoints (dotted)", "Altitude (km)"))
    cover = preds["actual"].between(preds["prophet_lower"], preds["prophet_upper"])[preds["actual"].notna()].mean()
    worse = r["RMSE_km"] > tbl.set_index("model").loc["Persistence", "RMSE_km"]
    start = fc["yhat"].iloc[0] - y[y.index < fc.index[0]].iloc[-1]
    bias = (preds["Prophet"] - preds["actual"]).mean()
    callout("How Prophet sees the ISS",
            "Prophet fits a **piecewise-linear trend** that bends at changepoints (the 2019 raise and the "
            "solar-maximum years) plus yearly Fourier seasonality. "
            + (f"Its fitted trend smooths through the latest reboost steps, so the forecast starts **{start:+.1f} km** "
               f"from the last observed week and stays offset (mean bias {bias:+.2f} km): **worse than persistence**, "
               "because it does not anchor to the current level. "
               if worse else "It tracks the slow drift but, like the classical models, cannot time a burn. ")
            + f"Its 80 % interval holds **{cover:.0%}** of the test weeks"
            + (", so it is over-confident here." if cover < 0.7 else "."), "alert" if worse else "lilac")
    st.caption("Settings: yearly seasonality on, weekly and daily off, changepoint_prior_scale 0.05, "
               "changepoint_range 0.9, 80 % interval; fitted on the training weeks only.")


def autots_tab(bundle: dict, preds: pd.DataFrame, tbl: pd.DataFrame) -> None:
    if not HAS_AUTOTS and bundle["autots"] is None:
        st.info(f"AutoTS {INSTALL_HINT}")
        return
    st.markdown("AutoTS runs a **genetic search** over model families and transforms on the same weekly training "
                "series, validating each candidate on 2 backward windows (forecast length 52, model list \"fast\", "
                "transformer list \"fast\", 5 generations, no ensemble, seed 42).")
    if bundle["autots"] is None:
        if st.button("Run the AutoTS search (several minutes)", type="primary"):
            weekly = bundle["weekly"]
            with st.spinner("AutoTS is searching…"):
                st.session_state["autots_result"] = cached_autots(weekly)
                st.session_state["autots_key"] = (weekly.index[0], weekly.index[-1])
            st.rerun()
        st.caption("Or run `python scripts/run_milestone2.py` once; the saved result then appears here instantly.")
        return
    _, board, ainfo = bundle["autots"]
    rank = int(tbl.index[tbl["model"] == "AutoTS best"][0]) + 1
    r = tbl.set_index("model").loc["AutoTS best"]
    readouts([("Best model found", ainfo["best_model"], "", f"transforms: {ainfo['transforms']}", "lilac"),
              ("Test RMSE", f"{r['RMSE_km']:.3f}", "km", f"rank {rank} of {len(tbl)}", ""),
              ("Configurations tried", ainfo["n_models"], "", "", "")])
    fig = go.Figure(go.Scatter(x=preds.index, y=preds["actual"], name="Actual", line=dict(color=TEXT, width=1.6)))
    fig.add_trace(go.Scatter(x=preds.index, y=preds["AutoTS best"], name=f"AutoTS: {ainfo['best_model']}",
                             line=dict(color=LILAC, width=2, dash="dash")))
    chart(style(fig, "AutoTS best model on the test year", "Altitude (km)"))
    bc = tbl[tbl["family"].isin(CLASSICAL)].iloc[0]
    callout("Does automatic selection beat hand-built models?",
            f"AutoTS chose **{ainfo['best_model']}** with test RMSE {r['RMSE_km']:.2f} km, against "
            f"{bc['RMSE_km']:.2f} km for the best hand-built classical model ({bc['model']}). Simple naive models rank "
            "high in its own validation too: no univariate method can time a planned burn.", "lilac")
    st.markdown("**Leaderboard:** the best configuration per model family on the validation windows (lower score is better)")
    lb = board.copy()
    lb.columns = [c.upper() if c in ("smape", "mae", "rmse") else c for c in lb.columns]
    table(lb, {"Runs": lambda v: str(int(v))})
    st.download_button("Download AutoTS leaderboard CSV", csv_bytes(board), "autots_leaderboard.csv", "text/csv")


# ---------------------------------------------------------------- next reboost ----
def forecast_page() -> None:
    header("When is the next reboost?",
           "From the gaps between past burns and the time already elapsed since the last one: the chance of a "
           "reboost in the coming weeks, and what the altitude would do.")
    if len(iv_days) < 2:
        st.warning("Not enough events for a forecast: at least 3 candidate reboosts are needed. Lower the threshold "
                   "or widen the analysis period.")
        return
    s = interval_stats(iv_days)
    h = st.segmented_control("Window", HORIZONS, default=14, format_func=lambda x: f"Within {x} days") or 14
    p = forecast.get(f"p_within_{h}d")
    readouts([(f"Chance within {h} days", "n/a" if p is None else f"{p:.0%}", "",
               "P(gap ≤ elapsed + h | gap > elapsed)", "burn"),
              ("Days since last reboost", forecast["elapsed_days"], "", f"{pd.Timestamp(forecast['last_event']):%d %b %Y}", ""),
              ("Median gap", f"{s['median_days']:.0f}", "days", f"{s['n_intervals']} past gaps", ""),
              ("Likely window", f"{forecast.get('window_start', 'n/a')}", "", f"to {forecast.get('window_end', 'n/a')}", "orbit")])
    if forecast["status"] != "ok":
        st.warning(f"Status: {forecast['status']}")
    st.caption(f"Based on {forecast['intervals_longer_than_elapsed']} past gaps longer than the time already elapsed. "
               "Assumes future gaps resemble past ones; real reboosts follow mission planning, vehicle traffic and "
               "debris avoidance. This is not an official NASA maneuver schedule.")
    fig = px.histogram(x=iv_days.to_numpy(), nbins=30, color_discrete_sequence=[ORBIT])
    fig.add_vline(x=forecast["elapsed_days"], line_dash="dot", line_color=BURN, annotation_text="elapsed now")
    chart(style(fig, "Days between consecutive candidate reboosts", "Count", "Gap (days)"))

    st.subheader("Hybrid altitude forecast")
    horizon = st.slider("Forecast horizon (days)", 30, 365, 90, 15)
    jumps = events["jump_km"].to_numpy()
    paths = hybrid_paths(alt.iloc[-1], rate, iv_days, jumps, forecast["elapsed_days"], horizon)
    future = pd.date_range(alt.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    no_reboost = alt.iloc[-1] - rate * np.arange(1, horizon + 1)
    scenario = hybrid_paths(alt.iloc[-1], rate, [s["median_days"]], [float(np.median(jumps))],
                            forecast["elapsed_days"], horizon, n_sims=1)[0]
    hyp_days = future[np.flatnonzero(np.diff(np.r_[alt.iloc[-1], scenario]) > 0)]  # days the scenario jumps
    recent = alt[alt.index > alt.index[-1] - pd.Timedelta(days=365)]
    fig = go.Figure(go.Scatter(x=recent.index, y=recent, name="Observed", line=dict(color=ORBIT, width=1.4)))
    ev_recent = events[events["end_date"] >= recent.index[0]]
    fig.add_trace(go.Scatter(x=ev_recent["end_date"], y=ev_recent["altitude_after_km"], mode="markers",
                             name="Candidate reboost", marker=dict(color=BURN, symbol="triangle-up", size=9)))
    p10, p90 = np.percentile(paths, [10, 90], axis=0)
    fig.add_trace(go.Scatter(x=future, y=p90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=future, y=p10, fill="tonexty", fillcolor=ORBIT_BAND, line=dict(width=0),
                             name="Hybrid 10–90 % band"))
    fig.add_trace(go.Scatter(x=future, y=paths.mean(axis=0), name="Hybrid expected path",
                             line=dict(color=ORBIT, dash="dash")))
    fig.add_trace(go.Scatter(x=future, y=no_reboost, name="No-reboost line (counterfactual)",
                             line=dict(color=ALERT, dash="dot")))
    fig.add_trace(go.Scatter(x=future, y=scenario, name="Hypothetical scenario", line=dict(color=BURN, width=1, dash="dashdot")))
    fig.add_trace(go.Scatter(x=hyp_days, y=scenario[np.searchsorted(future, hyp_days)], mode="markers",
                             name="Hypothetical reboost", marker=dict(color=BURN, symbol="star-open", size=11)))
    fig = style(fig, "Observed altitude, decay trend and hybrid forecast", "Altitude (km)")
    fig.update_layout(height=480)
    chart(fig)
    st.caption(f"Decay used: {rate:.4f} km/day ({rate * DAYS_PER_MONTH:.2f} km/month, the time-weighted mean of the "
               "reliable intervals). The no-reboost line is a counterfactual: it only shows how fast altitude would "
               "fall without maneuvers. The hypothetical scenario places reboosts at the median gap with the median "
               "jump; it is not a prediction of actual burns. The band comes from 500 Monte Carlo paths that resample "
               "past gaps and jumps.")
    fc_df = pd.DataFrame([(k, str(v)) for k, v in forecast.items()] + [("decay_km_per_day_used", f"{rate:.5f}")],
                         columns=["item", "value"])
    st.download_button("Download forecast summary CSV", csv_bytes(fc_df), "forecast_summary.csv", "text/csv")


# ---------------------------------------------------------------- solar ----
def solar_page() -> None:
    header("Solar activity",
           "Does the decay rate follow F10.7 solar radio flux, the standard proxy for how much the Sun heats and "
           "expands the upper atmosphere? Each reliable decay interval is paired with the mean flux over its days.")
    if is_simulated:
        st.warning("The altitude data is simulated, so any correlation with real solar flux is meaningless. "
                   "Use observed ISS data for this page.")
    choices = (["Measured F10.7 (LASP LISIRD / Penticton)"] if SOLAR_FILE.exists() else []) + ["Upload a solar CSV"]
    src = st.radio("Solar data", choices, horizontal=True, label_visibility="collapsed")
    solar_name = solar_bytes = None
    if src.startswith("Measured"):
        solar_name, solar_bytes = SOLAR_FILE.name, SOLAR_FILE.read_bytes()
    else:
        up = st.file_uploader("CSV with a date column and an F10.7 column (sfu)", type=["csv"])
        if up is not None:
            solar_name, solar_bytes = up.name, up.getvalue()
    if solar_bytes is None:
        st.info("Upload a CSV with columns like date and f107 (NOAA SWPC or LASP LISIRD), or run "
                "python scripts/download_data.py to save data/external/f107_daily.csv.")
        return
    try:
        f107 = load_solar(solar_name, solar_bytes)
    except DataFormatError as exc:
        st.error(str(exc))
        return
    merged = interval_solar(intervals[intervals["flag"] == "ok"], f107)
    merged = merged[merged["f107_days"] > 0]
    corr = correlation(merged["f107_mean_sfu"], merged["decay_km_per_month"])
    if corr is None:
        st.warning(f"Only {len(merged)} reliable intervals overlap the solar data; at least 5 are needed. "
                   "Check that the two files cover the same dates.")
        return
    rho = corr["spearman_rho"]
    strength = "strong" if abs(rho) >= 0.6 else "moderate" if abs(rho) >= 0.3 else "weak"
    readouts([("Spearman ρ", f"{rho:.2f}", "", p_text(corr['spearman_p']), "burn"),
              ("Pearson r", f"{corr['pearson_r']:.2f}", "", p_text(corr['pearson_p']), ""),
              ("Interval pairs", corr["n"], "", "reliable decay intervals", "")])
    callout("Reading it",
            f"A **{strength} association** (ρ = {rho:.2f}, n = {corr['n']}): intervals with more solar flux tend to "
            f"show {'higher' if rho > 0 else 'lower'} decay rates. This is correlation, not causation: drag also "
            "depends on the station's attitude, configuration and season, and each decay estimate carries fitting "
            "error.", "burn")
    c1, c2 = st.columns(2, gap="medium")
    fig = px.scatter(merged, x="f107_mean_sfu", y="decay_km_per_month", color_discrete_sequence=[ORBIT],
                     hover_data=["interval_start", "interval_end", "n_obs"])
    b, a = np.polyfit(merged["f107_mean_sfu"], merged["decay_km_per_month"], 1)
    xs = np.linspace(merged["f107_mean_sfu"].min(), merged["f107_mean_sfu"].max(), 2)
    fig.add_trace(go.Scatter(x=xs, y=a + b * xs, mode="lines", name="Least-squares line", line=dict(color=BURN)))
    chart(style(fig, "Decay rate against mean F10.7, per interval", "Decay (km/month)", "Mean F10.7 (sfu)"), c1)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    f_month = f107[f107.index >= alt.index[0]].resample("MS").mean()
    fig.add_trace(go.Scatter(x=f_month.index, y=f_month, name="F10.7 monthly mean (sfu)", line=dict(color=BURN)),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=merged["interval_start"], y=merged["decay_km_per_month"], mode="markers",
                             name="Interval decay rate", marker=dict(color=ORBIT, size=6)), secondary_y=False)
    fig.update_yaxes(title_text="Decay (km/month)", secondary_y=False)
    fig.update_yaxes(title_text="F10.7 (sfu)", secondary_y=True, showgrid=False)
    chart(style(fig, "Decay rate and solar flux over time", None), c2)
    chart(solar_3d(merged))
    st.download_button("Download decay and F10.7 CSV", csv_bytes(merged), "decay_vs_f107.csv", "text/csv")


# ---------------------------------------------------------------- findings ----
def findings_page() -> None:
    header("Findings", "What the analysis shows, what it cannot claim, and how each question was answered.")
    obs, tbl, info = [], None, {}
    md_models = ""
    if HAS_STATSMODELS:
        bundle, preds, tbl = model_results()
        info, weekly = bundle["info"], bundle["weekly"]
    else:
        st.info(f"Model results need statsmodels. {STATSMODELS_HINT}")
    if tbl is not None:
        rmse = tbl.set_index("model")["RMSE_km"]
        groups = (tbl.assign(group=np.where(tbl["family"].isin(CLASSICAL), "Best classical model",
                                            np.where(tbl["family"].isin(LIBRARY), "Best of Prophet and AutoTS",
                                                     "Best baseline")))
                  .groupby("group", sort=False).head(1))
        tone = {"Best classical model": "fit", "Best of Prophet and AutoTS": "lilac", "Best baseline": "burn"}
        readouts([(r.group, r.model, "", f"RMSE {r.RMSE_km:.3f} km", tone[r.group]) for r in groups.itertuples()]
                 + [("Decay between burns", fmt(dsum["median_km_per_month"]), "km/month", "median", "orbit")])

        ss = seasonal_strength(weekly["altitude_km"])
        bc = tbl[tbl["family"].isin(CLASSICAL)].iloc[0]
        beats = tbl[tbl["RMSE_km"] < rmse["Persistence"]]["model"].tolist()
        obs = [
            f"**Drag costs about {fmt(dsum['median_km_per_month'])} km a month.** Reboosts every "
            f"{fmt(np.median(iv_days) if len(iv_days) else np.nan, '.0f')} days (median) put it back, "
            f"{fmt(events['jump_km'].median())} km at a time.",
            f"**The series needs one difference.** ADF and KPSS reject stationarity of the level and accept it for the "
            f"weekly change, so every ARIMA-type model uses d = 1; ARIMA{info.get('ARIMA_order')} was chosen by AIC.",
            f"**Seasonality is weak, trend is strong** (strengths {ss['seasonal']:.2f} vs {ss['trend']:.2f}). The "
            f"52-week term changes ARIMA's error by only {abs(rmse.get('SARIMA', np.nan) - rmse.get('ARIMA', np.nan)):.2f} km"
            + (f", and Holt-Winters estimates γ = {info['holt_winters_params']['smoothing_seasonal']:.2f}, so its "
               f"{fmt(rmse.get('Holt-Winters'))} km comes from the damped level and trend, not the season."
               if "holt_winters_params" in info else "."),
            f"**{bc['model']} is the best classical model** at {bc['RMSE_km']:.2f} km RMSE. {len(beats)} of {len(tbl)} "
            f"approaches beat holding the last value ({rmse['Persistence']:.2f} km): {', '.join(beats) or 'none'}.",
            "**Reboosts dominate the error.** Burns are planned manoeuvres, not a statistical pattern in past "
            "altitude, so univariate models smooth them away; residual histograms show the reboost weeks as a heavy "
            "right tail.",
        ]
        if info.get("residuals"):
            rt = residual_table(info["residuals"])
            bad = rt.loc[rt["LjungBox_p"] <= 0.05, "model"].tolist()
            obs.append(f"**Residual checks:** {len(rt) - len(bad)} of {len(rt)} fitted models leave white-noise "
                       "residuals (Ljung-Box p > 0.05)"
                       + (f"; {', '.join(bad)} leaves autocorrelation, so it is under-fitted." if bad else "."))
        if "arimax_beta" in info:
            obs.append(f"**Solar flux drives decay, not the weekly level.** ARIMAX's F10.7 coefficient is "
                       f"{info['arimax_beta']:+.4f} km/sfu (p = {info['arimax_beta_p']:.2f}): reboosts are scheduled to "
                       "cancel the extra drag, so flux explains decay rates (Solar page) better than altitude itself.")
        if bundle["prophet"] is not None:
            cover = preds["actual"].between(preds["prophet_lower"], preds["prophet_upper"])[preds["actual"].notna()].mean()
            bias = (preds["Prophet"] - preds["actual"]).mean()
            obs.append(f"**Prophet** (RMSE {rmse['Prophet']:.2f} km) "
                       + (f"is worse than persistence: its smooth trend sits below the latest reboost steps, so the "
                          f"forecast year is offset (mean bias {bias:+.2f} km)"
                          if rmse["Prophet"] > rmse["Persistence"] else "tracks the slow drift")
                       + f". Its 80 % interval holds only {cover:.0%} of the test weeks.")
        if bundle["autots"] is not None:
            obs.append(f"**AutoTS** picked {bundle['autots'][2]['best_model']} (RMSE {rmse['AutoTS best']:.2f} km), an "
                       "independent check on the hand-built ranking.")
        obs.append(f"**The hybrid model** (decay line + Monte Carlo reboosts, RMSE {fmt(rmse.get('Hybrid model'))} km) "
                   "is the only approach that models the sawtooth itself, and it forecasts best.")
        md_models = ("| Model | Type | RMSE (km) | MAE (km) | MAPE (%) |\n|---|---|---|---|---|\n"
                     + "\n".join(f"| {r.model} | {r.family} | {r.RMSE_km:.3f} | {r.MAE_km:.3f} | {r.MAPE_pct:.3f} |"
                                 for r in tbl.itertuples()) + "\n")

    st.subheader("Key findings")
    findings(obs or [f"**Drag costs about {fmt(dsum['median_km_per_month'])} km a month** between reboosts."])
    callout("Conclusion",
            "Classical models describe the slow decay and its trend well and give a sound statistical baseline, but "
            "the ISS altitude is driven by **planned reboosts**. Short-horizon altitude forecasts are best served by "
            "combining a decay model with an event model. Milestone 3 tested LSTM, GRU, PatchTST, XGBoost, tuned "
            "Prophet, AR-GARCH and VAR on the same split: see **Advanced models** and **Insights**.", "fit")
    if tbl is not None:
        fig = go.Figure()
        shown = tbl[tbl["family"] != "Counterfactual"]
        for g, color, members in (("Classical", FIT, CLASSICAL), ("Prophet / AutoTS", LILAC, LIBRARY),
                                  ("Baselines", SAND, {"Baseline"})):
            sub = shown[shown["family"].isin(members)]
            fig.add_trace(go.Bar(x=sub["model"], y=sub["RMSE_km"], name=g, marker_color=color))
        fig.add_hline(y=rmse["Persistence"], line_dash="dot", line_color=BURN, annotation_text="persistence")
        chart(style(fig, "Test RMSE of every approach (km, lower is better)", "RMSE (km)", ""))

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Limitations")
        st.markdown(
            "- Altitude comes from TLE mean motion: `a = (μ/n²)^(1/3)`, `h = a − 6378.137 km`. It ignores SGP4 "
            "corrections: fine for changes, but the absolute level can be off by a few km.\n"
            "- Daily means spread a burn over 1–2 days; bad element sets can mimic jumps. Detections are candidates.\n"
            "- Decay depends on solar activity, attitude and configuration, so ~2 km/month is only a reference.\n"
            "- ARIMAX and SARIMAX use the observed F10.7 of the test year, a best case.\n"
            "- One forecast origin: a rolling evaluation would give tighter error estimates.\n"
            "- No output is an official NASA schedule; solar results are correlations, not causes.")
    with c2:
        st.subheader("Next steps")
        st.markdown(
            "- Done in Milestone 3: XGBoost, LSTM, GRU, PatchTST, tuned Prophet, AR-GARCH and VAR (Advanced models).\n"
            "- F10.7 as a covariate in the decay model; a survival model for reboost timing.\n"
            "- Rolling-origin evaluation at 7, 30 and 90 days.\n"
            "- Check candidate reboosts against published ISS maneuver reports.")

    st.subheader("How each question was answered")
    qa = pd.DataFrame([
        ["Is the record usable?", "Clean, daily mean, weekly mean", "src/preprocessing.py, weekly_series()", "Data"],
        ["When do reboosts happen?", "Threshold rule + PELT check", "src/reboost_detection.py", "Reboosts and decay"],
        ["How fast does it decay?", "A regression per interval", "src/decay_model.py", "Reboosts and decay"],
        ["Is the series stationary?", "ADF + KPSS, ACF/PACF", "src/evaluation.py: stationarity_tests()", "Preprocessing and stationarity"],
        ["Which model orders?", "AIC grids, assumption tests", "src/modelling.py: _search()", "Preprocessing and stationarity"],
        ["Which model forecasts best?", "AR … VARIMA, Holt-Winters, one hold-out", "src/modelling.py: fit_classical()", "Forecast models"],
        ["Does a library help?", "Prophet, AutoTS search", "src/library_models.py", "Forecast models"],
        ["Is a reboost due?", "Interval distribution, Monte Carlo", "src/reboost_forecast.py", "When is the next reboost?"],
        ["Does the Sun matter?", "Spearman/Pearson; F10.7 in ARIMAX", "src/solar_analysis.py", "Solar activity"],
    ], columns=["Question", "Method", "Code", "Page"])
    table(qa, numeric=set())

    fc_lines = "\n".join(f"- {k}: {v}" for k, v in forecast.items())
    md = (f"# {TITLE}: {SUBTITLE}\n\n" + (f"**{SIMULATED_LABEL}**\n\n" if is_simulated else "")
          + f"## Data\n- Source: {name} ({kind})\n- Period: {alt.index[0].date()} to {alt.index[-1].date()}\n"
          f"- Daily points: {len(alt)}, missing days: {int(daily['altitude_km'].isna().sum())}\n"
          f"- Cleaning: {report.raw_rows} raw rows; invalid time {report.invalid_timestamps}, invalid altitude "
          f"{report.invalid_altitudes}, out of range {report.out_of_range_altitudes}, duplicates {report.duplicate_timestamps}\n\n"
          f"## Reboosts and decay\n- Rule: daily rise > {threshold} km, merge within {separation} days\n"
          f"- Events: {len(events)}\n- Reliable decay intervals: {dsum['reliable_intervals']} of {dsum['intervals_fitted']}; "
          f"median {fmt(dsum['median_km_per_month'])} km/month\n\n## Next reboost\n{fc_lines}\n\n"
          + (f"## Forecast models (test {info['test_start']} to {info['test_end']})\n{md_models}\n" if md_models else "")
          + "## Key findings\n" + "\n".join(f"{i}. {o.replace('**', '')}" for i, o in enumerate(obs, 1)) + "\n")
    st.download_button("Download the summary (Markdown)", md.encode(), "orbitwatch_summary.md", "text/markdown")


# ---------------------------------------------------------------- about ----
def about_page() -> None:
    header("About OrbitWatch",
           f"{SUBTITLE}. Why the station's altitude record is worth modelling, what the project set out to do, how "
           "it relates to existing approaches, and the sources it builds on.")
    st.subheader("Background")
    st.markdown(
        "A time series is a sequence of measurements in time order. Its behaviour is usually read as four parts: a "
        "**trend** (slow, long-term change), **seasonality** (a pattern with a fixed period), **cycles** (longer, "
        "irregular swings) and **residuals** (what is left). Time series analysis is used wherever the past order of "
        "events matters: stock and risk forecasting in finance, patient monitoring in healthcare, rainfall and "
        "pollution in the environment, and power demand in energy. It supports forecasting, anomaly detection and "
        "planning. The ISS altitude record shows all four parts in an unusual form:")
    st.markdown(
        "| Component | In the ISS altitude record |\n|---|---|\n"
        "| Trend | Operating decisions that move the whole band, such as the 2019 raise from about 405 to 420 km |\n"
        "| Seasonality | Weak: a 52-week pattern explains about a tenth of the variation |\n"
        "| Cycle | The 11-year solar cycle: a more active Sun heats and expands the upper atmosphere, raising drag |\n"
        "| Residual | Measurement noise in element sets, plus the reboost burns, which arrive as sudden jumps |")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Motivation")
        st.markdown(
            "The station must stay inside a narrow altitude band for crew and cargo vehicles to reach it and to manage "
            "propellant. Drag pulls it down continuously, and flight controllers plan reboosts to make up the loss. "
            "How fast it decays, and how that changes with solar activity, decides how often those burns are needed. "
            "The record is public, long and regular enough to model, and it mixes smooth decay with planned jumps: a "
            "hard, realistic test for classical forecasting models.")
    with c2:
        st.subheader("Scope")
        st.markdown(
            "- **Domain:** space operations and space weather.\n"
            "- **Problem focus:** forecasting the altitude, detecting reboost events (anomalies in the series) and "
            "identifying the decay pattern.\n"
            "- **Stakeholders:** flight-dynamics and mission-planning teams, space-weather and debris researchers, "
            "and students learning applied time series methods.\n"
            "- **Decisions supported:** when the next reboost is likely, how much altitude a month of drag removes, "
            "and which forecasting approach to trust over a one-year horizon.")

    st.subheader("Objectives and what was achieved")
    weekly = weekly_data() if alt is not None else None
    best = "see Forecast models"
    if HAS_STATSMODELS and weekly is not None and RESULTS_FILE.exists():
        saved = saved_matches(weekly)
        if saved is not None:
            _, tbl = comparison(saved)
            tbl = tbl.assign(family=tbl["family"].replace(FAMILY))
            bc = tbl[tbl["family"].isin(CLASSICAL)].iloc[0]
            best = f"{bc['model']} best classical model, RMSE {bc['RMSE_km']:.2f} km over the test year"
    rho = "see Solar"
    if SOLAR_FILE.exists():
        merged = interval_solar(intervals[intervals["flag"] == "ok"], cached_f107())
        corr = correlation(merged.loc[merged["f107_days"] > 0, "f107_mean_sfu"],
                           merged.loc[merged["f107_days"] > 0, "decay_km_per_month"])
        rho = f"Spearman ρ = {corr['spearman_rho']:.2f} across {corr['n']} intervals" if corr else rho
    p14 = forecast.get("p_within_14d")
    ss = seasonal_strength(weekly["altitude_km"])
    m3b = load_m3(M3_FILE.stat().st_mtime) if M3_FILE.exists() else None
    adv_result = "run scripts/run_milestone3.py"
    if m3b is not None:
        a3 = m3b["table"][m3b["table"]["phase"] == "Milestone 3"].iloc[0]
        adv_result = f"{a3['model']} best advanced model, RMSE {a3['RMSE_km']:.2f} km"
    st.markdown(
        "| Objective | Result | Page |\n|---|---|---|\n"
        f"| Build a clean, time-indexed series of at least 500 points and report its quality | {len(alt):,} daily "
        f"points, {len(weekly):,} weekly points; cleaning report | Data |\n"
        "| Identify trend, seasonality and noise with visual methods and decomposition | "
        f"Trend strength {ss['trend']:.2f}, seasonal strength {ss['seasonal']:.2f} | Data |\n"
        f"| Detect reboosts and estimate the decay rate between them | {len(events)} candidate reboosts; median "
        f"{fmt(dsum['median_km_per_month'])} km/month | Reboosts & decay |\n"
        f"| Estimate the chance of the next reboost within 7, 14 or 30 days | "
        f"{'n/a' if p14 is None else f'{p14:.0%}'} within 14 days | Next reboost |\n"
        "| Check stationarity and choose model orders from evidence | d = 1, D = 0 from ADF + KPSS; orders by AIC "
        "| Stationarity |\n"
        f"| Fit AR, MA, ARMA, ARIMA, SARIMA, Holt-Winters, ARIMAX, SARIMAX, VARIMA, Prophet and AutoTS; compare with "
        f"RMSE, MAE and MAPE | {best} | Models |\n"
        f"| Relate the decay rate to solar activity | {rho} | Solar |\n"
        f"| Implement and tune LSTM, GRU, XGBoost, Prophet, ARCH/GARCH, VAR and a time-series transformer "
        f"(PatchTST); compare with the classical models | {adv_result} | Advanced models |\n"
        "| Derive actionable insights; document limitations, challenges and future scope | Reboost early warning, "
        "error by horizon and regime | Insights |\n"
        "| Turn the measurements into planning tools | Reboost planner, orbit-lifetime estimator, year-vs-year "
        "comparison | Reboost planner, Orbit lifetime, Year vs year |")

    st.subheader("Existing approaches and feasibility")
    st.markdown(
        "| Approach | What it does | Why it does not answer this question on its own |\n|---|---|---|\n"
        "| SGP4 orbit propagation from TLEs | Predicts position a few days ahead; drag enters through one B* term | "
        "Accuracy fades after days, and it cannot know about future planned burns |\n"
        "| Numerical propagation with density models (NRLMSISE-00, JB2008) | Accurate drag from atmospheric density "
        "and space-weather inputs | Needs the station's attitude and area and forecasts of solar activity; "
        "operational tools are not public |\n"
        "| Operators' reboost planning | Flight-dynamics teams schedule burns weeks ahead | Plans are not published as "
        "a dataset; here the reboost pattern is learned from history instead |\n"
        "| Machine learning on orbit-prediction errors | Learns to correct propagation errors from past data | "
        "Targets position errors, not the decay-and-reboost sawtooth |")
    st.markdown(
        "**Feasibility.** All data is public and free (element sets, solar flux). About 3,800 daily points cover "
        "almost a full solar cycle, enough for every model here. The whole pipeline runs on a laptop with "
        "open-source Python (pandas, statsmodels, Prophet, AutoTS, PyTorch, XGBoost, arch, Streamlit); the classical run "
        "takes a few minutes and the Milestone 3 run 10–20 minutes on a laptop CPU.")

    st.subheader("Challenges and how they were handled")
    st.markdown(
        "| Challenge | How it was handled |\n|---|---|\n"
        "| Irregular, missing timestamps | Daily and weekly means; missing days stay as gaps; the 7 empty weeks are "
        "interpolated and never scored |\n"
        "| Duplicated records from two mirrors | Duplicate epochs removed (first record kept) |\n"
        "| Non-stationary level | ADF and KPSS agree on one difference (d = 1) |\n"
        "| Anomalies that are real events | Reboost jumps flagged with a robust z-score and kept, not deleted |\n"
        "| No public benchmark | Persistence, linear trend and a hybrid decay-plus-reboost model as baselines |\n"
        "| A biased absolute altitude from TLEs | The analysis works with changes, where the bias cancels |")

    st.subheader("Author")
    st.markdown(
        "Daksh Batra (S24CSEU1762). "
        "Time Series Analysis, School of Computer Science Engineering and Technology, 2026–27 odd semester.")

    st.subheader("References")
    refs = [
        "Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015). <i>Time Series Analysis: Forecasting and Control</i> (5th ed.). Wiley.",
        "Hyndman, R. J., & Athanasopoulos, G. (2021). <i>Forecasting: Principles and Practice</i> (3rd ed.). OTexts. <a href='https://otexts.com/fpp3/'>otexts.com/fpp3</a>",
        "Lütkepohl, H. (2005). <i>New Introduction to Multiple Time Series Analysis</i>. Springer.",
        "Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. <i>Journal of the American Statistical Association</i>, 74(366), 427–431.",
        "Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. <i>Journal of Econometrics</i>, 54, 159–178.",
        "Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. <i>Biometrika</i>, 65(2), 297–303.",
        "Winters, P. R. (1960). Forecasting sales by exponentially weighted moving averages. <i>Management Science</i>, 6(3), 324–342.",
        "Wang, X., Smith, K., & Hyndman, R. J. (2006). Characteristic-based clustering for time series data. <i>Data Mining and Knowledge Discovery</i>, 13(3), 335–364.",
        "Taylor, S. J., & Letham, B. (2018). Forecasting at scale. <i>The American Statistician</i>, 72(1), 37–45.",
        "Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. <i>Journal of the American Statistical Association</i>, 107(500), 1590–1598.",
        "Vallado, D. A., Crawford, P., Hujsak, R., & Kelso, T. S. (2006). Revisiting Spacetrack Report #3. <i>AIAA/AAS Astrodynamics Specialist Conference</i>, AIAA 2006-6753.",
        "Picone, J. M., Hedin, A. E., Drob, D. P., & Aikin, A. C. (2002). NRLMSISE-00 empirical model of the atmosphere. <i>Journal of Geophysical Research</i>, 107(A12), 1468.",
        "Tapping, K. F. (2013). The 10.7 cm solar radio flux (F10.7). <i>Space Weather</i>, 11(7), 394–406.",
        "Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. <i>Proceedings of the 9th Python in Science Conference</i>.",
        "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. <i>Neural Computation</i>, 9(8), 1735–1780.",
        "Cho, K., van Merriënboer, B., Gulcehre, C., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. <i>EMNLP 2014</i>, 1724–1734.",
        "Chen, T., & Guestrin, C. (2016). XGBoost: a scalable tree boosting system. <i>Proceedings of the 22nd ACM SIGKDD Conference</i>, 785–794.",
        "Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A time series is worth 64 words: long-term forecasting with Transformers. <i>ICLR 2023</i>.",
        "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. <i>Econometrica</i>, 50(4), 987–1007.",
        "Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. <i>Journal of Econometrics</i>, 31(3), 307–327.",
        "Sims, C. A. (1980). Macroeconomics and reality. <i>Econometrica</i>, 48(1), 1–48.",
        "Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. <i>Journal of Business & Economic Statistics</i>, 13(3), 253–263.",
        "Catlin, C. AutoTS: automated time series forecasting. <a href='https://github.com/winedarksea/AutoTS'>github.com/winedarksea/AutoTS</a>",
        "Data: ISS element sets from <a href='https://www.space-track.org'>Space-Track.org</a> and <a href='https://celestrak.org'>CelesTrak</a> via the <a href='https://satchecker.cps.iau.org'>IAU CPS SatChecker</a> archive; F10.7 from <a href='https://lasp.colorado.edu/lisird/'>LASP LISIRD</a>.",
    ]
    st.html('<ol class="refs">' + "".join(f"<li>{r}</li>" for r in refs) + "</ol>")


# ------------------------------------------------------- Milestone 3: advanced models and insights ----
M3_FILE = ROOT / "reports" / "milestone3" / "results.pkl"  # written by scripts/run_milestone3.py
M3_ORDER = ["LSTM", "GRU", "PatchTST", "XGBoost", "Prophet (tuned)", "AR-GARCH", "VAR", "Ensemble (top 3)"]
M3_WHAT = {
    "LSTM": ("Deep learning (RNN)", "Long short-term memory network: gates decide what to keep from the last "
             "weeks of change. Reads a window of weekly changes, outputs all 52 weeks at once."),
    "GRU": ("Deep learning (RNN)", "Gated recurrent unit: a lighter LSTM with two gates instead of three. Same "
            "input and output as the LSTM, fewer parameters."),
    "PatchTST": ("Transformer", "Cuts the input window into patches of weeks, treats each patch as a token and "
                 "lets self-attention compare them. RevIN removes each window's level first."),
    "XGBoost": ("Gradient boosting", "Hundreds of small trees on lag features of the weekly change (lags, rolling "
                "mean and spread, week of year). Forecasts one week at a time, feeding each back in."),
    "Prophet (tuned)": ("Additive model", "Milestone 2's Prophet with its changepoint and seasonality priors "
                        "chosen by validation instead of the defaults."),
    "AR-GARCH": ("Volatility model", "An AR mean for the weekly change plus a GARCH-family model for its "
                 "variance, so quiet and busy reboost periods get different uncertainty."),
    "VAR": ("Multivariate", "Vector autoregression on the weekly changes of altitude and F10.7: each one is "
            "explained by past values of both. Lag order by AIC."),
    "Ensemble (top 3)": ("Ensemble", "Average of the three advanced models with the lowest validation error, "
                         "chosen before looking at the test year."),
}


@st.cache_resource(show_spinner="Loading Milestone 3 results…")
def load_m3(mtime: float) -> dict | None:
    try:
        with M3_FILE.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def m3_results() -> dict:
    """The saved Milestone 3 bundle. The neural nets take minutes to train, so the pages never fit them live."""
    b = load_m3(M3_FILE.stat().st_mtime) if M3_FILE.exists() else None
    if b is None:
        st.warning("No Milestone 3 results yet. In VS Code, open `scripts/setup_and_run_milestone3.py` and run it "
                   "(about 10–20 minutes), then reload this page.")
        st.stop()
    when = pd.Timestamp(M3_FILE.stat().st_mtime, unit="s").tz_localize("UTC").tz_convert("Asia/Kolkata")
    w = b["weekly"]
    note = f"Saved run of {when:%d %b %Y, %H:%M} IST on {len(w)} weeks ({w.index[0]:%b %Y} to {w.index[-1]:%b %Y})."
    if alt is not None and not weekly_data().equals(w):
        note += " The sidebar period differs; these results stay on the saved run (no live refit of neural nets)."
    st.caption(note)
    return b


def m3_table(b: dict) -> pd.DataFrame:
    t = b["table"].copy()
    t["model"] = t["model"].replace(MODEL_NAMES)
    t["group"] = np.where(t["phase"] == "Milestone 3", "Advanced (M3)",
                          np.where(t["family"].isin(["Classical", "Seasonal", "Exogenous", "Multivariate"]),
                                   "Classical (M2)", np.where(t["family"].isin(["Library (4)", "AutoTS (5)"]),
                                                              "Prophet / AutoTS (M2)", "Baseline")))
    return t


GROUP_COLOR = {"Advanced (M3)": LILAC, "Classical (M2)": FIT, "Prophet / AutoTS (M2)": ORBIT, "Baseline": SAND}


def advanced_page() -> None:
    header("Advanced models",
           "LSTM, GRU, PatchTST, XGBoost, tuned Prophet, AR-GARCH and VAR, trained on the same 512 weeks and scored "
           "on the same held-out year as every Milestone 2 model.")
    b = m3_results()
    m3, preds = b["m3"], b["preds"].rename(columns=MODEL_NAMES)
    t = m3_table(b)
    rmse = t.set_index("model")["RMSE_km"]
    adv, cls = t[t["group"] == "Advanced (M3)"], t[t["group"] == "Classical (M2)"]
    ba, bc = adv.iloc[0], cls.iloc[0]
    gain = 1 - ba["RMSE_km"] / bc["RMSE_km"]
    readouts([("Best advanced model", ba["model"], "", f"RMSE {ba['RMSE_km']:.3f} km", "lilac"),
              ("Best classical model", bc["model"], "", f"RMSE {bc['RMSE_km']:.3f} km", "fit"),
              ("Advanced vs classical", f"{gain:+.0%}", "", "1 − RMSE ratio, + means advanced is better", "orbit"),
              ("Beat persistence", f"{int((adv['RMSE_km'] < rmse['Persistence']).sum())} of {len(adv)}", "",
               f"persistence RMSE {rmse['Persistence']:.3f} km", "burn")])
    tabs = st.tabs(["Comparison", "Forecasts", "Tuning", "Neural networks", "Volatility & VAR", "Significance",
                    "How the models work"])

    with tabs[0]:
        metric = st.segmented_control("Metric", ["RMSE_km", "MAE_km", "MAPE_pct"], default="RMSE_km",
                                      format_func=lambda m: m.split("_")[0], key="m3_metric") or "RMSE_km"
        bars = t[t["family"] != "Counterfactual"].sort_values(metric, ascending=False)
        fig = go.Figure()
        for g, color in GROUP_COLOR.items():
            sub = bars[bars["group"] == g]
            fig.add_trace(go.Bar(x=sub[metric], y=sub["model"], orientation="h", name=g, marker_color=color,
                                 text=sub[metric].round(3), textposition="outside"))
        fig.add_vline(x=float(bars.set_index("model").loc["Persistence", metric]), line_dash="dot",
                      line_color=BURN, annotation_text="persistence")
        unit = "%" if metric == "MAPE_pct" else "km"
        fig = style(fig, f"Test-year {metric.split('_')[0]} of every model, Milestones 2 and 3 ({unit}, lower is "
                         "better)", None, f"{metric.split('_')[0]} ({unit})")
        fig.update_layout(height=640, barmode="overlay", yaxis=dict(categoryorder="array",
                                                                    categoryarray=bars["model"].tolist()))
        chart(fig)
        show = t.rename(columns={"model": "Model", "group": "Group", "spec": "Specification", "RMSE_km": "RMSE (km)",
                                 "MAE_km": "MAE (km)", "MAPE_pct": "MAPE (%)", "val_RMSE_km": "Validation RMSE (km)"})
        show = show[["Model", "Group", "Specification", "RMSE (km)", "MAE (km)", "MAPE (%)", "Validation RMSE (km)"]]
        table(show, {"RMSE (km)": ".3f", "MAE (km)": ".3f", "MAPE (%)": ".3f", "Validation RMSE (km)": ".3f"},
              highlight=int(np.flatnonzero(t["model"].to_numpy() == ba["model"])[0]),
              caption="Highlighted: best advanced model. Validation RMSE is the tuning score inside the training "
                      "weeks (two 52-week folds); the test year was used once, at the end.")
        bias = forecast_bias(preds, [m for m in t["model"] if m in preds and m != "Decay only"]).set_index("model")
        sig = b["significance"]
        dm = sig[(sig["model"] == ba["model"]) & (sig["versus"] != "Persistence")]
        nets = [m for m in ("LSTM", "GRU") if m in bias.index]
        flat = [m for m in nets if abs(bias.loc[m, "drift_km"]) < 0.3]
        moved = [m for m in nets if m not in flat]
        vr = {m: m3["tuning"][m]["val_rmse_mean"] for m in nets if m in m3.get("tuning", {})}
        narrow = [m for m, v in vr.items() if v.max() - v.min() < 0.05]
        callout_text = (
                f"Over the test year the station sat about {preds['actual'].iloc[-4:].mean() - preds['actual'].iloc[:4].mean():+.1f} km "
                f"higher at the end than at the start. **{ba['model']}** wins because its forecast drifted the same way "
                f"({bias.loc[ba['model'], 'drift_km']:+.1f} km over the year) and so has almost no bias "
                f"({bias.loc[ba['model'], 'bias_km']:+.2f} km). "
                + (f"VAR, which adds solar flux, drifts similarly ({bias.loc['VAR', 'drift_km']:+.1f} km). "
                   if "VAR" in bias.index and ba["model"] != "VAR" else "")
                + (f"**{' and '.join(flat)}** stay almost flat, so they behave like persistence. " if flat else "")
                + ("".join(f"**{m}** drifts {bias.loc[m, 'drift_km']:+.1f} km with a mean error of "
                           f"{bias.loc[m, 'bias_km']:+.2f} km: what it learned from 2016–2025 did not carry into the test year. "
                           for m in moved))
                + (f"With ~500 weekly points of mostly noise plus planned burns there is little for the networks to learn"
                   + (f" ({' and '.join(narrow)}: validation error almost identical across sizes)" if narrow else "")
                   + ". " if nets else "")
                + ("**AR-GARCH** drifts down: its heavy-tailed t errors treat reboost jumps as outliers, so its mean "
                   "becomes pure drag. " if "AR-GARCH" in bias.index and bias.loc["AR-GARCH", "drift_km"] < -0.5 else "")
                + (f"The gap between {ba['model']} and {dm.iloc[0]['versus']} is **not statistically significant** "
                   f"(Diebold–Mariano p = {dm.iloc[0]['p_value']:.2f}): treat it as best on this year, not proven best."
                   if len(dm) and dm.iloc[0]["p_value"] >= 0.05 else ""))
        callout("Why the performance differs", callout_text, "lilac")
        with st.expander("Bias and drift of each forecast"):
            table(bias.reset_index().rename(columns={"model": "Model", "bias_km": "Mean error (km)",
                                                     "drift_km": "Forecast drift over the year (km)"}),
                  {"Mean error (km)": "+.2f", "Forecast drift over the year (km)": "+.2f"})
        for k, v in m3.get("notes", {}).items():
            st.caption(f"{k}: {v}")
        c = st.columns([1, 1, 2])
        c[0].download_button("Download comparison CSV", csv_bytes(t.drop(columns="group")), "all_models_comparison.csv",
                             "text/csv")
        c[1].download_button("Download test predictions CSV", csv_bytes(preds, True), "test_predictions_all.csv",
                             "text/csv")

    with tabs[1]:
        y = b["weekly"]["altitude_km"]
        models = [m for m in t["model"] if m in preds]
        default = [m for m in [ba["model"], bc["model"], "Hybrid model", "Persistence"] if m in models]
        shown = st.multiselect("Models to plot", models, default=default, key="m3_shown")
        band_model = st.selectbox("Show the 95 % band of", ["none"] + [m for m in m3["bands"] if m in preds],
                                  index=0, key="m3_band")
        hist = y[y.index > preds.index[0] - pd.Timedelta(weeks=52)]
        fig = go.Figure(go.Scatter(x=hist.index, y=hist, name="Observed", line=dict(color=TEXT, width=1.6)))
        fig.add_trace(go.Scatter(x=preds.index, y=preds["actual"], name="Observed (test year)",
                                 line=dict(color=TEXT, width=1.6), showlegend=False))
        if band_model != "none":
            bd = m3["bands"][band_model]
            fig.add_trace(go.Scatter(x=bd.index, y=bd["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=bd.index, y=bd["lower"], fill="tonexty", fillcolor="rgba(110,86,207,0.15)",
                                     line=dict(width=0), name=f"{band_model} 95 % band"))
        palette = [LILAC, FIT, BURN, ORBIT, ALERT, SAND, "#2BC4DB", "#E0B04A"]
        for i, m in enumerate(shown):
            fig.add_trace(go.Scatter(x=preds.index, y=preds[m], name=f"{m} ({rmse[m]:.2f} km)",
                                     line=dict(color=palette[i % len(palette)], width=1.9, dash="dash")))
        fig.add_vline(x=preds.index[0], line_dash="dot", line_color=MUTED, annotation_text="forecast origin")
        fig = style(fig, "Actual and forecast altitude in the held-out year", "Altitude (km)")
        fig.update_layout(height=480)
        chart(fig)
        adv_models = [m for m in M3_ORDER if m in preds]
        rows_n = int(np.ceil(len(adv_models) / 4))
        fig = make_subplots(rows=rows_n, cols=4, shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.12,
                            subplot_titles=[f"{m} · {rmse[m]:.2f} km" for m in adv_models])
        for i, m in enumerate(adv_models):
            r, c_ = i // 4 + 1, i % 4 + 1
            fig.add_trace(go.Scatter(x=preds.index, y=preds["actual"], line=dict(color=TEXT, width=1), showlegend=False), r, c_)
            fig.add_trace(go.Scatter(x=preds.index, y=preds[m], line=dict(color=LILAC, width=1.8, dash="dash"),
                                     showlegend=False), r, c_)
        fig = style(fig, "Every Milestone 3 model on the test year (dark: actual, dashed: forecast)", None, "")
        fig.update_layout(height=260 * rows_n)
        fig.update_annotations(font=dict(color=MUTED, size=12))
        chart(fig)

    with tabs[2]:
        ts = m3["tuning_summary"]
        if len(ts):
            o1, o2 = m3["split"]["val_origins"]
            st.markdown("Each model's hyperparameters were searched on a grid and scored by **rolling-origin "
                        "validation inside the training weeks**: forecast the 52 weeks after "
                        f"{o1:%d %b %Y} and after {o2:%d %b %Y}, average the two RMSEs. The winner was refitted on all "
                        "512 training weeks (neural nets: three seeds averaged). The library defaults were scored the "
                        "same way.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=ts["model"], y=ts["default_val_rmse"], name="default, validation", marker_color=SAND))
            fig.add_trace(go.Bar(x=ts["model"], y=ts["tuned_val_rmse"], name="tuned, validation", marker_color=LILAC))
            fig.add_trace(go.Bar(x=ts["model"], y=ts["default_test_rmse"], name="default, test year",
                                 marker_color="#4C5A7A", marker_pattern_shape="/"))
            fig.add_trace(go.Bar(x=ts["model"], y=ts["tuned_test_rmse"], name="tuned, test year",
                                 marker_color="#C9B8FF", marker_pattern_shape="/"))
            chart(style(fig, "Library default vs tuned configuration (RMSE, km)", "RMSE (km)", ""))
            ts_show = ts.rename(columns={"model": "Model", "default_config": "Default", "default_val_rmse": "Default val",
                                         "tuned_config": "Tuned", "tuned_val_rmse": "Tuned val",
                                         "default_test_rmse": "Default test", "tuned_test_rmse": "Tuned test"})
            table(ts_show, {c: ".3f" for c in ["Default val", "Tuned val", "Default test", "Tuned test"]})
            better = ts[ts["tuned_test_rmse"] < ts["default_test_rmse"]]["model"].tolist()
            worse = ts[ts["tuned_test_rmse"] >= ts["default_test_rmse"]]["model"].tolist()
            callout("What tuning bought",
                    f"Tuning lowered the test error for **{', '.join(better) or 'none'}**"
                    + (f", but not for **{', '.join(worse)}**: its best validation setting did not carry over to the "
                       "test year. The validation years (2023–2025) and the test year differ (solar maximum, more "
                       "frequent reboosts), so a setting that fits the recent past can still miss the next year. "
                       "That is the honest limit of tuning on one series." if worse else "."), "lilac")
            for name, grid in m3["tuning"].items():
                with st.expander(f"{name}: all {len(grid)} configurations"):
                    st.dataframe(grid.round(3), hide_index=True)

    with tabs[3]:
        nets = [m for m in ("LSTM", "GRU", "PatchTST") if m in m3["extras"]]
        if not nets:
            st.info("PyTorch was not installed when the models ran, so there are no neural-network results.")
        for m, col in zip(nets, st.columns(len(nets) or 1)):
            with col.container(border=True):
                st.markdown(f"**{m}** · {M3_WHAT[m][0]}")
                st.caption(M3_WHAT[m][1])
                st.markdown(f"Tuned: `{t.set_index('model').loc[m, 'spec'].removeprefix('tuned: ')}`")
                hist_ = m3["extras"][m].get("history")
                if hist_ is not None:
                    fig = go.Figure([go.Scatter(y=hist_["train_loss"], name="train", line=dict(color=ORBIT)),
                                     go.Scatter(y=hist_["val_loss"], name="early-stop check", line=dict(color=BURN))])
                    fig = style(fig, "Training loss (seed 0)", "MSE", "epoch")
                    fig.update_yaxes(type="log")
                    fig.update_layout(height=300, legend=dict(y=-0.35))
                    chart(fig)
                sp = m3["extras"][m].get("seed_spread_km")
                if sp is not None:
                    st.caption(f"Spread between the three seeds: {np.mean(sp):.2f} km on average, "
                               f"{np.max(sp):.2f} km at most.")
        st.markdown("**Training setup shared by the three networks:** Adam (learning rate 0.001–0.002, weight decay "
                    "1e-4), mini-batches of 32, gradient clipping at 1.0, up to 200 epochs with early stopping "
                    "(patience 30, after a 10-epoch warm-up so an untrained network cannot win) on the most recent "
                    "15 % of training windows, best weights restored. Inputs are "
                    "scaled; outputs are mapped back to km before scoring.")

    with tabs[4]:
        g, v = m3["extras"].get("AR-GARCH", {}), m3["extras"].get("VAR", {})
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.subheader("AR-GARCH: changing volatility")
            if g:
                lm = g.get("arch_lm", {})
                readouts([("ARCH-LM test", p_text(lm.get('p_value', np.nan)), "", "H0: constant variance", "alert"),
                          ("Selected", g["spec"].split(", t errors")[0].split("-", 1)[-1], "",
                           f"{g['spec'].split('-')[0]} mean, t errors; lowest BIC of 16", "lilac")])
                cv = g["cond_vol"]
                d = b["weekly"]["altitude_km"].diff()
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                                    subplot_titles=["Weekly change (orange: reboost weeks)", "Conditional volatility"])
                fig.add_trace(go.Bar(x=d.index, y=d, marker_color=np.where(d > 0.2, BURN, ORBIT), showlegend=False), 1, 1)
                fig.add_trace(go.Scatter(x=cv.index, y=cv, line=dict(color=ALERT, width=1.4), showlegend=False), 2, 1)
                fig = style(fig, None, None, "")
                fig.update_layout(height=430)
                fig.update_annotations(font=dict(color=MUTED, size=12))
                chart(fig)
                with st.expander("BIC selection over mean and volatility specifications"):
                    st.dataframe(g["selection"].round(2), hide_index=True)
                st.caption("Point forecast: the AR mean of the weekly change, summed to km. Band: 2,000 simulated "
                           "paths with GARCH variance and Student-t shocks, summed to km (Forecasts tab).")
            else:
                st.info("arch was not installed when the models ran.")
        with c2:
            st.subheader("VAR: altitude and solar flux together")
            if v:
                readouts([("Lag order", v["order"], "weeks", "by AIC, max 12", "orbit"),
                          ("F10.7 → altitude", p_text(v['granger_p']), "", "Granger causality", "burn"),
                          ("Altitude → F10.7", p_text(v['granger_reverse_p']), "", "should be large", "")])
                irf = np.asarray(v["irf_cum_km_per_sfu"]) * 10
                fig = go.Figure(go.Scatter(x=np.arange(len(irf)), y=irf, mode="lines+markers",
                                           line=dict(color=ALERT, width=2)))
                fig.add_hline(y=0, line_color=MUTED)
                fig = style(fig, "Cumulative altitude response to a +10 sfu jump in F10.7", "km", "weeks after")
                fig.update_layout(height=340)
                chart(fig)
                callout("Reading the VAR",
                        f"Past solar flux {'helps' if v['granger_p'] < 0.05 else 'does not help'} predict next week's "
                        f"altitude change (Granger {p_text(v['granger_p'])}), while altitude does not predict the Sun "
                        f"({p_text(v['granger_reverse_p'])}), the expected direction. A +10 sfu rise moves the altitude "
                        f"by {irf[-1]:+.2f} km after 26 weeks in the fitted model"
                        + (": upward, although more flux means more drag. The likely reason is that flight "
                           "controllers answer heavier drag with more frequent reboosts, so the data show the net "
                           "effect of drag and response together. " if irf[-1] > 0 else ". ")
                        + f"The system is {'stable' if v['stable'] else 'not stable'}.", "burn")

    with tabs[5]:
        sig = b["significance"].copy()
        sig["model"], sig["versus"] = sig["model"].replace(MODEL_NAMES), sig["versus"].replace(MODEL_NAMES)
        st.markdown("A lower RMSE on one year can be luck. The **Diebold–Mariano test** compares two forecasts' "
                    "squared errors week by week, with a Newey–West variance because multi-step errors are "
                    "autocorrelated and the Harvey–Leybourne–Newbold small-sample correction. p < 0.05 means the "
                    "difference is unlikely to be chance.")
        sig.columns = ["Model", "Versus", "DM statistic", "p-value", "Verdict"]
        table(sig, {"DM statistic": ".2f", "p-value": fmt_p})
        st.caption("Negative statistic: the first model has smaller errors. With 52 test weeks, differences of a "
                   "few hundredths of a km are rarely significant.")

    with tabs[6]:
        for row in (M3_ORDER[:4], M3_ORDER[4:]):
            for m, col in zip(row, st.columns(4, gap="small")):
                if m in M3_WHAT:
                    with col.container(border=True):
                        st.markdown(f"**{m}**")
                        st.caption(M3_WHAT[m][0])
                        st.markdown(f"<span style='font-size:0.92rem'>{M3_WHAT[m][1]}</span>", unsafe_allow_html=True)
        st.markdown("**Why these models: each one answers a property of this data**")
        table(pd.DataFrame([
            ["Level is non-stationary", "ADF/KPSS: d = 1 (Stationarity page)",
             "All models work on weekly changes or offsets from the last level; PatchTST normalises each window (RevIN)"],
            ["Weekly change is non-linear and skewed by burns", "skew 1.26, Jarque–Bera p < 0.001",
             "XGBoost (trees split on lags), LSTM / GRU (non-linear)"],
            ["Sawtooth cycles span many weeks", "Ljung–Box Q(10) p < 0.001",
             "LSTM / GRU gated memory; PatchTST attention over a 52–104-week window"],
            ["Trend changes when operators raise the orbit", "2019–20 level shift (Data page)",
             "Prophet changepoints"],
            ["Variance clusters in busy, high-flux years", "ARCH-LM p < 0.001", "AR-GARCH family"],
            ["Solar flux drives drag", "Granger p < 0.001; tracks the decay rate (Solar page)", "VAR with F10.7"],
            ["Only ~500 weekly points", "512 training weeks", "Small networks, validation folds, seed averaging, ensemble"],
        ], columns=["Data characteristic", "Evidence", "Model choice"]), numeric=set())
        steps([("Same split", "512 training weeks, 52 test weeks"),
               ("Validate", "Two 52-week folds inside training"),
               ("Tune", "Grid search on mean validation RMSE"),
               ("Refit", "Best config on all training weeks"),
               ("Score", "RMSE, MAE, MAPE on the test year"),
               ("Test", "Diebold–Mariano vs baselines")])
        st.caption("Code: src/advanced_models.py (models, tuning, Diebold–Mariano), src/insights.py (findings, alert), "
                   "scripts/run_milestone3.py (runs everything, saves reports/milestone3/).")


def insights_page() -> None:
    header("Insights & actions",
           "What the forecasts mean for the people who keep the station in orbit, where the models fail, and what "
           "the project cannot claim.")
    b = m3_results()
    preds = b["preds"].rename(columns=MODEL_NAMES)

    st.subheader("Reboost early warning")
    c = st.columns([1, 1, 2])
    floor_km = c[0].slider("Altitude floor (km)", 395.0, 418.0, 410.0, 0.5,
                           help="The lowest altitude mission planners want to allow before a reboost.")
    lead = c[1].slider("Planning lead time (weeks)", 1, 12, 4)
    decay_day = rate if not np.isnan(rate) else b["decay_km_per_day"]
    now_km, now = float(alt.iloc[-1]), alt.index[-1]
    a = reboost_alert(now_km, decay_day, floor_km, lead, now)
    tone = {"green": "fit", "amber": "burn", "red": "alert"}.get(a["status"], "orbit")
    with c[2]:
        callout({"green": "On track", "amber": "Plan the next reboost", "red": "Reboost due"}.get(a["status"], "Alert"),
                a["message"] + (f" Latest sensible burn date: **{a['latest_burn']:%d %b %Y}**." if a["latest_burn"]
                                is not None and a["status"] != "red" else ""), tone)
    readouts([("Altitude now", f"{now_km:.2f}", "km", f"{now:%d %b %Y}", "orbit"),
              ("Drag", f"{decay_day * 30.44:.2f}", "km/month", "no-burn decay rate", "burn"),
              ("Margin", f"{a['margin_km']:.2f}", "km", f"above {floor_km:.0f} km", tone),
              ("Weeks to floor", fmt(a["weeks_left"], ".1f"), "", "if no reboost", tone)])
    weeks = max(8, int(np.ceil(max(a["weeks_left"], 0) + 6))) if np.isfinite(a["weeks_left"]) else 26
    days = np.arange(0, weeks * 7 + 1)
    path = now_km - decay_day * days
    dates = now + pd.to_timedelta(days, unit="D")
    recent = alt[alt.index > now - pd.Timedelta(days=180)]
    fig = go.Figure(go.Scatter(x=recent.index, y=recent, name="Observed daily altitude", line=dict(color=ORBIT, width=1.4)))
    fig.add_trace(go.Scatter(x=dates, y=path, name="Drag only (no reboost)", line=dict(color=ALERT, width=2, dash="dash")))
    fig.add_hline(y=floor_km, line_dash="dot", line_color=BURN, annotation_text=f"floor {floor_km:.0f} km")
    if a["latest_burn"] is not None and a["status"] != "red":
        fig.add_vline(x=a["latest_burn"], line_dash="dot", line_color=FIT, annotation_text="plan burn by")
    fig = style(fig, "How long the station can coast before it needs a reboost", "Altitude (km)")
    fig.update_layout(height=420)
    chart(fig)
    st.caption("The alert uses the drag-only path on purpose: a model's mean forecast already contains 'average' "
               "future burns, which would hide the risk the alert is meant to show. Drag rate from the current "
               "analysis period (Reboosts & decay page).")

    st.subheader("Key findings")
    findings([f.replace("Hybrid (M1 model)", "Hybrid model") for f in key_findings(b["table"], b["m3"], b["regime"])])

    c1, c2 = st.columns(2, gap="large")
    with c1:
        hz = b["horizon"].rename(columns=MODEL_NAMES)
        fig = go.Figure()
        palette = [LILAC, "#8E7CDD", "#B3A5EA", ORBIT, "#2B9BB0", ALERT, "#7F8BA6", FIT, BURN, SAND, TEXT]
        for i, m in enumerate(hz.columns):
            fig.add_trace(go.Scatter(x=hz.index, y=hz[m], name=m, mode="lines+markers",
                                     line=dict(color=palette[i % len(palette)], width=1.6)))
        fig = style(fig, "Error grows with the horizon", "MAE (km)", "weeks ahead (4-week blocks)")
        fig.update_layout(height=420)
        chart(fig)
        st.caption("Forecasts are most useful for the first 1–2 months; beyond that every model is close to "
                   "persistence because the timing of burns is unknown.")
    with c2:
        rg = b["regime"].copy()
        rg["model"] = rg["model"].replace(MODEL_NAMES)
        fig = go.Figure([go.Bar(y=rg["model"], x=rg["RMSE_reboost_weeks"], name="weeks with a reboost",
                                orientation="h", marker_color=BURN),
                         go.Bar(y=rg["model"], x=rg["RMSE_quiet_weeks"], name="quiet decay weeks",
                                orientation="h", marker_color=ORBIT)])
        fig = style(fig, "Where the error comes from", None, "RMSE (km)")
        fig.update_layout(height=420, barmode="group")
        chart(fig)
        st.caption(f"{int(rg['n_reboost'].iloc[0])} of the 52 test weeks contain a reboost. Every model misses "
                   "more in those weeks: burns are planned decisions, not a pattern in past altitude.")

    yv = b.get("yearly_volatility")
    if yv is not None and len(yv):
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=yv["year"], y=yv["reboost_weeks"], name="reboost weeks", marker_color=BURN,
                             opacity=0.55), secondary_y=False)
        fig.add_trace(go.Scatter(x=yv["year"], y=yv["mean_volatility_km"], name="GARCH volatility (km)",
                                 line=dict(color=ALERT, width=2.2)), secondary_y=True)
        if "mean_f107_sfu" in yv:
            fig.add_trace(go.Scatter(x=yv["year"], y=yv["mean_f107_sfu"] / 100, name="F10.7 / 100 sfu",
                                     line=dict(color=ORBIT, width=1.6, dash="dot")), secondary_y=True)
        fig = style(fig, "Busier years: more burns, higher volatility, a more active Sun", "reboost weeks", "year")
        fig.update_yaxes(title_text="km  ·  F10.7 / 100", secondary_y=True)
        chart(fig)

    st.subheader("Who can use this, and for what")
    table(pd.DataFrame([
        ["Flight-dynamics / mission planners", "When to schedule the next reboost", "Early warning above; drag rate"],
        ["Propellant and logistics planners", "How much altitude a year of drag removes", "Decay only path; VAR flux response"],
        ["Space-weather analysts", "How solar activity changes drag", "VAR Granger test, GARCH volatility by year"],
        ["Students and analysts", "Which forecasting method to trust, and how far ahead", "Model comparison, error by horizon"],
    ], columns=["Stakeholder", "Decision", "Output to use"]), numeric=set())

    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.subheader("Limitations")
        st.markdown(
            "- One test year and one forecast origin; a different year could rank models differently.\n"
            "- About 500 weekly points: small for deep learning, which tends to overfit or average out.\n"
            "- Univariate neural nets cannot see planned burns, the main source of error.\n"
            "- VAR and ARIMAX use observed F10.7; a real forecast would need predicted flux.\n"
            "- TLE-derived altitude has a few-km absolute bias (changes are reliable).\n"
            "- Correlation with solar flux is not proof of the physical mechanism.")
    with c2:
        st.subheader("Challenges")
        st.markdown(
            "- **Sawtooth signal:** jumps are rare and planned, so error metrics are dominated by a few weeks.\n"
            "- **Fair tuning:** hyperparameters chosen only on folds inside training, never on the test year.\n"
            "- **Validation vs test shift:** solar maximum and more frequent burns in 2024–26.\n"
            "- **Randomness in neural nets:** three seeds averaged, spread reported.\n"
            "- **Python 3.14 tooling:** a pip-less venv was repaired with ensurepip.")
    with c3:
        st.subheader("Future scope")
        st.markdown(
            "- Add known reboost schedules or event features (weeks since last burn) to ML models.\n"
            "- Rolling-origin backtests over many origins and horizons (7, 30, 90 days).\n"
            "- Physics-informed decay (atmospheric density from NRLMSISE-00) as an input.\n"
            "- Forecast F10.7 itself and feed it to VAR / ARIMAX for true ex-ante forecasts.\n"
            "- Probabilistic deep models (DeepAR, TFT quantiles) and a live dashboard with alerts.")



# ------------------------------------------------------------ planning tools (OrbitWatch) ----
def solar_fit() -> tuple[float, float, float] | None:
    """(slope, intercept, current 81-day mean F10.7) of decay rate vs F10.7 over reliable intervals, or None."""
    if not SOLAR_FILE.exists() or is_simulated:
        return None
    f107 = cached_f107()
    merged = interval_solar(intervals[intervals["flag"] == "ok"], f107)
    merged = merged[merged["f107_days"] > 0]
    if len(merged) < 5:
        return None
    slope, intercept = np.polyfit(merged["f107_mean_sfu"], merged["decay_km_per_month"], 1)
    now = f107[f107.index <= alt.index[-1]].dropna().iloc[-81:].mean()
    return float(slope), float(intercept), float(now)


def planner_page() -> None:
    header("Reboost planner",
           "Plan the next burns yourself. Choose an altitude floor, a burn size and either automatic or hand-picked "
           "burn dates, and see the altitude path, how often the station must be boosted and whether the plan holds.")
    drag_now = rate * DAYS_PER_MONTH if np.isfinite(rate) else 1.5
    c = st.columns(4)
    floor_km = c[0].slider("Altitude floor (km)", 395.0, 418.0, 410.0, 0.5, key="pl_floor")
    burn_km = c[1].slider("Burn size (km raised)", 0.5, 6.0, 2.0, 0.25, key="pl_burn",
                          help="How much one reboost raises the orbit. Past ISS burns: median "
                               f"{events['jump_km'].median():.1f} km." if len(events) else None)
    drag = c[2].slider("Drag (km/month)", 0.5, 4.0, float(round(drag_now, 2)), 0.05, key="pl_drag",
                       help=f"Measured in this analysis period: {drag_now:.2f} km/month.")
    months = c[3].slider("Plan length (months)", 3, 24, 12, key="pl_months")
    mode = st.segmented_control("Burn dates", ["Automatic", "Pick dates"], default="Automatic", key="pl_mode") \
        or "Automatic"
    now_km, now = float(alt.iloc[-1]), alt.index[-1]
    days, r_day = int(months * DAYS_PER_MONTH), drag / DAYS_PER_MONTH
    if mode == "Automatic":
        margin = st.slider("Burn when the station is this far above the floor (km)", 0.0, 3.0, 0.5, 0.1,
                           key="pl_margin")
        burns = auto_burns(now_km, now, r_day, floor_km, burn_km, days, margin)
    else:
        default = pd.DataFrame({"date": [(now + pd.Timedelta(days=d)).date() for d in (45, 120)],
                                "raise_km": [burn_km, burn_km]})
        edited = st.data_editor(default, num_rows="dynamic", key="pl_dates", hide_index=True,
                                column_config={"date": st.column_config.DateColumn("Burn date"),
                                               "raise_km": st.column_config.NumberColumn("Raise (km)", min_value=0.0,
                                                                                         max_value=10.0, step=0.25)})
        burns = [(pd.Timestamp(d), float(r)) for d, r in zip(edited["date"], edited["raise_km"])
                 if pd.notna(d) and pd.notna(r)]
    path = plan_path(now_km, now, r_day, burns, days)
    s = plan_summary(path, burns, floor_km)
    ok = s["days_below_floor"] == 0
    readouts([("Burns in plan", s["n_burns"], "", f"{s['total_raise_km']:.1f} km raised in total", "burn"),
              ("Lowest point", f"{s['min_km']:.2f}", "km", f"{s['min_date']:%d %b %Y}", "fit" if ok else "alert"),
              ("Days under floor", s["days_below_floor"], "", "none is the goal", "fit" if ok else "alert"),
              ("Burns a year to hold", fmt(burns_per_year(r_day, burn_km), ".1f"), "",
               f"{burn_km:.2f} km burns at {drag:.2f} km/month", "orbit")])
    callout("Plan holds" if ok else "Plan breaks the floor",
            (f"With these burns the station never drops below {floor_km:.0f} km and ends the plan at "
             f"**{s['end_km']:.1f} km**." if ok else
             f"The station first drops below {floor_km:.0f} km on **{s['first_breach']:%d %b %Y}** and spends "
             f"{s['days_below_floor']} days under it. Add a burn before that date or make the burns larger."),
            "fit" if ok else "alert")
    recent = alt[alt.index > now - pd.Timedelta(days=180)]
    fig = go.Figure(go.Scatter(x=recent.index, y=recent, name="Observed daily altitude",
                               line=dict(color=ORBIT, width=1.4)))
    fig.add_trace(go.Scatter(x=path.index, y=path, name="Planned path", line=dict(color=FIT, width=2.2)))
    fig.add_trace(go.Scatter(x=path.index, y=now_km - r_day * np.arange(len(path)), name="No burns",
                             line=dict(color=ALERT, width=1.4, dash="dash")))
    inside = [(pd.Timestamp(d), r) for d, r in burns if path.index[0] <= pd.Timestamp(d) <= path.index[-1] and r > 0]
    if inside:
        bx = [d for d, _ in inside]
        fig.add_trace(go.Scatter(x=bx, y=path.reindex(bx), mode="markers", name="Burn",
                                 marker=dict(color=BURN, symbol="triangle-up", size=11, line=dict(color=PAPER, width=1)),
                                 customdata=[r for _, r in inside],
                                 hovertemplate="%{x|%d %b %Y}<br>+%{customdata:.2f} km<extra></extra>"))
    fig.add_hline(y=floor_km, line_dash="dot", line_color=BURN, annotation_text=f"floor {floor_km:.0f} km")
    fig = style(fig, "Observed altitude and the planned path", "Altitude (km)")
    fig.update_layout(height=440)
    chart(fig)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Bigger burns or more burns?")
        sizes = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
        table(pd.DataFrame({"Burn size (km)": sizes,
                            "Burns a year": [burns_per_year(r_day, b) for b in sizes],
                            "Days between burns": [b / r_day for b in sizes]}),
              {"Burn size (km)": ".1f", "Burns a year": ".1f", "Days between burns": ".0f"}, numeric=None)
        st.caption("Drag removes the same altitude whatever the plan; bigger burns only mean fewer of them. Real "
                   "burn sizes are limited by the docked vehicles and propellant.")
    with c2:
        st.subheader("The plan")
        plan = pd.DataFrame({"Burn date": [d.date() for d, _ in inside], "Raise (km)": [r for _, r in inside],
                             "Altitude before (km)": [float(path.get(d - pd.Timedelta(days=1), now_km)) for d, _ in inside]})
        if len(plan):
            table(plan, {"Raise (km)": ".2f", "Altitude before (km)": ".2f"}, numeric={"Raise (km)", "Altitude before (km)"})
        else:
            st.info("No burns inside the plan window.")
        st.download_button("Download the planned path (CSV)", csv_bytes(path.rename("altitude_km").to_frame(), True),
                           "orbitwatch_reboost_plan.csv", "text/csv")
    st.caption("A planning aid with a constant drag rate. Real reboost plans also depend on docked vehicles, "
               "propellant, debris avoidance and changing solar activity. Not an official NASA maneuver schedule.")


def lifetime_page() -> None:
    header("Orbit lifetime",
           "What if every reboost stopped today? Starting from the latest altitude and today's drag, the station "
           "sinks faster and faster as it meets denser air. Change the solar activity to see how much sooner it "
           "would come down.")
    now_km, now = float(alt.iloc[-1]), alt.index[-1]
    r_now = rate if np.isfinite(rate) else 1.5 / DAYS_PER_MONTH
    fit = solar_fit()
    f_now = fit[2] if fit else 120.0

    def r_at(f: float) -> float:
        """Decay at the current altitude for flux f, scaled from today's measured drag."""
        if fit is None:
            return r_now * f / f_now
        slope, intercept, _ = fit
        return r_now * decay_at_flux(f, slope, intercept) / decay_at_flux(f_now, slope, intercept)

    custom = st.slider("Your solar activity (F10.7, sfu)", 60, 250, int(round(f_now)), 5,
                       help=f"Latest 81-day mean: {f_now:.0f} sfu. Solar minimum is about 70, a strong maximum 190+.")
    scen = {f"Now ({f_now:.0f} sfu)": f_now, **SOLAR_SCENARIOS, f"Your choice ({custom} sfu)": float(custom)}
    params = {k: (r_at(f), scale_height_km(f)) for k, f in scen.items()}
    tbl = lifetime_table(now_km, now, params)
    yours = tbl[tbl["scenario"] == f"Your choice ({custom} sfu)"].set_index("altitude_km")
    if not {350.0, 200.0} <= set(yours.index):
        st.warning("The station is already below 350 km in this data; the lifetime estimate needs a higher start.")
        return
    readouts([("Altitude now", f"{now_km:.1f}", "km", f"{now:%d %b %Y}", "orbit"),
              ("Drag at your flux", f"{params[f'Your choice ({custom} sfu)'][0] * DAYS_PER_MONTH:.2f}", "km/month",
               f"today: {r_now * DAYS_PER_MONTH:.2f}", "burn"),
              ("Down to 350 km", f"{yours.loc[350.0, 'months']:.0f}", "months",
               f"{yours.loc[350.0, 'date']:%b %Y}", ""),
              ("Down to 200 km", f"{yours.loc[200.0, 'months']:.0f}", "months",
               f"{yours.loc[200.0, 'date']:%b %Y}, re-entry within days", "alert")])
    horizon = int(max(tbl["days"].replace(np.inf, np.nan).max(), 365) * 1.05)
    fig = go.Figure()
    colors = [ORBIT, FIT, SAND, ALERT, LILAC]
    for (name_, (r_, h_)), col in zip(params.items(), colors):
        hp = lifetime_path(now_km, r_, h_, horizon)
        keep = np.isfinite(hp) & (hp >= 150)
        dates = now + pd.to_timedelta(np.arange(horizon + 1)[keep], unit="D")
        fig.add_trace(go.Scatter(x=dates, y=hp[keep], name=name_,
                                 line=dict(color=col, width=2.6 if name_.startswith("Your") else 1.6,
                                           dash=None if name_.startswith(("Your", "Now")) else "dot")))
    for lvl in LIFETIME_LEVELS_KM:
        fig.add_hline(y=lvl, line_dash="dot", line_color=MUTED, opacity=0.5)
    fig = style(fig, "Altitude with no more reboosts", "Altitude (km)")
    fig.update_layout(height=460)
    chart(fig)
    piv = tbl.pivot(index="altitude_km", columns="scenario", values="date").sort_index(ascending=False)
    piv = piv[list(scen)]
    st.subheader("When each altitude is reached")
    table(piv.apply(lambda col: col.dt.strftime("%b %Y")).reset_index().rename(columns={"altitude_km": "Altitude (km)"}),
          {"Altitude (km)": ".0f"}, numeric={"Altitude (km)"})
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("How it is estimated")
        st.markdown(
            "Air density rises roughly exponentially as the orbit drops, with a *scale height* H of about 50–70 km "
            "that grows with solar activity. If the station loses r₀ km a day at its current altitude h₀, then "
            "dh/dt = −r₀·e^(−(h−h₀)/H), which integrates to **h(t) = h₀ + H·ln(1 − r₀t/H)**.\n\n"
            "Today's r₀ is the drag measured between burns in this analysis period. Other solar levels scale it "
            "with the decay-rate vs F10.7 line from the Solar page" + ("" if fit else
            " (not available here, so it scales in proportion to the flux)") + ".")
    with c2:
        st.subheader("Limits")
        st.markdown(
            "- One scale height and a constant Sun for the whole descent; real flux changes month to month.\n"
            "- The ISS's attitude and solar-array angles change its drag area.\n"
            "- Below about 200 km the decay takes days and this smooth model no longer applies.\n"
            "- This is a what-if: the real station will not be left to decay. NASA plans a controlled deorbit at "
            "the end of its life.")


def compare_page() -> None:
    header("Year vs year",
           "Put any two years of the record side by side: how the altitude moved, how many reboosts it took, how "
           "strong the drag was and how active the Sun was.")
    f107 = cached_f107() if SOLAR_FILE.exists() and not is_simulated else None
    counts = alt.groupby(alt.index.year).size()
    years = [int(y) for y, n in counts.items() if n >= 120]
    if len(years) < 2:
        st.warning("At least two years with 120+ observed days are needed. Widen the analysis period.")
        return
    full = [y for y in years if counts[y] >= 300] or years
    c = st.columns([1, 1, 2])
    ya = c[0].selectbox("Year A", years, index=years.index(full[0]), key="yc_a")
    yb = c[1].selectbox("Year B", years, index=years.index(full[-1]) if full[-1] != ya else len(years) - 1, key="yc_b")
    view = c[2].segmented_control("Show", ["Altitude", "Change since 1 Jan"], default="Altitude", key="yc_view") \
        or "Altitude"
    col = "altitude_km" if view == "Altitude" else "change_km"
    fig = go.Figure()
    for y, colr in ((ya, ORBIT), (yb, BURN)):
        prof = year_profile(alt, y)
        fig.add_trace(go.Scatter(x=prof["day_of_year"], y=prof[col], name=str(y), line=dict(color=colr, width=1.8),
                                 customdata=prof["date"], hovertemplate="%{customdata|%d %b %Y}<br>%{y:.2f} km<extra></extra>"))
        ev = events[pd.to_datetime(events["end_date"]).dt.year == y] if len(events) else events
        if len(ev):
            d = pd.to_datetime(ev["end_date"])
            yv = prof.set_index("date")[col].reindex(d, method="nearest") if len(prof) else []
            fig.add_trace(go.Scatter(x=d.dt.day_of_year, y=yv, mode="markers", name=f"{y} reboosts",
                                     marker=dict(color=colr, symbol="triangle-up", size=9, line=dict(color=PAPER, width=0.8)),
                                     showlegend=False, hoverinfo="skip"))
    month_starts = pd.date_range("2025-01-01", periods=12, freq="MS")
    fig = style(fig, f"{ya} and {yb}, day by day", "Altitude (km)" if col == "altitude_km" else "Change since 1 Jan (km)",
                "Month")
    fig.update_xaxes(tickvals=month_starts.day_of_year, ticktext=month_starts.strftime("%b"))
    fig.update_layout(height=440)
    chart(fig)
    sa, sb = (year_stats(alt, events, intervals, y, f107) for y in (ya, yb))
    rows = [("Mean altitude (km)", "mean_km", ".1f"), ("Lowest (km)", "min_km", ".1f"), ("Highest (km)", "max_km", ".1f"),
            ("Net change over the year (km)", "net_change_km", "+.1f"), ("Reboosts", "reboosts", "d"),
            ("Altitude added by reboosts (km)", "total_raise_km", ".1f"),
            ("Drag between burns (km/month)", "decay_km_per_month", ".2f"),
            ("Mean F10.7 (sfu)", "mean_f107_sfu", ".0f"), ("Observed days", "days", "d")]
    out = pd.DataFrame([[label, fmt(sa[k], f), fmt(sb[k], f),
                         fmt(sb[k] - sa[k], "+" + f.lstrip("+")) if np.isfinite(sa[k]) and np.isfinite(sb[k]) else "n/a"]
                        for label, k, f in rows], columns=["", str(ya), str(yb), f"{yb} − {ya}"])
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.subheader("In numbers")
        table(out, numeric=set())
    with c2:
        st.subheader("What changed")
        notes = []
        if np.isfinite(sa["decay_km_per_month"]) and np.isfinite(sb["decay_km_per_month"]):
            ratio = sb["decay_km_per_month"] / sa["decay_km_per_month"]
            notes.append(f"Drag in {yb} was **{ratio:.1f}×** that of {ya} "
                         f"({sb['decay_km_per_month']:.2f} vs {sa['decay_km_per_month']:.2f} km/month).")
        notes.append(f"{yb} needed **{sb['reboosts']}** reboosts against **{sa['reboosts']}** in {ya}.")
        if np.isfinite(sa["mean_f107_sfu"]) and np.isfinite(sb["mean_f107_sfu"]):
            more = "more" if sb["mean_f107_sfu"] > sa["mean_f107_sfu"] else "less"
            notes.append(f"The Sun was {more} active in {yb} (F10.7 {sb['mean_f107_sfu']:.0f} vs "
                         f"{sa['mean_f107_sfu']:.0f} sfu): a hotter Sun means thicker air at 400 km and more drag.")
        findings(notes)
    st.subheader("Every year at a glance")
    allstats = pd.DataFrame([year_stats(alt, events, intervals, y, f107) for y in years])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=allstats["year"], y=allstats["reboosts"], name="Reboosts", marker_color=BURN, opacity=0.6),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=allstats["year"], y=allstats["decay_km_per_month"], name="Drag (km/month)",
                             mode="lines+markers", line=dict(color=ALERT, width=2.2)), secondary_y=True)
    if f107 is not None:
        fig.add_trace(go.Scatter(x=allstats["year"], y=allstats["mean_f107_sfu"] / 100, name="F10.7 / 100 sfu",
                                 mode="lines", line=dict(color=ORBIT, width=1.6, dash="dot")), secondary_y=True)
    fig = style(fig, "Reboosts, drag and solar activity by year", "Reboosts", "Year")
    fig.update_yaxes(title_text="km/month  ·  F10.7 / 100", secondary_y=True, showgrid=False, rangemode="tozero")
    chart(fig)
    st.download_button("Download yearly summary (CSV)", csv_bytes(allstats), "orbitwatch_yearly_summary.csv", "text/csv")


PAGES = {
    "Overview": st.Page(overview, title="Overview", default=True),
    "Data": st.Page(data_page, title="Data", url_path="data"),
    "Reboosts": st.Page(reboost_decay_page, title="Reboosts & drag", url_path="reboosts"),
    "Solar": st.Page(solar_page, title="Solar activity", url_path="solar"),
    "Compare": st.Page(compare_page, title="Year vs year", url_path="year-vs-year"),
    "Stationarity": st.Page(stationarity_page, title="Stationarity", url_path="stationarity"),
    "Models": st.Page(models_page, title="Classical models", url_path="models"),
    "Advanced": st.Page(advanced_page, title="Advanced models", url_path="advanced-models"),
    "Future": st.Page(future_page, title="Future forecast", url_path="future-forecast"),
    "Forecast": st.Page(forecast_page, title="Next reboost", url_path="next-reboost"),
    "Planner": st.Page(planner_page, title="Reboost planner", url_path="reboost-planner"),
    "Lifetime": st.Page(lifetime_page, title="Orbit lifetime", url_path="orbit-lifetime"),
    "Insights": st.Page(insights_page, title="Insights", url_path="insights"),
    "Findings": st.Page(findings_page, title="Findings", url_path="findings"),
    "About": st.Page(about_page, title="About", url_path="about"),
}
NAV = {"": [PAGES["Overview"]],
       "Explore": [PAGES[k] for k in ("Data", "Reboosts", "Solar", "Compare")],
       "Analyse": [PAGES[k] for k in ("Stationarity", "Models", "Advanced")],
       "Forecast": [PAGES[k] for k in ("Future", "Forecast")],
       "Plan": [PAGES[k] for k in ("Planner", "Lifetime", "Insights")],
       "Results": [PAGES[k] for k in ("Findings", "About")]}
st.navigation(NAV, position="top").run()
footer([f"{TITLE}: {SUBTITLE}", "Daksh Batra (S24CSEU1762). Time Series Analysis, School of Computer Science "
               "Engineering and Technology, 2026–27.",
        "Orbital data: Space-Track.org via CelesTrak and IAU CPS SatChecker. Solar flux: LASP LISIRD."])
