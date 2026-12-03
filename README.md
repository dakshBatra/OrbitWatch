# OrbitWatch
*Forecasting the ISS Altitude Sawtooth with Classical, Machine-Learning and Deep-Learning Models*

**Author:** Daksh Batra (S24CSEU1762)  
Time Series Analysis (CSET 369) · final project (Milestones 1–3)

> *Picture a ball rolling down a long, gentle slope, with someone carrying it back up every few weeks. That is
> the space station's altitude: drag pulls it down, reboost burns lift it up. OrbitWatch measures the slope,
> learns when the lifts happen, forecasts where the station will be a year from now, and turns that into
> reboost plans.*

---

## 1. Introduction
OrbitWatch is a time series study of one unusual signal: the altitude of the International Space Station.
Like any series it has a **trend**, **seasonality**, **cycles** and **noise**, but here each part has a
physical cause, which makes it a good test of forecasting methods applied to **spaceflight operations**.

At about 420 km the station still brushes the top of the atmosphere. That faint drag costs it a kilometre or
more every month, so every few weeks a docked vehicle fires its engines and pushes the station back up. Plotted
over time, the altitude is a **sawtooth**: slow slides down, sudden steps up. How steep the slides are depends
on the Sun, which heats and thickens the upper atmosphere over its 11-year cycle.

The project has three parts: **measure** (drag, reboosts, solar link), **forecast** (23 models scored on the
same held-out year) and **plan** (a reboost planner, an orbit-lifetime estimator and a year-vs-year comparison).

## 2. Problem statement
A single trend line or one smooth forecasting model cannot represent a series built from **two processes**:

| Process | Nature | What drives it |
|---|---|---|
| Orbital decay | continuous, slowly varying slope | atmospheric density, which follows solar activity (~11-year cycle) |
| Reboost | discrete, sudden positive jump | operational decisions: altitude targets, vehicle traffic, debris avoidance |

**Approach:** model the two parts separately (a **hybrid** model), combine them, and compare the result with
classical baselines on a chronological train/test split.

**Why it matters:** the same drag physics affects every low-Earth-orbit satellite. Decay variability matters for
orbit lifetime, fuel budgeting and collision-avoidance planning. **Stakeholders:** orbital-mechanics students and
researchers, small-satellite operators, space-weather analysts, educators. **Out of scope:** predicting NASA's
official maneuver schedule.

## 3. Objectives
1. Build a clean, time-indexed daily ISS altitude series (≥ 500 points) and report its quality.
2. Detect candidate reboost events automatically (threshold rule; optional change-point detection).
3. Estimate the decay rate between events; compare it with the ~2 km/month reference (a reference, not a constant).
4. Analyse intervals between events; estimate P(event within 7 / 14 / 30 days).
5. Check stationarity, fit AR, MA, ARMA, ARIMA, SARIMA, Holt-Winters, ARIMAX, SARIMAX, VARIMA, Prophet, AutoTS
   and the hybrid model on weekly data; compare with MAE, RMSE, MAPE.
6. Relate decay rate to F10.7 solar radio flux.
7. Provide charts, downloads and a summary report, with every limitation stated.
8. Turn the measurements into planning tools: a reboost what-if planner, an orbit-lifetime estimate with no
   reboosts under different solar activity, and a year-vs-year comparison.

## 4. Methodology
```
TLE history / CSV ─► altitude ─► clean ─► daily mean ─► EDA ─► candidate reboosts ─┬─► Part A: decay per interval ──┐
                     a=(μ/n²)^⅓   range,    gaps stay                Δh > threshold    │                                ├─► hybrid forecast
                     h=a−R        dedupe    NaN                      (+ PELT option)   └─► Part B: event intervals ─────┘   vs ARIMA / Holt /
                                                                                                                         linear / persistence
```

**4.1 Altitude.** For every element set, Kepler's third law gives the semi-major axis from the mean motion *n*:
`n_rad = n_rev/day × 2π / 86400`, `a = (μ / n_rad²)^(1/3)` with μ = 398600.4418 km³/s², and
`h = a − 6378.137 km` (WGS-84 equatorial radius). Perigee/apogee use `a(1 ∓ e)`.

**4.2 Cleaning.** Invalid timestamps/values are dropped and counted; altitudes outside 300–500 km are dropped
(bad element sets); duplicate epochs keep the first record; observations are averaged per UTC day. Missing
days stay **NaN**: they are interpolated only where a method needs a gap-free series (decomposition,
ADF/KPSS, Holt, ARIMA), and the app says so each time.

**4.3 Candidate reboosts.** `Δh_t = h_t − h_prev` (previous observed day). A day with `Δh_t > threshold`
(default 0.5 km) is flagged. Flags within 3 days merge into one event (a burn often spans two daily means).
Events smaller than the minimum magnitude are dropped. **Score** = jump / (1.4826 × MAD of daily changes).
Optional: **PELT** change-point detection (`ruptures`, L2 cost, penalty `2 ln(n) σ²`) on the daily-change series.

**4.4 Part A — decay model.** For each interval between events (excluding 1 day either side of a maneuver),
ordinary least squares `h = a + b·t`. Decay = `−b` km/day; × 30.44 = km/month. R² and RMSE are reported.
Flags: `ok`, `net rise` (b > 0), `low R2` (< 0.5), `short` (< 14 days). The hybrid model uses the
**time-weighted mean** decay of the `ok` intervals, i.e. total altitude lost / total time.

**4.5 Part B — event model.** Intervals `T_i` between consecutive event dates. With `e` = days since the last
event, the conditional empirical probability is
`P(T ≤ e + h | T > e) = #{T_i ∈ (e, e+h]} / #{T_i > e}`. The naive forecast is *last event + median interval*.
The likely window is the 10th–90th percentile of intervals longer than `e`. With fewer than 5 intervals, results
are labelled *illustrative* and no probability is shown.

**4.6 Hybrid forecast.** 500 Monte Carlo paths: the decay line (Part A) plus jumps placed by resampling
historical intervals (the first one conditional on `T > e`) and jump sizes (Part B). The mean path is the point
forecast, and the 10th–90th percentiles give an 80 % band. Two reference lines are also drawn:
- the **no-reboost continuation**, a counterfactual that shows decay alone;
- a **hypothetical scenario** with reboosts at the median interval and of median size, always labelled hypothetical.

**4.7 Milestone 2: classical models, Prophet and AutoTS** (`src/modelling.py`, `src/library_models.py`).
- **Modelling series:** Sunday-ending weekly mean altitude from 2016 (564 weeks; 7 empty weeks time-interpolated,
  none in the test year) and weekly mean F10.7. Weekly means cut TLE noise and make a 52-week season fittable.
- **Split:** train to 2025-10-19 (512 weeks), test = the last 52 weeks, one forecast origin, never shuffled.
  Errors count observed weeks only.
- **EDA (guideline 1):** robust z-score anomalies (|z| > 3.5, nothing removed), Jarque-Bera, Ljung-Box, t-test for
  drift, Kruskal-Wallis by month, seasonal/trend strength (Wang, Smith & Hyndman), F10.7 correlation.
- **Stationarity (guideline 2):** ADF + KPSS on level, first difference and seasonal difference ⇒ d = 1, D = 0;
  F10.7 is also I(1). ACF/PACF of the weekly change give the candidate orders.
- **Models (guideline 3):**

| Model | Fitted on | Selection |
|---|---|---|
| AR(p), MA(q), ARMA(p,q) | weekly change, with constant; integrated back to km | p, q = 1…8 (AR, MA), 1…4 (ARMA) by AIC |
| ARIMA(p,1,q) | level, no drift (mean change not significant) | p, q = 0…4 by AIC |
| SARIMA(p,1,q)(P,0,Q)₅₂ | level | ARIMA (p,q); P, Q ∈ {0,1}, not both 0, by AIC |
| Holt-Winters | level | damped additive trend, additive 52-week season, parameters by MLE |
| ARIMAX / SARIMAX | level + weekly F10.7 | ARIMA / SARIMA order; test-year F10.7 is the observed value (best case) |
| VARIMA | Δ altitude, Δ F10.7 | VARMA (p,q) ∈ {(1,0),(2,0),(4,0),(1,1)} by AIC |
| Persistence, Linear trend, Hybrid, Decay only | baselines from Milestone 1 | — |

- **Prophet (guideline 4):** piecewise-linear trend with changepoints + yearly seasonality, 80 % interval.
- **AutoTS (guideline 5):** `model_list="fast"`, `transformer_list="fast"`, 5 generations, 2 backward validations,
  no ensemble, seed 42, on the same preprocessed weekly training series.
- **Metrics:** `MAE = mean|y−ŷ|`, `RMSE = √mean(y−ŷ)²`, `MAPE = 100·mean|y−ŷ|/|y|`; plus AIC and the residual
  Ljung-Box p-value per model. MAPE is tiny for altitude (~418 km denominator), so RMSE ranks the models.
- **Event detection precision/recall** are not reported: there is no verified list of maneuvers (ground truth).
- The Milestone 1 daily comparison (`compare_models` in `src/evaluation.py`) is kept and still tested.

**4.8 Solar analysis.** Mean F10.7 over each reliable decay interval is compared with that interval's decay rate,
using Pearson r and Spearman ρ (with p-values). This is correlation, not causation.

## 5. System architecture
`app.py` only draws pages and calls functions. All calculations live in `src/` and are covered by tests.

| Module | Responsibility |
|---|---|
| `src/data_loader.py` | read Space-Track/TLE/altitude/x-y-z files, altitude from mean motion |
| `src/preprocessing.py` | validation, cleaning report, daily aggregation, labelled interpolation |
| `src/eda.py` | daily change, rolling stats, decomposition, yearly summary |
| `src/reboost_detection.py` | threshold detector, optional PELT detector, method comparison |
| `src/decay_model.py` | per-interval regression, decay statistics, pooled rate |
| `src/reboost_forecast.py` | interval statistics, conditional probabilities, hybrid Monte Carlo paths |
| `src/evaluation.py` | daily split, ADF/KPSS, ACF/PACF, metrics, hybrid forecast, Milestone 1 daily comparison |
| `src/modelling.py` | Milestone 2: weekly series, EDA tests, AR … VARIMA with AIC selection, baselines |
| `src/library_models.py` | Milestone 2: Prophet forecast, AutoTS search |
| `src/solar_analysis.py` | load F10.7, merge with intervals, correlations |
| `src/simulation.py` | seeded **simulated** demo series (labelled, never presented as real) |
| `src/planning.py` | OrbitWatch planning tools: reboost what-if paths and automatic burn schedules, orbit lifetime with no reboosts (exponential-atmosphere model), year-vs-year statistics |

## 6. Dataset
See **[data/README.md](data/README.md)** for sources and download steps.

| Attribute | Value |
|---|---|
| Main file | `data/iss_25544_tle_history.csv`: ISS (NORAD 25544) TLE history from the IAU CPS SatChecker archive (copies of Space-Track and CelesTrak element sets) |
| Raw time index | `EPOCH` (UTC), irregular, ~5 element sets per day |
| Analysis frequency | daily UTC mean; missing days kept as gaps |
| Period | file: 1998-11-23 → 2026-10-18; default analysis period **2016-01-01 → 2026-10-18** (3,944 days, 3,776 observed, 168 missing) |
| Primary variable | `altitude_km` (mean altitude from `MEAN_MOTION`) |
| Extra variables | `perigee_km`, `apogee_km`, `n_obs` |
| Solar file | `data/external/f107_daily.csv`: daily F10.7 (LASP LISIRD / Penticton) |
| Format | CSV |

**Cleaned daily data dictionary:** `date` (UTC day, index) · `altitude_km`, `perigee_km`, `apogee_km` (km, float)
· `n_obs` (valid element sets that day; 0 = missing).

**Sample upload schema** (altitude CSV): `date,altitude_km` → `2024-01-01,418.92`. A position CSV needs
`timestamp,x_km,y_km,z_km` in **geocentric km**; altitude = √(x²+y²+z²) − 6371 km.

## 7. Installation
Python 3.10–3.14. Open the `OrbitWatch` folder in VS Code (**File → Open Folder**), then **Terminal → New Terminal**:

```bash
python -m venv .venv
```
| Shell | Activate |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In VS Code
also pick the interpreter: **Ctrl+Shift+P → Python: Select Interpreter → .venv**.

```bash
pip install -r requirements.txt
pip install ruptures        # optional: change-point detection
```

## 8. Running
```bash
streamlit run app.py
```
The browser opens at <http://localhost:8501> (8502 etc. if that port is busy). Stop with **Ctrl+C** in the terminal.
- **Your own CSV:** sidebar → *Source* → **Upload a file**.
- **Demo without data:** sidebar → **Simulated demo**. It is labelled *SIMULATED DATA* everywhere.
- **Real data:** `python scripts/download_data.py` (no login).
- **Milestone 2 run:** `python scripts/run_milestone2.py` writes every table, `figures/*.png` for the slides and
  `results.pkl` to `reports/milestone2/` (add `--skip-autots` for a quick run). With `results.pkl` present the
  Milestone 2 pages open instantly; without it they fit the models live (a few minutes).
- **One click in VS Code:** open `scripts/setup_and_run_milestone2.py` and press ▷ Run (install, tests, models).
- **Milestone 3 run:** `python scripts/run_milestone3.py` tunes and fits LSTM, GRU, PatchTST, XGBoost, tuned
  Prophet, AR-GARCH and VAR (10–20 min on a laptop CPU) and writes tables, `figures/fig7…fig14` and `results.pkl`
  to `reports/milestone3/`. `--only XGBoost,VAR` runs a subset. One click: open
  `scripts/setup_and_run_milestone3.py` → **Run → Run Without Debugging** (it repairs a pip-less venv with
  `ensurepip`, installs requirements, checks every library imports, runs the tests, then the models).
- **Tests:** `pytest` (the PyTorch / XGBoost / arch tests skip themselves if a library is missing).

## 9. App pages
Fifteen pages, grouped in the top menu as **Explore → Analyse → Forecast → Plan → Results**. Data source and
settings sit in the sidebar, which opens from the arrow at the top left.

| Menu | Page | Contents |
|---|---|---|
| Overview | Overview | the real altitude sawtooth of the last two years above Earth's limb, the main finding, key readings, the questions answered, the method steps |
| Explore | Data | *Dataset*: source and links, licence, time index, period, volume, quality notes, data dictionary, altitude formula · *Daily record*: readings, altitude plot, cleaning report, snapshot, missing data, daily change, rolling stats, histograms, seasonality, decomposition, downloads · *Weekly series*: unusual weeks, distributions, F10.7, descriptive statistics |
| Explore | Reboosts & drag | candidate reboosts with change-point second opinion; a decay line per interval, decay statistics against 2 km/month |
| Explore | Solar activity | decay rate against F10.7, correlation, time plot |
| Explore | Year vs year | **new** · overlay any two years day by day (altitude or change since 1 January) with their reboosts; side-by-side numbers (mean, lowest, net change, reboosts, altitude added, drag, F10.7) and a plain-language summary; every year at a glance; CSV download |
| Analyse | Stationarity | preparing the weekly series and the split; ADF/KPSS with the d/D decision; ACF/PACF; assumption tests; each model's assumptions, parameter selection and why it suits the ISS |
| Analyse | Classical models | comparison table (RMSE, MAE, MAPE, AIC, Ljung-Box) and metric chart, forecast plots and an every-model grid, residual diagnostics, Prophet, AutoTS |
| Analyse | Advanced models | Milestone 3: every model of both milestones ranked by RMSE/MAE/MAPE, forecast overlays with 95 % bands, tuning (default vs tuned, full grids), neural-network training curves, AR-GARCH volatility and VAR Granger/impulse response, Diebold–Mariano significance, how each model works |
| Forecast | Future forecast | refit on every week and forecast up to a year ahead with tuned XGBoost or a classical model, with an empirical band |
| Forecast | Next reboost | chance of a reboost within 7/14/30 days, gap histogram, hybrid altitude forecast |
| Plan | Reboost planner | **new** · choose a floor, burn size, drag and plan length; burns scheduled automatically or picked by hand; planned path against the floor, days under it, burns a year needed, bigger-vs-more-burns table, CSV download |
| Plan | Orbit lifetime | **new** · what if reboosts stopped today: altitude path with an exponential atmosphere, h(t) = h₀ + H·ln(1 − r₀t/H), under solar minimum, average, maximum and a chosen F10.7; dates for 380 → 200 km |
| Plan | Insights | reboost early warning (altitude floor + planning lead time), key findings, error by horizon, reboost vs quiet weeks, yearly volatility vs solar flux, stakeholders, limitations, challenges, future scope |
| Results | Findings | key findings, conclusion, limitations, next steps, how each question was answered, Markdown summary |
| Results | About | background (trend, seasonality, cycle, residual in the ISS record), motivation, scope and stakeholders, objectives with results, existing approaches and feasibility, challenges, author, references |

**Design.** Light report pages with one dark hero. Colours carry one meaning everywhere: cobalt = observed
altitude, amber = reboost burns, teal = classical models, violet = Prophet and AutoTS, red = counterfactuals and
warnings. IBM Plex Sans throughout, with the condensed cut for titles and figures. The look lives in `ui.py` and
`assets/style.css`, separate from the analysis.

## 10. Results with the real data (weekly series, 2016-01-03 → 2026-10-18)
Computed from the project data; they change if the data or settings change. The full model table comes from
`python scripts/run_milestone2.py` (`reports/milestone2/model_comparison.csv`).

| Item | Result |
|---|---|
| Weekly series | 564 weeks, mean 413.7 km, SD 6.2 km; 29 unusual weeks (26 reboost rises, 3 fast drops) |
| Weekly change | skew 1.26, Jarque-Bera p < 0.001 (not normal); Ljung-Box Q(10) = 44.4, p < 0.001 |
| Seasonality | seasonal strength 0.11, trend strength 0.97; Kruskal-Wallis by month p = 0.10 |
| Stationarity | level non-stationary (ADF −1.35), first difference stationary (ADF −11.05) ⇒ d = 1, D = 0 |
| F10.7 | r = 0.40 with the level, r = −0.04 with the weekly change |
| Baselines, test RMSE (km) | hybrid 1.18 · persistence 1.45 · linear trend 3.29 · decay only 9.89 |
| Decay (training) | 0.045 km/day (1.35 km/month); mean reboost 1.72 km over 93 training events |

### Milestone 3 results (test year 2025-10-26 → 2026-10-18, `reports/milestone3/`)
| Model | Phase | RMSE (km) | MAE (km) | MAPE (%) |
|---|---|---|---|---|
| XGBoost | 3 | 1.017 | 0.813 | 0.194 |
| Hybrid (M1 model) | 2 | 1.177 | 0.907 | 0.216 |
| VAR | 3 | 1.233 | 0.942 | 0.224 |
| VARIMA | 2 | 1.287 | 0.953 | 0.227 |
| Persistence | 2 | 1.446 | 1.108 | 0.264 |
| PatchTST | 3 | 1.834 | 1.528 | 0.364 |
| Ensemble (top 3) | 3 | 2.023 | 1.737 | 0.413 |
| LSTM | 3 | 2.508 | 2.192 | 0.522 |
| AR-GARCH | 3 | 2.665 | 2.355 | 0.561 |
| GRU | 3 | 2.731 | 2.442 | 0.581 |
| Prophet (tuned) | 3 | 3.144 | 2.971 | 0.708 |

- **XGBoost** (tuned: 8 lags, depth 5, lr 0.1) is best of all 23 models, 21 % below VARIMA; better than persistence
  (Diebold–Mariano p = 0.036) but not significantly better than VAR (p = 0.078).
- **VAR(12)**: past F10.7 Granger-causes the weekly altitude change (p < 0.001). **AR(4)-EGARCH(1,1)**: volatility rose
  7.6× from 2018 to 2024 with the solar cycle (ARCH-LM p < 0.001).
- **LSTM / GRU** learned post-reboost decay and **PatchTST** extrapolated the late-2025 rise; none beat persistence.
- Report: `reports/OrbitWatch_Final_Report.docx` / `.pdf` (IEEE, 7 pages with the appendix). Slides:
  `reports/OrbitWatch_Final_Presentation.pptx` (16 slides, with speaker notes).
- Viva and live demo: `reports/VIVA_AND_DEMO_GUIDE.md` (10–12 minute demo, likely questions with answers).

## 11. Limitations
- TLE-derived mean altitude has a small, nearly constant bias. Use it for changes, not as an absolute GPS altitude.
- Real trajectory data needs the right frame, units, time system and provenance. NASA's public trajectory file
  is a ~15-day **prediction**, not a record of past reboosts.
- Daily means spread a burn over 1–2 days, and bad element sets can mimic jumps. Detections are **candidates**.
- Decay depends on solar activity, attitude and configuration, so ~2 km/month is only a reference.
- The event model assumes future intervals resemble past ones. Real reboosts follow mission planning.
  No output is an official NASA schedule.
- The hybrid band assumes past jump sizes and intervals stay representative.

## 12. Milestone 3: advanced models
Code: `src/advanced_models.py` (models, tuning, Diebold–Mariano), `src/insights.py` (findings, alert),
`scripts/run_milestone3.py` (runs everything), `tests/test_advanced_models.py`.

| Guideline item | Model | How it is built here |
|---|---|---|
| RNN | LSTM, GRU (PyTorch) | window of weekly changes → all 52 future weeks at once (direct multi-horizon), as offsets from the last level |
| XGBoost | gradient-boosted trees | lags of the weekly change, rolling mean/SD, week of year; recursive one-week-at-a-time forecast |
| Prophet | tuned Prophet | changepoint / seasonality priors and changepoint range chosen by validation, compared with the M2 default |
| ARCH/GARCH/VAR | AR-GARCH (arch), VAR (statsmodels) | GARCH family + AR mean picked by BIC, simulated 95 % band; VAR on Δ[altitude, F10.7], lag by AIC, Granger + IRF |
| Transformer | PatchTST | RevIN → patches of weeks as tokens → Transformer encoder → 52-week head |
| Ensemble | top 3 by validation | mean of the three advanced models with the lowest validation RMSE |

**Fair comparison.** Same 512 training / 52 test weeks as Milestone 2. Hyperparameters are tuned by rolling-origin
validation *inside* the training weeks (two 52-week folds); the test year is used once. Neural nets use early
stopping and the average of three seeds. Diebold–Mariano tests check whether differences are significant.

## 13. Project structure
```
OrbitWatch/
├── app.py                    Streamlit pages (UI only)
├── ui.py                     theme, page header, readouts, hero trace, chart template
├── assets/style.css          visual design tokens and styles
├── requirements.txt          dependencies (ruptures optional)
├── pytest.ini
├── .streamlit/config.toml    dark navy theme
├── data/                     README.md + your data files (not committed)
│   └── external/             solar-activity files
├── src/                      all calculations (see §5)
├── scripts/download_data.py  fetches ISS TLE history + solar data
├── scripts/run_milestone2.py runs every Milestone 2 model, saves tables to reports/milestone2/
├── scripts/run_milestone3.py tunes and runs every Milestone 3 model, saves to reports/milestone3/
├── scripts/make_planning_figure.py  report Fig. 10 / slide 14 (planning tools)
├── scripts/make_synopsis.py  builds the project synopsis (DOCX; needs python-docx)
├── src/advanced_models.py    LSTM, GRU, PatchTST, XGBoost, tuned Prophet, AR-GARCH, VAR, Diebold–Mariano
├── src/insights.py           error by horizon / regime, reboost early warning, key findings
├── src/planning.py           reboost planner, orbit lifetime, year-vs-year statistics
├── tests/                    pytest tests for every module
└── reports/                  exported figures / slides
```

## 14. Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` not recognized | activate `.venv` first, or run `python -m streamlit run app.py` |
| "statsmodels is not installed" in the app | `pip install -r requirements.txt` with `.venv` active, then restart the app |
| statsmodels import error mentioning pandas | upgrade: `pip install -U "statsmodels>=0.14.6"` (older versions break with pandas 3) |
| `ModuleNotFoundError: src` | run commands from the project root folder |
| "Connection error" in the browser | the app stopped; run `streamlit run app.py` again and use the URL it prints |
| "No time column found" | the CSV needs `EPOCH`/`date`/`timestamp`; check it is not an HTML login page |
| Models page is slow the first time | SARIMA/SARIMAX with a 52-week season take a few minutes; results are cached afterwards. AutoTS runs only when you press its button |
| Prophet or AutoTS "not installed" | `pip install -r requirements.txt` with `.venv` active |
| Change-point section says ruptures missing | optional: `pip install ruptures` |
| `No module named pip` | the venv was made without pip (e.g. by uv): `python -m ensurepip --upgrade`, or just run `scripts/setup_and_run_milestone3.py` |
| Advanced models page says "No Milestone 3 results yet" | run `scripts/setup_and_run_milestone3.py` once (10–20 min) |
| Running under the debugger is slow or stops on `SystemExit` | use **Run → Run Without Debugging** (Ctrl+F5) |

## 15. Viva preparation
- **Why not one ARIMA model?** The series mixes continuous drift and discrete jumps. One model either smooths
  the jumps away or treats them as noise. The hybrid model estimates each part with its own physics.
- **Why d = 1?** ADF cannot reject a unit root for the level, but rejects it strongly for the first difference;
  KPSS agrees.
- **How is the ARIMA order chosen?** AIC over p, q ∈ {0, 1, 2} on the training data only, supported by the ACF/PACF.
- **Why time-weighted mean decay in the hybrid?** Over the long run, altitude gained by reboosts
  (mean jump / mean interval) balances the altitude lost by drag. Total loss / total time is the matching estimate.
- **Is every jump a reboost?** No, it is a candidate. Bad element sets and data gaps can mimic jumps.
- **Why is the hybrid not the best on RMSE?** Point forecasts of a sawtooth cannot know the phase of future
  jumps. Persistence wins on a station held near a target altitude. We report this rather than tune it away.
- **What does F10.7 show?** Strong positive correlation with decay rate (ρ ≈ 0.88): more solar flux, more drag.
  It is not proof of causation.
- **What is SIMULATED data for?** Only to demo the app without files. It is labelled everywhere and never used in results.
