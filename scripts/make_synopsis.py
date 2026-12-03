"""Build the OrbitWatch project synopsis (DOCX) for submission.

    pip install python-docx
    python scripts/make_synopsis.py [output.docx]

All numbers are those of the saved Milestone 2/3 runs and reports/milestone3/planning_tools.csv.
"""
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "OrbitWatch_Project_Synopsis.docx"
NAVY = RGBColor(0x0B, 0x1D, 0x3A)
GREY = RGBColor(0x5A, 0x66, 0x78)

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(1.7)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.08
for name, size in (("Heading 1", 13), ("Heading 2", 11.5)):
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    rfonts = st.element.rPr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); st.element.rPr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = NAVY
    st.paragraph_format.space_before = Pt(10 if name == "Heading 1" else 6)
    st.paragraph_format.space_after = Pt(3)
    st.paragraph_format.keep_with_next = True


def para(text: str = "", bold_lead: str | None = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, italic=False,
         color=None, after=None):
    p = doc.add_paragraph()
    p.alignment = align
    if bold_lead:
        r = p.add_run(bold_lead + " "); r.bold = True
        if size: r.font.size = Pt(size)
    r = p.add_run(text); r.italic = italic
    if size: r.font.size = Pt(size)
    if color: r.font.color.rgb = color
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def bullets(items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2)
        if isinstance(it, tuple):
            r = p.add_run(it[0] + " "); r.bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def table(rows, widths, header=True, size=9.5):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j])
            c.text = ""
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val)); r.font.size = Pt(size)
            if header and i == 0:
                r.bold = True; r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); shade(c, "0B1D3A")
            elif i % 2 == 0:
                shade(c, "EEF2F8")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def caption(text):
    p = para(text, align=WD_ALIGN_PARAGRAPH.CENTER, size=9, italic=True, color=GREY, after=6)
    return p


# ---------------------------------------------------------------- title block ----
p = para("PROJECT SYNOPSIS", align=WD_ALIGN_PARAGRAPH.CENTER, size=10, color=GREY, after=2)
p.runs[0].bold = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("OrbitWatch"); r.bold = True; r.font.size = Pt(26); r.font.color.rgb = NAVY
p.paragraph_format.space_after = Pt(0)
p = para("Forecasting the ISS Altitude Sawtooth with Classical, Machine-Learning and Deep-Learning Models",
         align=WD_ALIGN_PARAGRAPH.CENTER, size=13, after=8)
p.runs[0].bold = True
for line, sz, b in (("Daksh Batra  ·  Roll No. S24CSEU1762", 11, True),
                    ("CSET 369 Time Series Analysis  ·  Final Project, 2026–27 Odd Semester", 10, False),
                    ("School of Computer Science Engineering and Technology, Bennett University, Greater Noida", 10, False)):
    p = para(line, align=WD_ALIGN_PARAGRAPH.CENTER, size=sz, after=0); p.runs[0].bold = b
doc.add_paragraph().paragraph_format.space_after = Pt(0)

table([["Domain", "Data", "Methods", "Deliverables"],
       ["Space operations and space weather",
        "ISS (NORAD 25544) orbital element sets 2016–2026, daily F10.7 solar flux",
        "ARIMA family, Holt-Winters, VARIMA, Prophet, AutoTS, LSTM, GRU, PatchTST, XGBoost, AR-GARCH, VAR",
        "Report, slides, OrbitWatch Streamlit dashboard, tested Python code"]],
      [3.6, 4.4, 5.2, 3.4], size=9)

# ---------------------------------------------------------------- sections ----
doc.add_heading("1. Introduction", level=1)
para("A time series is a sequence of observations in time order, usually read as a trend, a seasonal pattern, "
     "longer cycles and an irregular residual. The altitude of the International Space Station (ISS) shows all four "
     "in an unusual form. At about 420 km the station still brushes the top of the atmosphere, and that faint drag "
     "costs it about 1.4 km of altitude a month. Every few weeks a docked vehicle fires its engines and raises the "
     "orbit again. Plotted over time the altitude is a sawtooth: slow slides down, sudden steps up. How steep the "
     "slides are depends on the Sun, whose 11-year cycle heats and expands the upper atmosphere.")
para("OrbitWatch studies this record with time series methods: it measures the drag, finds every reboost, compares "
     "23 forecasting approaches on the same held-out year, and turns the results into planning tools for the people "
     "who keep the station in orbit.")

doc.add_picture(str(ROOT / "reports" / "milestone2" / "figures" / "fig1_weekly_series.png"), width=Cm(12.6))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
caption("Fig. 1. Weekly mean ISS altitude, 2016–2026 (564 weeks). Drag lowers the orbit between burns; orange points "
        "are unusual weeks (|robust z| > 3.5), almost all reboosts. The 2019–2020 step is an operational raise of the whole band.")

doc.add_heading("2. Problem Statement", level=1)
para("The altitude record mixes two very different processes: continuous decay, whose rate follows solar activity, "
     "and discrete reboost jumps, which are planned operational decisions. A single trend line or one smooth model "
     "describes this poorly. Physics-based propagators (SGP4, numerical models with NRLMSISE-00 density) predict the "
     "orbit accurately for days, but they need the station's attitude and area and cannot know when the next burn will "
     "happen. The question of this project is therefore statistical:")
para("How well can models that learn only from the altitude record, and from solar activity, forecast the "
     "station's weekly altitude a year ahead; which family of models does it best; and how can the forecasts support "
     "reboost planning?", italic=True)

doc.add_heading("3. Objectives", level=1)
bullets([
    "Build a clean, time-indexed series of at least 500 points from raw orbital element sets and report its quality.",
    "Explore trend, seasonality, cycles and anomalies; test stationarity (ADF, KPSS) and choose model orders from evidence.",
    "Detect reboost events automatically and estimate the drag-only decay rate between them; relate it to F10.7.",
    "Fit and compare classical models (AR, MA, ARMA, ARIMA, SARIMA, Holt-Winters, ARIMAX, SARIMAX, VARIMA), Prophet "
    "and an AutoTS search on one held-out year.",
    "Implement and tune advanced models (LSTM, GRU, PatchTST transformer, XGBoost, tuned Prophet, AR-GARCH, VAR) "
    "without touching the test year, and test whether differences are significant (Diebold–Mariano).",
    "Turn the results into decisions: a reboost early warning, a reboost planner, an orbit-lifetime estimate and a "
    "year-vs-year comparison, served by the OrbitWatch dashboard.",
], style="List Number")

doc.add_heading("4. Dataset", level=1)
table([["Attribute", "Details"],
       ["Primary source", "ISS (ZARYA), NORAD 25544 element-set history, IAU CPS SatChecker archive (copies of "
                          "Space-Track.org and CelesTrak): satchecker.cps.iau.org/tools/get-tle-data/?id=25544&id_type=catalog"],
       ["Covariate", "Daily F10.7 solar radio flux (Penticton), LASP LISIRD: lasp.colorado.edu/lisird/"],
       ["Raw records", "49,323 element sets, 23 Nov 1998 – 18 Oct 2026, about one every 4.6 hours (irregular)"],
       ["Derived variable", "Mean altitude from mean motion by Kepler's third law: a = (μ / n²)^(1/3), h = a − 6,378.137 km"],
       ["After cleaning", "44,118 sets (20 out-of-range, 5,185 duplicate epochs removed); 3,776 observed days of "
                          "3,944 (from 1 Jan 2016)"],
       ["Modelling series", "564 weekly means: 512 training weeks + 52 test weeks (26 Oct 2025 – 18 Oct 2026)"],
       ["Format / type", "CSV, UTC timestamps; multivariate (altitude, F10.7), continuous"]],
      [3.6, 13.0])

doc.add_heading("5. Methodology", level=1)
bullets([
    ("Preprocessing.", "Altitude from mean motion; range check (300–500 km); duplicate epochs removed; daily UTC means "
                       "with missing days kept as gaps; weekly means for modelling, 7 empty weeks interpolated but "
                       "never scored. Reboost jumps are flagged and kept, because they are real events."),
    ("Exploration and stationarity.", "Decomposition (trend strength 0.97, seasonal 0.11), ACF/PACF, Ljung–Box, "
                                      "Jarque–Bera; ADF and KPSS agree on d = 1, D = 0; ARCH-LM shows volatility "
                                      "clustering."),
    ("Reboosts and decay.", "A threshold rule (with a change-point check) finds burns; a regression line between "
                            "burns gives the drag-only decay rate (1.38 km/month, time-weighted over the record)."),
    ("Classical models.", "AR, MA, ARMA, ARIMA, SARIMA, Holt-Winters, ARIMAX/SARIMAX with F10.7 and VARIMA, orders by "
                          "AIC; Prophet, AutoTS and three baselines (persistence, linear trend, hybrid decay-plus-reboost)."),
    ("Advanced models.", "LSTM and GRU (direct 52-week output), PatchTST with RevIN, XGBoost on lags and rolling "
                         "statistics, tuned Prophet, AR-EGARCH with Student-t errors, VAR(12) with F10.7, and an "
                         "ensemble. Each choice answers a property found in the data."),
    ("Tuning and evaluation.", "Rolling-origin validation on two folds inside the training weeks; the winner is "
                               "refitted and scores the test year once. RMSE, MAE and MAPE; Diebold–Mariano tests; "
                               "error by horizon and in reboost versus quiet weeks."),
    ("Planning tools.", "Reboost early warning (drag-only path to an altitude floor), a what-if reboost planner, an "
                        "orbit-lifetime model h(t) = h₀ + H·ln(1 − r₀t/H) for an exponential atmosphere, and a "
                        "year-vs-year comparison."),
])

doc.add_heading("6. Tools and Technologies", level=1)
para("Python with pandas and NumPy; statsmodels (ARIMA family, VARIMA, VAR, tests); Prophet and AutoTS; PyTorch "
     "(LSTM, GRU, PatchTST); XGBoost; arch (GARCH); Matplotlib and Plotly; Streamlit for the 15-page OrbitWatch "
     "dashboard; pytest (71 automated tests).")

doc.add_heading("7. Key Results", level=1)
table([["Model", "Family", "Test RMSE (km)", "Note"],
       ["XGBoost (tuned)", "Machine learning", "1.017", "Best of 23 models; MAPE 0.194 %; beats persistence (DM p = 0.036)"],
       ["Hybrid decay + reboost", "Baseline (Phase 1)", "1.177", "Physical two-process model"],
       ["VAR(12) with F10.7", "Multivariate", "1.233", "Solar flux Granger-causes altitude change (p < 0.001)"],
       ["VARIMA", "Classical", "1.287", "Best classical model"],
       ["Persistence", "Baseline", "1.446", "The bar every forecast must clear"],
       ["PatchTST / LSTM / GRU", "Deep learning", "1.834 / 2.508 / 2.731", "Did not beat persistence on ~500 weekly points"]],
      [3.8, 3.2, 3.2, 6.4])
bullets([
    "XGBoost is 21% more accurate than the best classical model, but its lead over VAR is not significant (p = 0.078).",
    "Forecasts are most useful one to two months ahead; most error comes from the weeks with a reboost, which are "
    "planned decisions that no model can see in past altitude.",
    "Altitude volatility rose 7.6-fold from the 2018 solar minimum to 2024; drag in 2025 was 2.7 times that of 2016.",
    "From 419.89 km on 18 Oct 2026 the station would reach a 410 km floor in about 31 weeks without a burn, so the next "
    "reboost should be planned by 25 April 2027. Holding that floor takes about 8 burns of 2 km a year; with no "
    "reboosts at all it would fall to 200 km in about 40 months at today's solar activity.",
])

doc.add_heading("8. Expected Outcomes and Applications", level=1)
para("The project delivers a reproducible forecasting pipeline, a fair comparison of classical, machine-learning and "
     "deep-learning models on a real non-stationary series, and the OrbitWatch dashboard. It supports flight-dynamics "
     "and mission planners (when to schedule the next reboost), propellant planners (how many burns a year), "
     "space-weather analysts (how solar activity changes drag) and students choosing a forecasting method.")

doc.add_heading("9. Limitations and Future Scope", level=1)
para("One test year and one forecast origin; differences among the top models are not significant; VAR and ARIMAX "
     "use observed F10.7 (a best case); TLE-derived altitude has a small absolute bias. Future work: planned-burn and "
     "weeks-since-burn features, rolling backtests over many origins, forecast F10.7 for true ex-ante models, "
     "NRLMSISE-00 density as an input, and probabilistic deep models such as DeepAR or TFT.")

doc.add_heading("References", level=1)
refs = [
    "G. E. P. Box, G. M. Jenkins, G. C. Reinsel, and G. M. Ljung, Time Series Analysis: Forecasting and Control, 5th ed. Wiley, 2015.",
    "R. J. Hyndman and G. Athanasopoulos, Forecasting: Principles and Practice, 3rd ed. OTexts, 2021. https://otexts.com/fpp3/",
    "D. A. Vallado, P. Crawford, R. Hujsak, and T. S. Kelso, “Revisiting Spacetrack Report #3,” AIAA 2006-6753, 2006.",
    "J. M. Picone, A. E. Hedin, D. P. Drob, and A. C. Aikin, “NRLMSISE-00 empirical model of the atmosphere,” J. Geophys. Res., vol. 107, no. A12, 2002.",
    "K. F. Tapping, “The 10.7 cm solar radio flux (F10.7),” Space Weather, vol. 11, no. 7, pp. 394–406, 2013.",
    "S. Makridakis, E. Spiliotis, and V. Assimakopoulos, “Statistical and machine learning forecasting methods: Concerns and ways forward,” PLoS ONE, vol. 13, no. 3, 2018.",
    "S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural Comput., vol. 9, no. 8, pp. 1735–1780, 1997.",
    "Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, “A time series is worth 64 words: Long-term forecasting with Transformers,” ICLR, 2023.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” Proc. ACM SIGKDD, 2016, pp. 785–794.",
    "T. Bollerslev, “Generalized autoregressive conditional heteroskedasticity,” J. Econometrics, vol. 31, no. 3, pp. 307–327, 1986.",
    "F. X. Diebold and R. S. Mariano, “Comparing predictive accuracy,” J. Bus. Econ. Statist., vol. 13, no. 3, pp. 253–263, 1995.",
    "IAU CPS SatChecker, ISS (NORAD 25544) element-set history, 2026. https://satchecker.cps.iau.org; F10.7: LASP LISIRD, https://lasp.colorado.edu/lisird/",
]
for i, ref in enumerate(refs, 1):
    p = para(f"[{i}]  {ref}", align=WD_ALIGN_PARAGRAPH.LEFT, size=9, after=0)

# footer with page number
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("OrbitWatch · Project Synopsis · Daksh Batra (S24CSEU1762) · page "); r.font.size = Pt(8.5); r.font.color.rgb = GREY
fp.style.font.size = Pt(8.5)
fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
rr = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "1"; rr.append(t); fld.append(rr); fp._p.append(fld)

doc.core_properties.title = "OrbitWatch — Project Synopsis"
doc.core_properties.author = "Daksh Batra"
doc.core_properties.last_modified_by = "Daksh Batra"
OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(f"Saved {OUT}")
