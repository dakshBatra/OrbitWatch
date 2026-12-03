"""Build a printable source-code listing (DOCX) of OrbitWatch, for forms that accept documents but not .py/.zip.

    pip install python-docx
    python scripts/make_code_listing.py [output.docx]
"""
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "OrbitWatch_Source_Code_Listing.docx"
NAVY, GREY = RGBColor(0x0B, 0x1D, 0x3A), RGBColor(0x7A, 0x84, 0x96)

GROUPS = [
    ("Application (Streamlit dashboard)", ["app.py", "ui.py", "run_website.py"]),
    ("Analysis library (src/)", sorted(p.as_posix() for p in (ROOT / "src").glob("*.py"))),
    ("Pipelines and figures (scripts/)", sorted(p.as_posix() for p in (ROOT / "scripts").glob("*.py"))),
    ("Automated tests (tests/)", sorted(p.as_posix() for p in (ROOT / "tests").glob("*.py"))),
    ("Configuration", ["requirements.txt", "pytest.ini", ".streamlit/config.toml"]),
]
GROUPS = [(g, [Path(f).relative_to(ROOT).as_posix() if Path(f).is_absolute() else f for f in files]) for g, files in GROUPS]

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(1.6)
sec.top_margin, sec.bottom_margin = Cm(1.5), Cm(1.5)
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(11)


def mono(run, size=7.2, color=None):
    run.font.name = "Menlo"
    run.element.rPr.rFonts.set(qn("w:eastAsia"), "Menlo")
    run.element.rPr.rFonts.set(qn("w:cs"), "Menlo")
    run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color


def centered(text, size, bold=False, color=None, after=4):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text); r.font.size = Pt(size); r.bold = bold
    if color: r.font.color.rgb = color
    p.paragraph_format.space_after = Pt(after)


# ---------------------------------------------------------------- cover ----
for _ in range(5):
    doc.add_paragraph()
centered("SOURCE CODE", 11, True, GREY)
centered("OrbitWatch", 30, True, NAVY, 2)
centered("Forecasting the ISS Altitude Sawtooth with Classical, Machine-Learning and Deep-Learning Models", 13, True, None, 14)
centered("Daksh Batra  ·  Roll No. S24CSEU1762", 12, True)
centered("CSET 369 Time Series Analysis  ·  Final Project, 2026–27 Odd Semester", 10.5)
centered("School of Computer Science Engineering and Technology, Bennett University", 10.5, after=18)

total = 0
rows = []
for group, files in GROUPS:
    for f in files:
        n = len((ROOT / f).read_text(encoding="utf-8").splitlines())
        rows.append((group, f, n)); total += n
p = doc.add_paragraph(); r = p.add_run("Contents"); r.bold = True; r.font.size = Pt(12); r.font.color.rgb = NAVY
t = doc.add_table(rows=1, cols=3); t.style = "Table Grid"
for c, h in zip(t.rows[0].cells, ("Part", "File", "Lines")):
    c.text = ""; rr = c.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(9)
for g, f, n in rows:
    cells = t.add_row().cells
    for c, v in zip(cells, (g, f, str(n))):
        c.text = ""; rr = c.paragraphs[0].add_run(v); rr.font.size = Pt(8.5)
cells = t.add_row().cells
for c, v in zip(cells, ("", "Total", str(total))):
    c.text = ""; rr = c.paragraphs[0].add_run(v); rr.font.size = Pt(8.5); rr.bold = True
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(10)
r = p.add_run("How to run. ")
r.bold = True
p.add_run("python -m venv .venv, activate it, pip install -r requirements.txt, then python -m streamlit run app.py "
          "(dashboard) and python -m pytest (71 tests). python scripts/run_milestone2.py and run_milestone3.py "
          "re-run every model. Data: data/iss_25544_tle_history.csv from "
          "https://satchecker.cps.iau.org/tools/get-tle-data/?id=25544&id_type=catalog and daily F10.7 from LASP LISIRD; "
          "python scripts/download_data.py downloads both.").font.size = Pt(10)
for rr in p.runs:
    rr.font.size = Pt(10)

# ---------------------------------------------------------------- files ----
for group, files in GROUPS:
    for f in files:
        doc.add_page_break()
        h = doc.add_paragraph()
        r = h.add_run(f); r.bold = True; r.font.size = Pt(12); r.font.color.rgb = NAVY
        r2 = h.add_run(f"    {group}"); r2.font.size = Pt(9); r2.font.color.rgb = GREY
        h.paragraph_format.space_after = Pt(4)
        lines = (ROOT / f).read_text(encoding="utf-8").splitlines()
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
        width = len(str(len(lines)))
        for i, line in enumerate(lines, 1):
            mono(p.add_run(f"{i:>{width}}  "), color=GREY)
            mono(p.add_run(line.expandtabs(4)))
            if i < len(lines):
                p.add_run().add_break(WD_BREAK.LINE)

fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run("OrbitWatch · Source Code · Daksh Batra (S24CSEU1762)"); r.font.size = Pt(8); r.font.color.rgb = GREY
doc.core_properties.title = "OrbitWatch — Source Code"
doc.core_properties.author = doc.core_properties.last_modified_by = "Daksh Batra"
doc.save(OUT)
print(f"Saved {OUT}: {len(rows)} files, {total} lines")
