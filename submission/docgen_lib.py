"""Minimal renderer: one block list -> .docx (python-docx) and .pdf (reportlab).

Blocks are tuples:
  ("title", text) | ("h1", text) | ("h2", text) | ("p", text) | ("fig", path, caption, width_in)
  ("table", caption, header_list, rows_list) | ("pagebreak",)
No numbers are generated here; callers pass text built from saved artifacts.
"""
import os
import sys

sys.path.append(r"c:\holo\.pydeps")  # appended last so the conda env's typing-extensions is not shadowed

from docx import Document  # noqa: E402
from docx.shared import Inches, Pt  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from xml.sax.saxutils import escape  # noqa: E402


def _img_size(path, width_in):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return width_in, width_in * h / float(w)


def to_docx(blocks, out_path):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    for b in blocks:
        k = b[0]
        if k == "title":
            doc.add_heading(b[1], level=0)
        elif k == "h1":
            doc.add_heading(b[1], level=1)
        elif k == "h2":
            doc.add_heading(b[1], level=2)
        elif k == "p":
            doc.add_paragraph(b[1])
        elif k == "fig":
            if os.path.exists(b[1]):
                doc.add_picture(b[1], width=Inches(b[3]))
                doc.add_paragraph(b[2]).italic = True
            else:
                doc.add_paragraph("[MISSING FIGURE FILE: %s]" % b[1])
        elif k == "table":
            doc.add_paragraph(b[1])
            t = doc.add_table(rows=1, cols=len(b[2]))
            t.style = "Table Grid"
            for i, h in enumerate(b[2]):
                t.rows[0].cells[i].text = str(h)
            for r in b[3]:
                cells = t.add_row().cells
                for i, v in enumerate(r):
                    cells[i].text = str(v)
        elif k == "pagebreak":
            doc.add_page_break()
    doc.save(out_path)


def to_pdf(blocks, out_path):
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.5, leading=13.5)
    cap = ParagraphStyle("cap", parent=body, fontName="Times-Italic", fontSize=9, leading=11)
    flow = []
    for b in blocks:
        k = b[0]
        if k == "title":
            flow.append(Paragraph(escape(b[1]), ss["Title"]))
        elif k == "h1":
            flow.append(Paragraph(escape(b[1]), ss["Heading1"]))
        elif k == "h2":
            flow.append(Paragraph(escape(b[1]), ss["Heading2"]))
        elif k == "p":
            flow.append(Paragraph(escape(b[1]), body))
            flow.append(Spacer(1, 5))
        elif k == "fig":
            if os.path.exists(b[1]):
                w, h = _img_size(b[1], min(b[3], 6.3))
                flow.append(Image(b[1], width=w * inch, height=h * inch))
                flow.append(Paragraph(escape(b[2]), cap))
            else:
                flow.append(Paragraph("[MISSING FIGURE FILE: %s]" % escape(b[1]), body))
            flow.append(Spacer(1, 6))
        elif k == "table":
            flow.append(Paragraph(escape(b[1]), cap))
            data = [[Paragraph(escape(str(c)), cap) for c in b[2]]] + [[Paragraph(escape(str(c)), cap) for c in r] for r in b[3]]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]))
            flow.append(t)
            flow.append(Spacer(1, 8))
        elif k == "pagebreak":
            flow.append(PageBreak())
    SimpleDocTemplate(out_path, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=inch,
                      bottomMargin=inch).build(flow)
