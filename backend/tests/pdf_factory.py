"""Builds small synthetic PDFs that contain the hard cases: running headers/footers, headings,
a ruled table, an appendix, and an image-only (scanned-like) page."""
from pathlib import Path
import pymupdf as fitz

W, H = 595, 842


def _body(page, text, y0=120, y1=760, size=11):
    page.insert_textbox(fitz.Rect(60, y0, W - 60, y1), text, fontsize=size, fontname="helv")


def _frame(page, header, n):
    page.insert_text((60, 35), header, fontsize=9, fontname="helv")             # running header (top margin)
    page.insert_text((W / 2 - 20, H - 25), f"Page {n}", fontsize=9, fontname="helv")  # footer page number


def _heading(page, text, y=90):
    page.insert_text((60, y), text, fontsize=18, fontname="hebo")


def _table(page, x, y, rows, cw=120, rh=22):
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = fitz.Rect(x + c * cw, y + r * rh, x + (c + 1) * cw, y + (r + 1) * rh)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 7), cell, fontsize=10, fontname="helv")


def make_pdf(path: Path, header: str, pages: list, scanned_last: bool = False) -> Path:
    """pages: list of dicts {heading?, body, table?}"""
    doc = fitz.open()
    for i, p in enumerate(pages, 1):
        page = doc.new_page(width=W, height=H)
        _frame(page, header, i)
        y = 120
        if p.get("heading"):
            _heading(page, p["heading"]); 
        _body(page, p["body"], y0=y, y1=520 if p.get("table") else 760)
        if p.get("table"):
            _table(page, 60, 560, p["table"])
    if scanned_last:                                   # page with only a raster image, no text layer
        page = doc.new_page(width=W, height=H)
        pm = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 100), False); pm.clear_with(200)
        page.insert_image(fitz.Rect(60, 100, 400, 300), pixmap=pm)
    doc.save(str(path)); doc.close()
    return path


def sentences(topic_sentence: str, n: int, tag: str) -> str:
    return " ".join(f"{topic_sentence} (observation {tag}{i})." for i in range(n))


def build_corpus(d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    acme = make_pdf(d / "acme_annual_report.pdf", "ACME Corp 2023 Annual Report - Confidential", [
        {"heading": "Item 1. Business", "body": sentences("ACME manufactures industrial sensors for global customers", 14, "a")},
        {"heading": "Item 1A. Risk Factors", "body": sentences("Supply chain disruption from a single-source supplier in Taiwan could halt ACME production", 14, "b")},
        {"heading": "Item 7. Financial Results", "body": "ACME reported total revenue of $4.2 billion in fiscal 2023, up from $3.8 billion in fiscal 2022. " + sentences("Margins improved on pricing", 8, "c"),
         "table": [["Metric", "FY2023", "FY2022"], ["Revenue", "4.2B", "3.8B"], ["Net income", "610M", "540M"]]},
        {"heading": "Appendix A. Glossary", "body": sentences("Glossary entry defines the term sensor drift for ACME engineers", 10, "d")},
    ])
    globex = make_pdf(d / "globex_policy.pdf", "Globex Climate Policy Brief - Draft", [
        {"heading": "1 Overview", "body": sentences("Globex proposes carbon pricing and grid investment to cut emissions", 14, "e")},
        {"heading": "2 Cybersecurity", "body": sentences("Cyber attacks on energy infrastructure are a growing national risk", 14, "f")},
        {"heading": "3 Recommendations", "body": sentences("Regulators should require incident reporting within seventy two hours", 12, "g")},
    ])
    init = make_pdf(d / "initech_notes.pdf", "Initech Weekly Ops Meeting Notes", [
        {"heading": "Supply Chain Mitigation", "body": sentences("Initech will dual source memory chips and hold ninety days of buffer inventory to mitigate supply chain risk", 14, "h")},
        {"heading": "Action Items", "body": sentences("Procurement owns the supplier audit due in March", 12, "i")},
    ], scanned_last=True)
    return {"acme": acme, "globex": globex, "initech": init}
