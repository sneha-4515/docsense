"""utils/pdf_parser.py — PDF -> ordered blocks with page numbers.

Handles the hard cases from the spec:
  * repeated headers/footers  -> position-aware (top/bottom margin) + frequency filter
  * tables                    -> pdfplumber, rendered as markdown, NOT duplicated in body text
  * headings / appendices     -> font-size + numbering/keyword heuristics
  * scanned pages             -> OCR (pytesseract) when a page has no text layer, when the page is mostly an
                                 image with only a thin text layer (e.g. a printed header over a scan), or when
                                 the text layer is garbled (fonts without a usable character map)
"""
from __future__ import annotations

import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pymupdf as fitz
import pdfplumber
import structlog

log = structlog.get_logger()

KEYWORD_HEADING = re.compile(r"^(item\s+\d+[a-c]?\b|appendix\b|part\s+[ivx]+\b|chapter\s+\d+|abstract\b|references\b|section\s*[-–:]?\s*[a-h]\s*$)", re.I)
GARBLED = re.compile(r"\(cid:\d+\)|[\ufffd\ue000-\uf8ff]")
OCR_TIMEOUT = 45                       # seconds per page
THIN_TEXT_CHARS = 1000                 # a full page of prose has ~2000-4000 characters
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+){0,3}\.?\s+[A-Z][^.]{2,80}$")
PAGE_NUM = re.compile(r"^\s*(page\s+)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)


@dataclass
class ParsedBlock:
    page: int
    block_type: str                 # "text" | "heading" | "subheading" | "table"
    text: str
    font_size: float = 12.0
    is_bold: bool = False
    bbox: tuple = field(default_factory=tuple)
    page_height: float = 0.0
    is_ocr: bool = False


@dataclass
class ParsedDocument:
    path: Path
    total_pages: int
    blocks: List[ParsedBlock]
    metadata: dict = field(default_factory=dict)
    ocr_pages: int = 0

    @property
    def name(self) -> str:
        return self.path.name


class PDFParser:
    def __init__(self, filter_headers: bool = True, preserve_tables: bool = True, ocr: bool = True,
                 ocr_image_coverage: float = 0.5):
        self.filter_headers = filter_headers
        self.preserve_tables = preserve_tables
        self.ocr = ocr
        self.ocr_image_coverage = ocr_image_coverage
        self._ocr_warned = False

    # ── public ──────────────────────────────────────────────────────────────
    def parse(self, pdf_path: Path) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        log.info("parse_start", path=pdf_path.name)
        tables = self._find_tables(pdf_path) if self.preserve_tables else {}
        blocks: List[ParsedBlock] = []
        ocr_pages = 0
        with fitz.open(pdf_path) as doc:
            if not doc.is_pdf:
                raise ValueError("not a PDF file")
            if doc.needs_pass:
                raise ValueError("PDF is password protected; remove the password and upload it again")
            total = len(doc)
            body = self._body_font_size(doc)
            for pno, page in enumerate(doc, start=1):
                pb = self._page_blocks(page, pno, body, tables.get(pno, []))
                if self.ocr and self._needs_ocr(page, pb):
                    o = self._ocr_page(page, pno)
                    # keep the native text unless OCR clearly read more of the page (or the native text is garbage)
                    native = sum(len(b.text) for b in pb)
                    if o and (sum(len(b.text) for b in o) > 1.2 * native or self._garbled(pb)):
                        pb, ocr_pages = o, ocr_pages + 1
                blocks.extend(pb)
            meta = {k: (v or "") for k, v in (doc.metadata or {}).items() if k in ("title", "author", "subject")}
        if self.filter_headers:
            blocks = self._strip_margins(blocks, total)
        meta["pages"] = total
        return ParsedDocument(pdf_path, total, blocks, meta, ocr_pages)

    # ── tables ──────────────────────────────────────────────────────────────
    def _find_tables(self, path: Path) -> Dict[int, List[Tuple[tuple, str]]]:
        out: Dict[int, List[Tuple[tuple, str]]] = {}
        try:
            # pdfplumber is by far the slowest step and detects tables from ruled lines, so skip pages without any
            with fitz.open(path) as d:
                ruled = {i for i, pg in enumerate(d, start=1) if pg.get_cdrawings()}
            if not ruled:
                return out
            with pdfplumber.open(path) as pdf:
                for pno, page in enumerate(pdf.pages, start=1):
                    if pno not in ruled:
                        continue
                    found = []
                    for t in page.find_tables():
                        rows = t.extract()
                        md = self._to_markdown(rows)
                        if md and self._keeps_all_text(rows, page, t.bbox):
                            found.append((tuple(t.bbox), md))
                    if found:
                        out[pno] = found
                    page.close()                    # free the page's parsed objects; long filings otherwise use GBs
        except Exception as e:  # never fail a whole document because of tables
            log.warning("table_extraction_failed", path=path.name, error=str(e))
        return out

    @staticmethod
    def _keeps_all_text(rows: list, page, bbox) -> bool:
        """Shaded or boxed prose is often detected as a 'table' whose cells cut words off. Reject it: losing text is worse
        than losing the grid, and a rejected table's text still comes through as normal blocks."""
        n = lambda s: sum(ch.isalnum() for ch in s)
        x0, y0, x1, y1 = bbox
        px0, py0, px1, py1 = page.bbox
        inside = page.crop((max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1))).extract_text() or ""
        return n(" ".join(str(c or "") for r in rows for c in r)) >= 0.9 * n(inside)

    @staticmethod
    def _to_markdown(rows: list) -> str:
        rows = [[str(c or "").strip().replace("\n", " ").replace("|", "/") for c in r] for r in (rows or []) if r]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2:
            return ""
        w = max(len(r) for r in rows)
        rows = [r + [""] * (w - len(r)) for r in rows]
        # filings put "$", "%" and ")" in their own columns: glue them back onto the number they belong to
        for r in rows:
            for i in range(w):
                if r[i] in ("$", "€", "£", "¥", "($"):
                    j = next((k for k in range(i + 1, min(i + 3, w)) if r[k]), None)
                    if j is not None:
                        r[j], r[i] = r[i] + r[j], ""
                elif r[i] in ("%", ")", ")%"):
                    j = next((k for k in range(i - 1, max(i - 3, -1), -1) if r[k]), None)
                    if j is not None:
                        r[j], r[i] = r[j] + r[i], ""
        # align numbers that sit in different sub-columns, then drop columns that are empty everywhere
        cols = [i for i in range(w) if any(r[i] for r in rows)]
        merged = []
        for i in cols:
            if merged and i > 1 and all(not (r[merged[-1][-1]] and r[i]) and not any(r[k] and r[i] for k in merged[-1]) for r in rows) \
                    and merged[-1][0] > 0:
                merged[-1].append(i)
            else:
                merged.append([i])
        rows = [["".join(r[k] for k in grp) for grp in merged] for r in rows]
        w = len(merged)
        if w < 2:
            return ""
        lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * w) + " |"]
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(lines)

    @staticmethod
    def _in_table(bbox, tables) -> Optional[int]:
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        for i, (tb, _) in enumerate(tables):
            if tb[0] - 2 <= cx <= tb[2] + 2 and tb[1] - 2 <= cy <= tb[3] + 2:
                return i
        return None

    # ── text blocks ─────────────────────────────────────────────────────────
    def _page_blocks(self, page, pno, body, tables) -> List[ParsedBlock]:
        h = page.rect.height
        out: List[ParsedBlock] = []
        emitted = set()

        def table_block(i):
            box, md = tables[i]
            # The line(s) just above a table hold its title, units and, in filings, the column years: keep them with it.
            above = [b for b in out if b.block_type != "table" and b.bbox and -2 <= box[1] - b.bbox[3] <= 60
                     and b.bbox[0] < box[2] and b.bbox[2] > box[0] and len(b.text) <= 200 and not self._in_margin(b)]
            caption = " / ".join(b.text for b in above[-4:])
            return ParsedBlock(pno, "table", (f"{caption}\n\n" if caption else "") + md, bbox=box, page_height=h)

        for rb in page.get_text("dict")["blocks"]:
            if rb.get("type") != 0:
                continue
            bbox = tuple(rb["bbox"])
            ti = self._in_table(bbox, tables)
            if ti is not None:                      # text belongs to a table: emit table once
                if ti not in emitted:
                    emitted.add(ti)
                    out.append(table_block(ti))
                continue
            lines, sizes, bolds = [], [], []
            for line in rb.get("lines", []):
                spans = [sp for sp in line.get("spans", []) if sp.get("text", "").strip()]
                sizes += [sp.get("size", 12.0) for sp in spans]
                bolds += [bool(sp.get("flags", 0) & 16) for sp in spans]
                if spans:                           # spans carry their own spaces: a font change mid-word is not a gap
                    lines.append("".join(sp.get("text", "") for sp in line["spans"]))
            text = self._join_lines(lines)
            if not text:
                continue
            size = sum(sizes) / len(sizes)
            bold = any(bolds)
            kind = "heading" if self._is_heading(text, size, bold, body) else \
                   "subheading" if all(bolds) and self._is_subheading(text) else "text"
            out.append(ParsedBlock(pno, kind, text, size, bold, bbox, h))
        for i in range(len(tables)):                # tables with no overlapping text blocks
            if i not in emitted:
                out.append(table_block(i))
        return out

    @staticmethod
    def _join_lines(lines: List[str]) -> str:
        """Lines -> one paragraph, undoing end-of-line hyphenation ("retrie-" + "val") but keeping real compounds."""
        out = ""
        for ln in lines:
            ln = re.sub(r"[\u200b\u00ad\ufeff]", "", ln)
            ln = re.sub(r"\s+", " ", ln).strip()
            if not ln:
                continue
            word = out.rsplit(" ", 1)[-1]
            if out.endswith("-") and ln[0].islower() and word[:-1].isalpha() and len(word) > 2:
                out = out[:-1] + ln
            else:
                out = f"{out} {ln}" if out else ln
        return out

    @staticmethod
    def _is_heading(text, size, bold, body) -> bool:
        if len(text) > 120 or text.endswith((".", ",", ";")):
            return False
        words = len(text.split())
        if size > body * 1.15 and words <= 20:
            return True
        if KEYWORD_HEADING.match(text) and words <= 12:
            return True
        return bool(NUMBERED_HEADING.match(text)) and bold

    @staticmethod
    def _is_subheading(text) -> bool:
        """A whole block in bold at body size, e.g. "Liquidity and Capital Resources" inside Item 7."""
        words = text.split()
        letters = sum(ch.isalpha() for ch in text)
        return 1 <= len(words) <= 14 and letters >= 4 and letters > 0.6 * len(text.replace(" ", "")) and not text.endswith((",", ";"))

    @staticmethod
    def _body_font_size(doc) -> float:
        sizes = []
        for page in list(doc)[:8]:
            for b in page.get_text("dict")["blocks"]:
                for ln in b.get("lines", []):
                    for sp in ln.get("spans", []):
                        sizes += [round(sp.get("size", 12.0), 1)] * max(1, len(sp.get("text", "")))
        if not sizes:
            return 12.0
        sizes.sort()
        return sizes[len(sizes) // 2]       # character-weighted median = body size

    # ── OCR ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _garbled(blocks: List[ParsedBlock]) -> bool:
        text = "".join(b.text for b in blocks)
        return len(text) > 0 and sum(len(m) for m in GARBLED.findall(text)) > 0.15 * len(text)

    def _needs_ocr(self, page, blocks: List[ParsedBlock]) -> bool:
        chars = sum(len(b.text) for b in blocks)
        if chars < 25:
            return bool(page.get_images() or page.get_cdrawings() or chars)      # a truly blank page needs no OCR
        if self._garbled(blocks):
            return True
        return chars < THIN_TEXT_CHARS and self._image_coverage(page) >= self.ocr_image_coverage

    @staticmethod
    def _image_coverage(page) -> float:
        area = abs(page.rect) or 1.0
        return min(1.0, sum(abs(fitz.Rect(i["bbox"]) & page.rect) for i in page.get_image_info()) / area)

    def _ocr_page(self, page, pno) -> List[ParsedBlock]:
        try:
            import pytesseract
            from PIL import Image
            bundled = Path(sys.prefix) / "Tools" / "Tesseract-OCR" / "tesseract.exe"     # Windows: copy kept inside the venv
            if bundled.is_file():
                pytesseract.pytesseract.tesseract_cmd = str(bundled)
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")      # tesseract's own threads slow it down badly on few cores
            txt = pytesseract.image_to_string(img, timeout=OCR_TIMEOUT)
        except RuntimeError as e:                           # timeout: dense figures can keep tesseract busy for minutes
            log.warning("ocr_page_skipped", page=pno, error=str(e)[:120])
            return []
        except Exception as e:
            if not self._ocr_warned:
                log.warning("ocr_unavailable", error=str(e)[:120]); self._ocr_warned = True
            return []
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]
        return [ParsedBlock(pno, "text", p, page_height=page.rect.height, is_ocr=True) for p in paras]

    # ── headers / footers ───────────────────────────────────────────────────
    @staticmethod
    def _in_margin(b: ParsedBlock) -> bool:
        if not b.bbox or not b.page_height:
            return False
        return b.bbox[3] < b.page_height * 0.08 or b.bbox[1] > b.page_height * 0.92

    def _strip_margins(self, blocks: List[ParsedBlock], total: int) -> List[ParsedBlock]:
        """Drop margin blocks that repeat across pages (digits normalised) or are bare page numbers.
        Only margin-zone blocks are ever removed, so body text containing e.g. 'www' is safe."""
        key = lambda b: re.sub(r"\d+", "#", b.text.lower()).strip()
        pages_by_key = defaultdict(set)
        for b in blocks:
            if b.block_type != "table" and self._in_margin(b):
                pages_by_key[key(b)].add(b.page)
        min_pages = max(2, math.ceil(0.3 * total))
        repeated = {k for k, p in pages_by_key.items() if len(p) >= min_pages}
        kept = []
        for b in blocks:
            if b.block_type != "table" and self._in_margin(b):
                if key(b) in repeated or PAGE_NUM.match(b.text):
                    continue
            kept.append(b)
        return kept
