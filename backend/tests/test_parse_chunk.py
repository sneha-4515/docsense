from core.chunker import Chunker
from utils.pdf_parser import PDFParser


def parse(p, **kw):
    return PDFParser(ocr=False, **kw).parse(p)


def test_headers_footers_removed_but_body_kept(pdfs):
    doc = parse(pdfs["acme"])
    text = " ".join(b.text for b in doc.blocks)
    assert "Confidential" not in text            # repeated running header
    assert "Page 2" not in text                  # footer page number
    assert "single-source supplier" in text      # body untouched


def test_header_filter_can_be_disabled(pdfs):
    text = " ".join(b.text for b in parse(pdfs["acme"], filter_headers=False).blocks)
    assert "Confidential" in text


def test_headings_detected(pdfs):
    heads = [b.text for b in parse(pdfs["acme"]).blocks if b.block_type == "heading"]
    assert any("Risk Factors" in h for h in heads) and any(h.startswith("Appendix A") for h in heads)


def test_table_is_markdown_and_not_duplicated(pdfs):
    blocks = parse(pdfs["acme"]).blocks
    tables = [b for b in blocks if b.block_type == "table"]
    assert tables and tables[0].page == 3 and "| Revenue | 4.2B | 3.8B |" in tables[0].text
    loose = [b for b in blocks if b.block_type != "table" and b.page == 3 and "Net income" in b.text]
    assert not loose                              # cell text must not also appear as body text


def test_scanned_page_does_not_crash_without_ocr(pdfs):
    doc = parse(pdfs["initech"])
    assert doc.total_pages == 3 and doc.ocr_pages == 0


def test_chunks_respect_sections_and_pages(pdfs):
    chunks = Chunker(chunk_size=120, overlap=20, min_chunk_size=20).chunk_document(parse(pdfs["acme"]))
    risk = [c for c in chunks if "Risk Factors" in c.section]
    assert risk and all(c.page == 2 for c in risk)
    assert all("single-source" not in c.text for c in chunks if "Risk" not in c.section)   # no leakage across sections
    app = [c for c in chunks if c.is_appendix]
    assert app and all(c.page == 4 for c in app)


def test_overlap_and_size_limits(pdfs):
    chunks = Chunker(chunk_size=100, overlap=25, min_chunk_size=10).chunk_document(parse(pdfs["acme"]))
    sec = [c for c in chunks if "Risk Factors" in c.section]
    assert len(sec) >= 2 and all(c.token_count <= 100 for c in sec)
    a, b = sec[0].text.split(), sec[1].text.split()
    assert set(a[-10:]) & set(b[:30])             # tail of chunk i reappears at head of chunk i+1


def test_table_chunk_and_section(pdfs):
    chunks = Chunker().chunk_document(parse(pdfs["acme"]))
    t = [c for c in chunks if c.block_type == "table"]
    assert t and "Revenue" in t[0].text and t[0].page == 3 and "Financial Results" in t[0].section


def test_page_breaks_map_text_to_exact_page(pdfs):
    from utils.citation import build_sources, locate_quote
    # one big window forces a chunk to span pages 1-2 only when the section doesn't change;
    # globex has distinct headings, so build a doc-level chunker without section boundaries
    chunks = Chunker(chunk_size=2000, overlap=0, min_chunk_size=5, section_boundary=False).chunk_document(parse(pdfs["globex"]))
    c = chunks[0]
    assert c.page == 1 and c.page_end == 3 and [p for _, p in c.page_breaks] == [1, 2, 3]
    src = build_sources([{"doc_name": "g", "page": c.page, "page_end": c.page_end, "text": c.text, "page_breaks": c.page_breaks}])["S1"]
    ok, page = locate_quote("Cyber attacks on energy infrastructure are a growing national risk", src)
    assert ok and page == 2
    ok, page = locate_quote("Regulators should require incident reporting", src)
    assert ok and page == 3
