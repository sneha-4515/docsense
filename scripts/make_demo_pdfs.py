"""Create 3 tiny synthetic PDFs (headers, footers, table, appendix, image-only page) for an offline smoke test:
   python scripts/make_demo_pdfs.py && EMBEDDING_BACKEND=hash python scripts/ingest_all.py
NOT a substitute for the real corpus; use scripts/download_pdfs.py for that."""
from _common import ROOT
import sys; sys.path.insert(0, str(ROOT / "backend"))
from tests.pdf_factory import build_corpus
print(build_corpus(ROOT / "data" / "raw_pdfs" / "_synthetic"))
