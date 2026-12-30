import os, sys, tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp(prefix="docsense_test_")
os.environ.update(DATA_DIR=_tmp, EMBEDDING_BACKEND="hash", ENABLE_RERANKER="false", OCR_ENABLED="false",
                  OPENAI_API_KEY="test", API_KEY="", MIN_DENSE_SCORE="0.05")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from tests.pdf_factory import build_corpus


@pytest.fixture(scope="session")
def pdfs(tmp_path_factory):
    return build_corpus(tmp_path_factory.mktemp("pdfs"))


@pytest.fixture(scope="session")
def indexed(pdfs):
    """Ingest the synthetic corpus once into a real (hash-embedded) Chroma store."""
    from core.embedder import Embedder
    from core.ingestion import ingest_pdf
    from core.retriever import Retriever
    emb = Embedder()
    for p in pdfs.values():
        assert ingest_pdf(p, emb)["status"] == "ready"
    return Retriever(emb)
