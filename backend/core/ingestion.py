"""core/ingestion.py — PDF -> parse -> chunk -> embed -> registry. Shared by API and CLI."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import structlog

from core import registry
from core.chunker import Chunker
from core.config import get_settings
from core.embedder import Embedder
from utils.pdf_parser import PDFParser

log = structlog.get_logger()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ingest_pdf(path: Path, embedder: Embedder, force: bool = False) -> dict:
    s = get_settings()
    path = Path(path)
    name, digest = path.name, sha256(path)
    prev = registry.get(name)
    if prev and prev.get("sha256") == digest and prev.get("status") == "ready" \
            and prev.get("embedding", s.embedding_id) == s.embedding_id and not force:
        return {**prev, "doc_name": name, "skipped": True}
    t0 = time.time()
    registry.upsert(name, status="processing", sha256=digest, embedding=s.embedding_id)
    try:
        parser = PDFParser(s.filter_headers_footers, s.preserve_tables, s.ocr_enabled, s.ocr_image_coverage)
        doc = parser.parse(path)
        chunker = Chunker(s.chunk_size, s.chunk_overlap, s.min_chunk_size, s.section_boundary_aware)
        chunks = chunker.chunk_document(doc)
        if not chunks:
            raise ValueError("No extractable text (empty or unreadable PDF; if scanned, install tesseract for OCR)")
        embedder.delete_document(name)                 # re-ingest replaces old chunks
        embedder.add_chunks(chunks)
        s.processed_dir.mkdir(parents=True, exist_ok=True)
        (s.processed_dir / f"{path.stem}.chunks.json").write_text(
            json.dumps([asdict(c) for c in chunks], indent=1), encoding="utf-8")
        info = dict(status="ready", pages=doc.total_pages, chunks=len(chunks), ocr_pages=doc.ocr_pages,
                    tables=sum(c.block_type == "table" for c in chunks), seconds=round(time.time() - t0, 1),
                    title=doc.metadata.get("title", ""), error=None)
        registry.upsert(name, **info)
        log.info("ingested", doc=name, **{k: info[k] for k in ("pages", "chunks", "ocr_pages", "tables")})
        return {**info, "doc_name": name, "skipped": False}
    except Exception as e:
        registry.upsert(name, status="error", error=str(e)[:300])
        log.exception("ingest_failed", doc=name)
        return {"doc_name": name, "status": "error", "error": str(e)[:300]}
