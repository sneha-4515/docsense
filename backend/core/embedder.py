"""core/embedder.py — embedding model + ChromaDB vector store."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
import numpy as np
import structlog

from core.chunker import Chunk
from core.config import get_settings

log = structlog.get_logger()


class HashEncoder:
    """Deterministic bag-of-words hashing encoder. Offline; used by tests/CI only."""
    dim = 384

    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


class OpenAIEncoder:
    """OpenAI embeddings behind the same .encode() interface as sentence-transformers."""

    def __init__(self, model: str):
        import openai
        st = get_settings()
        self.model = model
        self.client = openai.OpenAI(api_key=st.openai_api_key or None, base_url=st.openai_base_url or None, timeout=120)

    def encode(self, texts, normalize_embeddings=True, **_):
        from tenacity import retry, stop_after_attempt, wait_exponential
        import openai

        @retry(retry=lambda rs: isinstance(rs.outcome.exception(), (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)),
               stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20), reraise=True)
        def call(batch):
            return self.client.embeddings.create(model=self.model, input=batch)

        vecs = []
        for i in range(0, len(texts), 96):                       # stay well under per-request input limits
            batch = [t[:24000] or " " for t in texts[i:i + 96]]    # empty strings are rejected; cap runaway inputs
            vecs += [d.embedding for d in call(batch).data]
        arr = np.asarray(vecs, dtype="float32")
        n = np.linalg.norm(arr, axis=1, keepdims=True); n[n == 0] = 1
        return arr / n


class OnnxEncoder:
    """all-MiniLM-L6-v2 through onnxruntime (weights are fetched once by chromadb). No torch needed."""

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self.fn = ONNXMiniLM_L6_V2()

    def encode(self, texts, normalize_embeddings=True, **_):
        arr = np.asarray(self.fn(list(texts)), dtype="float32")
        n = np.linalg.norm(arr, axis=1, keepdims=True); n[n == 0] = 1
        return arr / n


def _hit(cid, doc, meta, dist=None) -> dict:
    return {
        "chunk_id": cid, "text": doc, "doc_name": meta["doc_name"], "page": int(meta["page"]),
        "page_end": int(meta.get("page_end", meta["page"])), "section": meta.get("section", ""),
        "block_type": meta.get("block_type", "text"), "token_count": int(meta.get("token_count", 0)),
        "chunk_index": int(meta.get("chunk_index", 0)),
        "is_appendix": bool(meta.get("is_appendix", False)),
        "page_breaks": json.loads(meta.get("page_breaks", "[]")),
        "dense_score": round(1.0 - dist, 4) if dist is not None else 0.0,
    }


class Embedder:
    def __init__(self, persist_dir: Optional[Path] = None, backend: Optional[str] = None):
        s = get_settings()
        self.backend = backend or s.embedding_backend
        self.persist_dir = Path(persist_dir or s.chroma_dir)
        self.model_name = s.embedding_model
        self._enc = None
        self._col = None
        self._lock = threading.Lock()

    def _load(self):
        if self._col is None:
            with self._lock:                       # requests run in a thread pool: load the model once
                if self._col is None:
                    self._open()

    def _open(self):
        if self.backend == "hash":
            self._enc = HashEncoder()
        elif self.backend == "openai":
            self._enc = OpenAIEncoder(self.model_name)
        elif self.backend == "onnx":
            self._enc = OnnxEncoder()
        else:
            from sentence_transformers import SentenceTransformer   # lazy: heavy import
            log.info("loading_embedding_model", model=self.model_name)
            self._enc = SentenceTransformer(self.model_name)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        # collection name encodes the model so switching models never mixes vector spaces
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", f"{self.backend}_{self.model_name}")[:50]
        self._col = client.get_or_create_collection(
            f"docsense_{slug}", metadata={"hnsw:space": "cosine"}, embedding_function=None)

    # ── write ───────────────────────────────────────────────────────────────
    def add_chunks(self, chunks: List[Chunk], batch: int = 64) -> None:
        self._load()
        for i in range(0, len(chunks), batch):
            b = chunks[i:i + batch]
            vecs = self._enc.encode([c.embed_text() for c in b], normalize_embeddings=True, show_progress_bar=False)
            self._col.upsert(ids=[c.chunk_id for c in b], documents=[c.text for c in b],
                             embeddings=np.asarray(vecs).tolist(), metadatas=[c.metadata() for c in b])

    def delete_document(self, doc_name: str) -> int:
        self._load()
        ids = self._col.get(where={"doc_name": doc_name})["ids"]
        if ids:
            self._col.delete(ids=ids)
        return len(ids)

    # ── read ────────────────────────────────────────────────────────────────
    def dense_search(self, text: str, n: int, doc_filter: Optional[List[str]] = None) -> List[dict]:
        self._load()
        total = self._col.count()
        if total == 0:
            return []
        q = np.asarray(self._enc.encode([text], normalize_embeddings=True)).tolist()
        where = {"doc_name": {"$in": doc_filter}} if doc_filter else None
        r = self._col.query(query_embeddings=q, n_results=min(n, total), where=where,
                            include=["documents", "metadatas", "distances"])
        return [_hit(i, d, m, dist) for i, d, m, dist in
                zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]

    def all_chunks(self, doc_filter: Optional[List[str]] = None) -> List[dict]:
        """Every stored chunk (optionally of some documents), in reading order."""
        self._load()
        where = {"doc_name": {"$in": doc_filter}} if doc_filter else None
        r = self._col.get(where=where, include=["documents", "metadatas"])
        hits = [_hit(i, d, m) for i, d, m in zip(r["ids"], r["documents"], r["metadatas"])]
        return sorted(hits, key=lambda h: (h["doc_name"], h["chunk_index"]))

    def count(self) -> int:
        self._load()
        return self._col.count()
