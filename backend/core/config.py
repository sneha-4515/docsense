"""core/config.py — all settings, loaded from backend/.env or environment."""
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / "backend" / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # LLM
    openai_api_key: str = ""
    openai_base_url: str = ""          # optional: Azure/OpenAI-compatible gateway
    llm_model: str = "gpt-4o-mini"     # any chat model your key can use, e.g. gpt-4o-mini, gpt-4o, gpt-4.1
    max_tokens: int = 2048
    temperature: float = 0.0

    # Embeddings / reranking
    #   sentence-transformers : local, free (default)
    #   onnx                  : the same all-MiniLM-L6-v2 weights through onnxruntime; no torch, small Docker image
    #   openai                : set EMBEDDING_MODEL=text-embedding-3-small
    #   hash                  : offline bag-of-words, tests only
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Parsing / chunking
    chunk_size: int = 256
    chunk_overlap: int = 32
    min_chunk_size: int = 50
    section_boundary_aware: bool = True
    filter_headers_footers: bool = True
    preserve_tables: bool = True
    ocr_enabled: bool = True
    ocr_image_coverage: float = 0.5  # also OCR a page when images cover this share of it and the text layer is thin

    # Retrieval
    top_k: int = 15
    min_dense_score: float = 0.33   # below this for every hit => "insufficient evidence" (see docs/EVALUATION.md)
    full_context_tokens: int = 12000  # selected documents smaller than this are sent whole instead of as top-k chunks
    extract_max_chunks: int = 1500    # fits the longest 10-K tested (1,297); safety limit for one full-scan extraction request

    # Security / limits
    api_key: str = ""               # if set, clients must send X-API-Key
    max_upload_mb: int = 100

    # Storage
    data_dir: Path = ROOT / "data"

    # Server
    cors_origins: List[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def embedding_id(self) -> str:
        """Identifies the vector space. A document indexed under another id is not searchable under this one."""
        return self.embedding_backend if self.embedding_backend in ("onnx", "hash") else f"{self.embedding_backend}:{self.embedding_model}"

    @property
    def raw_dir(self) -> Path: return self.data_dir / "raw_pdfs"
    @property
    def processed_dir(self) -> Path: return self.data_dir / "processed"
    @property
    def chroma_dir(self) -> Path: return self.data_dir / "embeddings"
    @property
    def benchmark_dir(self) -> Path: return self.data_dir / "benchmarks"


@lru_cache
def get_settings() -> Settings:
    return Settings()
