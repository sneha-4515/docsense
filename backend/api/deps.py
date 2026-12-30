"""api/deps.py — singletons + API-key auth."""
import secrets
from functools import lru_cache
from fastapi import Header, HTTPException
from core.config import get_settings
from core.embedder import Embedder
from core.retriever import Retriever


@lru_cache
def get_embedder() -> Embedder: return Embedder()


@lru_cache
def get_retriever() -> Retriever: return Retriever(get_embedder())


def require_api_key(x_api_key: str = Header(default="")):
    key = get_settings().api_key
    if key and not secrets.compare_digest(x_api_key.encode(), key.encode()):
        raise HTTPException(401, "Invalid or missing X-API-Key")
