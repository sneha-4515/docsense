"""core/tokens.py — token encode/decode with graceful fallback.

Uses tiktoken (cl100k_base) when available. tiktoken downloads its vocabulary on
first use, so offline / in CI we fall back to a sub-word splitter that gives
similar counts (words are cut into pieces of at most 6 letters or 3 digits).
A plain whitespace split would undercount and silently produce oversized chunks.
"""
from __future__ import annotations
import re
from typing import List

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
except Exception:  # offline or not installed
    _enc = None

_PIECE = re.compile(r"\s*(?:[^\W\d_]{1,6}|\d{1,3}|[^\w\s]|_)|\s+")


def encode(text: str) -> list:
    return _enc.encode(text, disallowed_special=()) if _enc else _PIECE.findall(text)


def decode(tokens: list) -> str:
    return _enc.decode(tokens) if _enc else "".join(tokens)


def count(text: str) -> int:
    return len(encode(text))


def backend() -> str:
    return "tiktoken" if _enc else "offline-fallback"
