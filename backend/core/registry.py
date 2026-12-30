"""core/registry.py — JSON registry of ingested documents (status, pages, sha256, chunk count)."""
from __future__ import annotations
import json, os, threading
from pathlib import Path
from typing import Dict, Optional
from core.config import get_settings

_lock = threading.Lock()


def _path() -> Path:
    p = get_settings().processed_dir
    p.mkdir(parents=True, exist_ok=True)
    return p / "registry.json"


def _save(reg: dict) -> None:
    """Write to a temp file, then swap: a crash mid-write must not leave a broken registry."""
    p = _path()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def recover() -> int:
    """At startup: anything still "processing" was interrupted when the server stopped. Say so instead of spinning forever."""
    with _lock:
        p = _path()
        reg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        stuck = [v for v in reg.values() if v.get("status") == "processing"]
        for v in stuck:
            v.update(status="error", error="Indexing was interrupted. Upload the file again.")
        if stuck:
            _save(reg)
        return len(stuck)


def load() -> Dict[str, dict]:
    with _lock:
        p = _path()
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def upsert(doc_name: str, **fields) -> None:
    with _lock:
        p = _path()
        reg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        reg.setdefault(doc_name, {}).update(fields)
        _save(reg)


def remove(doc_name: str) -> None:
    with _lock:
        p = _path()
        reg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        reg.pop(doc_name, None)
        _save(reg)


def get(doc_name: str) -> Optional[dict]:
    return load().get(doc_name)
