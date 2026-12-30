"""core/chunker.py — ParsedDocument -> Chunk list.

Design:
  * A heading starts a new section; chunks never cross a section boundary.
  * Bold sub-headings start a new chunk too, but only once the current one is at least half full, so a filing
    with a bold line every few sentences does not turn into hundreds of fragments. Either way the sub-heading
    text stays in the chunk.
  * Inside a section, a sliding token window (size/overlap) is used.
  * Every chunk records `page` (first token), `page_end`, and `page_breaks`
    = [[char_offset, page], ...] so a quote inside the chunk can be mapped to
    its exact page later (this is what makes page-level citations accurate).
  * Tables become their own chunk(s); big tables are split by rows with the header repeated.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List

from core import tokens as tk
from utils.pdf_parser import ParsedBlock, ParsedDocument


@dataclass
class Chunk:
    chunk_id: str
    doc_name: str
    page: int
    page_end: int
    section: str
    text: str
    chunk_index: int
    token_count: int
    block_type: str = "text"
    is_appendix: bool = False
    page_breaks: List[list] = field(default_factory=list)

    def embed_text(self) -> str:
        """Contextual header improves retrieval of chunks whose own text lacks the topic."""
        return f"{self.doc_name} | {self.section}\n{self.text}"

    def metadata(self) -> dict:
        return {
            "doc_name": self.doc_name, "page": self.page, "page_end": self.page_end,
            "section": self.section[:200], "chunk_index": self.chunk_index,
            "token_count": self.token_count, "block_type": self.block_type,
            "is_appendix": self.is_appendix, "page_breaks": json.dumps(self.page_breaks),
        }


class Chunker:
    def __init__(self, chunk_size=256, overlap=32, min_chunk_size=50, section_boundary=True):
        assert 0 <= overlap < chunk_size, "overlap must be smaller than chunk_size"
        self.size, self.overlap, self.min_size, self.by_section = chunk_size, overlap, min_chunk_size, section_boundary

    def chunk_document(self, doc: ParsedDocument) -> List[Chunk]:
        chunks: List[Chunk] = []
        major, section, fresh_heading = "Preamble", "Preamble", False
        toks: list = []
        pages: List[int] = []

        def flush():
            nonlocal toks, pages
            if toks:
                chunks.extend(self._window(doc.name, section, toks, pages, len(chunks)))
            toks, pages = [], []

        for b in doc.blocks:
            if b.block_type == "heading" and self.by_section:
                flush()
                # "Item 1A." + "Risk Factors" arrive as two headings: join them
                major = section = f"{major} {b.text}".strip()[:160] if fresh_heading else b.text.strip()
                fresh_heading = True
                continue
            if b.block_type == "subheading" and self.by_section:
                fresh_heading = False
                if len(toks) >= self.size // 2:
                    flush()
                if not toks:
                    section = f"{major} > {b.text.strip()}"
            fresh_heading = False
            if b.block_type == "table":
                flush()
                chunks.extend(self._table_chunks(doc.name, section, b, len(chunks)))
                continue
            t = tk.encode(b.text + " ")
            toks += t
            pages += [b.page] * len(t)
        flush()
        return chunks

    # ── internals ───────────────────────────────────────────────────────────
    def _window(self, doc, section, toks, pages, start_idx) -> List[Chunk]:
        out, pos, step = [], 0, self.size - self.overlap
        while pos < len(toks):
            end = min(pos + self.size, len(toks))
            n = end - pos
            # drop tiny tails (they're already covered by the previous overlap) and trivial fragments
            if (pos > 0 and n < self.min_size) or (pos == 0 and n < 10):
                break
            text = tk.decode(toks[pos:end]).strip()
            breaks, last = [[0, pages[pos]]], pages[pos]
            for i in range(pos + 1, end):
                if pages[i] != last:
                    breaks.append([len(tk.decode(toks[pos:i])), pages[i]])
                    last = pages[i]
            out.append(Chunk(
                chunk_id=f"{doc}::{start_idx + len(out)}", doc_name=doc, page=pages[pos], page_end=pages[end - 1],
                section=section, text=text, chunk_index=start_idx + len(out), token_count=n,
                is_appendix=section.lower().startswith("appendix"), page_breaks=breaks))
            if end == len(toks):
                break
            pos += step
        return out

    def _table_chunks(self, doc, section, b: ParsedBlock, start_idx) -> List[Chunk]:
        caption, _, grid = b.text.rpartition("\n\n")
        lines = grid.split("\n")
        header, rows = lines[:2], lines[2:]
        groups, cur = [], []
        for r in rows:
            cur.append(r)
            if tk.count("\n".join(header + cur)) >= int(self.size * 1.5):
                groups.append(cur); cur = []
        if cur or not groups:
            groups.append(cur)
        out = []
        for g in groups:
            body = "\n".join(header + g)
            text = f"[TABLE in section: {section}]\n" + (f"{caption}\n" if caption else "") + body
            out.append(Chunk(
                chunk_id=f"{doc}::{start_idx + len(out)}", doc_name=doc, page=b.page, page_end=b.page, section=section,
                text=text, chunk_index=start_idx + len(out), token_count=tk.count(text), block_type="table",
                is_appendix=section.lower().startswith("appendix"), page_breaks=[[0, b.page]]))
        return out
