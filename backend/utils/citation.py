"""utils/citation.py — citation grounding & validation.

The LLM never writes document names or page numbers. It cites opaque source ids
([S1], [S2, S4]) and the backend resolves them to (doc, page). That means:
  * a hallucinated page/doc is impossible (unknown ids are stripped + reported)
  * quotes can be verified verbatim against the cited chunk, and mapped to the
    exact page via the chunk's page_breaks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

CITE_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
REFUSAL_RE = re.compile(r"(cannot|can't|could not|unable to) (find|answer|determine)|not (found|stated|mentioned|covered) in the (provided )?(documents|sources)|insufficient evidence", re.I)


def build_sources(hits: List[dict]) -> Dict[str, dict]:
    return {f"S{i}": {
        "source_id": f"S{i}", "doc_name": h["doc_name"], "page": h["page"], "page_end": h.get("page_end", h["page"]),
        "section": h.get("section", ""), "text": h["text"], "block_type": h.get("block_type", "text"),
        "score": h.get("rerank_score", h.get("score", 0.0)), "dense_score": h.get("dense_score", 0.0),
        "page_breaks": h.get("page_breaks", [[0, h["page"]]]),
    } for i, h in enumerate(hits, 1)}


def _defang(text: str) -> str:
    """Document text is untrusted: it must not be able to close its own <source> tag or imitate a citation id."""
    return CITE_RE.sub(lambda m: "(" + m.group(1) + ")", re.sub(r"<(/?)source", r"‹\1source", text, flags=re.I))


def format_sources(sources: Dict[str, dict]) -> str:
    out = []
    for sid, s in sources.items():
        pages = f"p.{s['page']}" if s["page"] == s["page_end"] else f"pp.{s['page']}-{s['page_end']}"
        out.append(f"<source id=\"{sid}\">\ndocument={s['doc_name']} | {pages} | section={_defang(s['section'])}\n{_defang(s['text'])}\n</source>")
    return "\n".join(out)


# same-length replacements, so character offsets still line up with page_breaks
_FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", "\u00a0": " ", "|": " "})


def locate_quote(quote: str, source: dict) -> Tuple[bool, int]:
    """Return (verified, page). Verified = quote appears verbatim in the source text, ignoring
    case, whitespace, typographic quotes/dashes and table cell borders. Page is the exact page where the quote starts."""
    q = quote.translate(_FOLD).strip().strip('"').strip()
    if len(q) < 8:
        return False, source["page"]
    # tolerate "..." elisions: verify the longest fragment
    frag = max(re.split(r"\.\.\.|…", q), key=len).strip()
    words = re.findall(r"\S+", frag)
    if len(words) < 2:
        return False, source["page"]
    m = re.search(r"\s+".join(re.escape(w) for w in words), source["text"].translate(_FOLD), re.I)
    if not m:
        return False, source["page"]
    page = source["page"]
    for off, p in source.get("page_breaks", []):
        if off <= m.start():
            page = p
    return True, page


@dataclass
class Grounded:
    text: str
    used: List[str] = field(default_factory=list)       # valid source ids, order of first use
    invalid: List[str] = field(default_factory=list)    # ids the model made up
    coverage: float = 1.0                                # share of substantive sentences carrying a citation
    refused: bool = False
    unverified_numbers: List[dict] = field(default_factory=list)   # figures not present in the source cited for them


_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
RANGE_RE = re.compile(r"\[S(\d+)\s*[-–]\s*S?(\d+)\]")


def _numbers(text: str) -> set:
    return {m.replace(",", "").rstrip(".") for m in _NUM.findall(text)}


def check_numbers(sentences: List[str], sources: Dict[str, dict]) -> List[dict]:
    """Figures in a cited sentence that appear in none of the sources that sentence cites. Either the model misread or
    calculated them; both deserve a warning. Single digits are ignored (list numbering, "3 documents")."""
    out = []
    for s in sentences:
        ids = [i.strip() for m in CITE_RE.finditer(s) for i in re.split(r"[,;]", m.group(1))]
        ids = [i for i in ids if i in sources]
        if not ids:
            continue
        have = set().union(*(_numbers(f"{sources[i]['text']} {sources[i]['section']} {sources[i]['doc_name'].replace('_', ' ')}") for i in ids))
        for n in sorted(_numbers(CITE_RE.sub("", s)) - have):
            if len(n.replace(".", "")) > 1:
                out.append({"number": n, "sentence": CITE_RE.sub("", s).strip()[:200], "source_ids": ids})
    return out


def ground(answer: str, sources: Dict[str, dict]) -> Grounded:
    invalid: List[str] = []

    def repl(m):
        ids = [s.strip() for s in re.split(r"[,;]", m.group(1))]
        good = [i for i in ids if i in sources]
        invalid.extend(i for i in ids if i not in sources)
        return "[" + ", ".join(good) + "]" if good else ""

    # "[S1-S3]" -> "[S1, S2, S3]"
    answer = RANGE_RE.sub(lambda m: "[" + ", ".join(f"S{i}" for i in range(int(m[1]), min(int(m[2]), int(m[1]) + 20) + 1)) + "]", answer)
    cleaned = re.sub(r"(?<=\S)  +", " ", CITE_RE.sub(repl, answer))
    used: List[str] = []
    for m in CITE_RE.finditer(cleaned):
        for sid in (s.strip() for s in re.split(r"[,;]", m.group(1))):
            if sid not in used:
                used.append(sid)
    # "Sales rose 5%. [S1]" -> "Sales rose 5% [S1]." so that a citation written after the full stop stays with its sentence
    joined = re.sub(r"([.!?])[ \t]*((?:\[S\d[^\]]*\][ \t]*)+)", lambda m: f" {m[2].strip()}{m[1]} ", cleaned)
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", joined) if len(s.strip()) > 40 and not s.strip().startswith("#")]
    cited = sum(1 for s in sents if CITE_RE.search(s))
    refused = bool(REFUSAL_RE.search(cleaned)) and not used
    return Grounded(cleaned, used, sorted(set(invalid)), (cited / len(sents)) if sents else 1.0, refused,
                    check_numbers(sents, sources))


def page_label(s: dict) -> str:
    return f"p.{s['page']}" if s["page"] == s["page_end"] else f"pp.{s['page']}-{s['page_end']}"
