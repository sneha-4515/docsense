"""core/retriever.py — hybrid retrieval.

  dense (embeddings)  +  BM25 (exact terms, numbers, names)
        -> Reciprocal Rank Fusion -> optional cross-encoder rerank.

Questions that point at a numbered item ("question 37", "Table 3", "Item 1A") also get the chunk that
carries that label pinned into the results: neither embeddings nor BM25 can tell "Q37." from "Q36.".

Also provides document-diverse retrieval for questions like
"Which 3 documents mention supply-chain risk?" where plain top-k would
return 8 chunks from a single document.
"""
from __future__ import annotations

import re
import threading
from collections import Counter, OrderedDict
from typing import Dict, List, Optional

import structlog
from rank_bm25 import BM25Okapi

from core.config import get_settings
from core.embedder import Embedder

log = structlog.get_logger()
_TOK = re.compile(r"[a-z0-9]+")
_ALNUM = re.compile(r"[a-z]+|\d+")
_reranker = None
_reranker_failed = False


STOPWORDS = frozenset("""a about above after again all also an and any are as at be been being below between both but by can could did do
does doing down each explain few find for from further give had has have having her here him his how i if in into is it its just list
many me mention more most much my no nor not of on one only or other our out over own please said say same she should show so some
such tell than that the their them then there these they this those through to too two under until up us use used using very was we
were what when where which while who whom why will with would you your document documents report reports page paper according""".split())

REF = re.compile(r"\b(question|q|item|section|article|clause|appendix|annex|table|figure|fig|chapter|exhibit|step|problem|exercise)"
                 r"\s*\.?\s*(?:no\.?|number|#)?\s*(\d+(?:\.\d+)*[a-z]?|[a-h])\b(?!\s*(?:'?\d{2}\b|\d{4}|fy|fiscal|of\s+\d{4}|results|earnings|revenue|sales))", re.I)
_QUESTION = {"question", "q", "problem", "exercise"}
_ALIASES = {"fig": "fig(?:ure|\\.)?", "figure": "fig(?:ure|\\.)?", "annex": "annex", "appendix": "appendix"}


def terms(text: str) -> List[str]:
    """BM25 tokens. "Q37" / "FY2022" / "10K" are indexed whole AND in parts, so "question 37" finds "Q37" and "2022" finds "FY2022"."""
    out = []
    for t in _TOK.findall(text.lower()):
        out.append(t)
        parts = _ALNUM.findall(t)
        if len(parts) > 1:
            out += ["question" if p == "q" else p for p in parts]
    return out


def label_patterns(query: str) -> List[re.Pattern]:
    """Regexes for the numbered items a question refers to; [] if it refers to none."""
    out = []
    for kind, num in REF.findall(query):
        if num.isalpha() and not num.isupper():       # "Appendix B" is a reference; "in this section a user" is not
            continue
        kind, n = kind.lower(), re.escape(num)
        if kind in _QUESTION:
            if not num[0].isdigit():
                continue
            # "Q37", "Q.37", "Question 37", or a line item "37." / "37)" that starts a sentence
            out.append(re.compile(rf"\bQ(?:uestion|ues)?\s*\.?\s*(?:no\.?\s*)?{n}(?![\d.]*\d)|(?:^|[\s|]){n}[.)]\s+(?=[A-Z(])", re.I))
        else:
            out.append(re.compile(rf"\b{_ALIASES.get(kind, kind)}\s*{n}(?![\w]|\.\d)", re.I))
    return out


def _get_reranker():
    global _reranker, _reranker_failed
    if _reranker is None and not _reranker_failed:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder(get_settings().reranker_model, max_length=512)
        except Exception as e:
            log.warning("reranker_unavailable", error=str(e)[:120])
            _reranker_failed = True
    return _reranker


def rrf(rank_lists: List[List[dict]], k: int = 60) -> List[dict]:
    scores: Dict[str, float] = {}
    best: Dict[str, dict] = {}
    for lst in rank_lists:
        for rank, h in enumerate(lst):
            scores[h["chunk_id"]] = scores.get(h["chunk_id"], 0.0) + 1.0 / (k + rank + 1)
            cur = best.get(h["chunk_id"])
            if cur is None or h.get("dense_score", 0) > cur.get("dense_score", 0):
                best[h["chunk_id"]] = dict(h)
    fused = sorted(best.values(), key=lambda h: scores[h["chunk_id"]], reverse=True)
    top = max(scores.values()) if scores else 1.0
    for h in fused:
        h["score"] = round(scores[h["chunk_id"]] / top, 4)
    return fused


class Retriever:
    def __init__(self, embedder: Embedder):
        self.e = embedder
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunks: List[dict] = []
        self._lock = threading.Lock()

    def invalidate(self) -> None:
        self._bm25 = None

    def _bm25_index(self):
        """(index, chunks) as one consistent pair, rebuilt after invalidate()."""
        with self._lock:
            if self._bm25 is None:
                self._bm25_chunks = self.e.all_chunks()
                corpus = [terms(f"{c['doc_name']} {c['section']} {c['text']}") or ["_"] for c in self._bm25_chunks]
                self._bm25 = BM25Okapi(corpus) if corpus else None
            return self._bm25, self._bm25_chunks

    def _bm25_search(self, query: str, n: int, doc_filter: Optional[List[str]]) -> List[dict]:
        index, chunks = self._bm25_index()
        q = [t for t in terms(query) if t not in STOPWORDS]
        if index is None or not q:
            return []
        sc = index.get_scores(q)
        out = []
        for i in sorted(range(len(sc)), key=lambda i: sc[i], reverse=True):
            if sc[i] <= 0 or len(out) >= n:
                break
            if not doc_filter or chunks[i]["doc_name"] in doc_filter:
                out.append(dict(chunks[i]))
        return out

    def _named_docs(self, query: str, doc_filter: Optional[List[str]] = None) -> List[str]:
        """Files the question names: "AMD's 2022 revenue" -> AMD_2022_10K.pdf. A year narrows several matches down.

        In a corpus of similar filings the right passage is often outranked by the same sentence from another company.
        Only words that are rare among file names count, so "report" or "2022" alone never select a file."""
        _, chunks = self._bm25_index()
        docs = sorted({c["doc_name"] for c in chunks if not doc_filter or c["doc_name"] in doc_filter})
        if len(docs) < 2:
            return []
        words = _TOK.findall(query.lower())
        q = set(terms(query)) | {a + b for a, b in zip(words, words[1:])}        # "Ulta Beauty" -> ULTABEAUTY_...
        names = {d: set(terms(d[:-4])) for d in docs}
        df = Counter(t for n in names.values() for t in n)
        out: List[str] = []
        for t in sorted(q):
            if len(t) < 2 or t.isdigit() or t in STOPWORDS or not 0 < df[t] <= max(1, min(3, len(docs) // 4)):
                continue
            match = [d for d in docs if t in names[d]]
            years = {y for y in q if re.fullmatch(r"(?:19|20)\d\d", y)}
            out += [d for d in match if names[d] & years] or match
        return list(dict.fromkeys(out))

    def _labelled(self, query: str, doc_filter: Optional[List[str]]) -> List[dict]:
        """Chunks that carry the numbered item the question refers to."""
        pats = label_patterns(query)
        if not pats:
            return []
        _, chunks = self._bm25_index()
        out = []
        for p in pats:
            found = [c for c in chunks if (not doc_filter or c["doc_name"] in doc_filter)
                     and (p.search(c["text"]) or p.search(c["section"]))]
            # a heading match beats a passing mention; then keep reading order
            out += sorted(found, key=lambda c: not p.match(c["section"]))[:200]
        return [dict(c) for c in out]

    # ── public API ──────────────────────────────────────────────────────────
    def search(self, query: str, top_k: int = 8, doc_filter: Optional[List[str]] = None,
               rerank: bool = True, hybrid: bool = True) -> List[dict]:
        pool = max(top_k * 4, 30)
        lists = [self.e.dense_search(query, pool, doc_filter)]
        if hybrid:
            lists.append(self._bm25_search(query, pool, doc_filter))
            named = self._named_docs(query, doc_filter)
            if named:       # extra votes, not a filter: passages from other files can still win
                lists += [self.e.dense_search(query, pool, named), self._bm25_search(query, pool, named)]
        fused = rrf(lists)
        if not fused:
            return []
        pinned = self._pin(query, fused, doc_filter, limit=max(1, min(3, top_k // 2)))
        if rerank and get_settings().enable_reranker and len(fused) > 1:
            rr = _get_reranker()
            if rr is not None:
                cand = fused[:max(40, top_k)]
                scores = rr.predict([(query, c["text"]) for c in cand])
                for c, s in zip(cand, scores):
                    c["rerank_score"] = round(float(s), 4)
                fused = sorted(cand, key=lambda c: c["rerank_score"], reverse=True)
        ids = {h["chunk_id"] for h in pinned}
        return (pinned + [h for h in fused if h["chunk_id"] not in ids])[:top_k]

    def _pin(self, query, fused, doc_filter, limit) -> List[dict]:
        labelled = self._labelled(query, doc_filter)
        if not labelled:
            return []
        rank = {h["chunk_id"]: i for i, h in enumerate(fused)}
        known = {h["chunk_id"]: h for h in fused}
        if not doc_filter:      # across a whole corpus many files have a "Table 3": only trust ones retrieval also found
            labelled = [h for h in labelled if h["chunk_id"] in rank]
        labelled.sort(key=lambda h: rank.get(h["chunk_id"], 10**6))
        out, seen = [], set()
        for h in labelled:
            if h["chunk_id"] not in seen and len(out) < limit:
                seen.add(h["chunk_id"])
                out.append({**known.get(h["chunk_id"], h), "label_match": True})
        return out

    def has_evidence(self, hits: List[dict], query: str = "") -> bool:
        """Gate: if nothing is even moderately related, refuse instead of letting the LLM guess.

        Any one signal is enough: embedding similarity, a positive rerank score, the numbered item the question
        names, or a hit containing most of the question's content words (exact names and codes embed poorly)."""
        thr = get_settings().min_dense_score
        if any(h.get("dense_score", 0) >= thr or h.get("rerank_score", -99) > 0 or h.get("label_match") for h in hits):
            return True
        want = {t for t in _TOK.findall(query.lower()) if t not in STOPWORDS}
        return len(want) >= 2 and any(len(want & set(terms(h["text"]))) >= 0.6 * len(want) for h in hits)

    def whole_documents(self, doc_names: List[str], max_tokens: int) -> List[dict]:
        """All chunks of the given documents in reading order, or [] if together they exceed max_tokens."""
        chunks = self.e.all_chunks(doc_names)
        return chunks if sum(c["token_count"] for c in chunks) <= max_tokens else []

    def search_across_docs(self, query: str, n_docs: int = 5, per_doc: int = 2,
                           doc_filter: Optional[List[str]] = None) -> List[dict]:
        """Best chunks from the n most relevant *distinct* documents."""
        hits = self.search(query, top_k=80, doc_filter=doc_filter)
        by_doc: "OrderedDict[str, List[dict]]" = OrderedDict()
        for h in hits:
            by_doc.setdefault(h["doc_name"], []).append(h)
        out: List[dict] = []
        for d in list(by_doc)[:n_docs]:
            out += by_doc[d][:per_doc]
        return out

    def search_per_doc(self, query: str, doc_names: List[str], per_doc: int = 3) -> Dict[str, List[dict]]:
        return {d: self.search(query, top_k=per_doc, doc_filter=[d]) for d in doc_names}
