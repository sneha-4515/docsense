"""api/routes/ask.py — Q&A, extraction, comparison, claim verification, memo."""
from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_retriever, require_api_key
from core import llm
from core.config import get_settings
from core.evaluation import answer_question
from core.retriever import Retriever
from models.schemas import CompareRequest, ExtractRequest, MemoRequest, QueryRequest, VerifyRequest

router = APIRouter(dependencies=[Depends(require_api_key)])

EXTRACT_QUERIES = {
    "risk": "risk factors threats uncertainties could adversely affect supply chain cybersecurity regulatory",
    "revenue": "total revenue net sales billion million fiscal year increased decreased",
    "dates": "date deadline effective milestone announced by 2024 2025 2030 year",
    "entities": "company organization agency commission ministry inc corp ltd chief executive",
    "claims": "we found results show conclude demonstrate evidence indicates",
}


def _public(res: dict) -> dict:
    res = dict(res)
    res.pop("hits", None)
    return res


@router.post("/query")
def query(req: QueryRequest, r: Retriever = Depends(get_retriever)):
    return _public(answer_question(r, req.question, req.top_k, req.doc_filter, req.mode))


@router.post("/extract")
def extract(req: ExtractRequest, r: Retriever = Depends(get_retriever)):
    """scope="full" reads every chunk of the selected documents, so nothing is missed because it ranked low.
    scope="top" reads only the best-matching chunks: quick and cheap, but not a complete list."""
    if req.extraction_type == "custom" and not (req.custom_prompt or "").strip():
        raise HTTPException(422, "Describe what to extract.")
    if req.scope == "full":
        hits = r.e.all_chunks(req.doc_filter)
        limit = get_settings().extract_max_chunks
        if len(hits) > limit:
            raise HTTPException(413, f"A full scan would read {len(hits)} passages, over the limit of {limit}. Select fewer documents, "
                                     "or use the quick scan. (The limit is EXTRACT_MAX_CHUNKS in backend/.env.)")
    else:
        q = req.custom_prompt if req.extraction_type == "custom" else EXTRACT_QUERIES[req.extraction_type.value]
        hits = r.search(q, top_k=req.top_k, doc_filter=req.doc_filter, rerank=False)
    if not hits:
        raise HTTPException(404, "No indexed documents match.")
    res = llm.extract_structured(req.extraction_type.value, hits, req.custom_prompt or "")
    rows = res["records"]
    return {"extraction_type": req.extraction_type, "scope": req.scope, **res, "chunks_scanned": len(hits),
            "docs_scanned": len({h["doc_name"] for h in hits}),
            "complete": req.scope == "full" and not res["failed_batches"] and not res["truncated_batches"],
            "unverified_quotes": sum(not x["quote_verified"] for x in rows)}


@router.post("/compare")
def compare(req: CompareRequest, r: Retriever = Depends(get_retriever)):
    per_doc = r.search_per_doc(req.topic, req.doc_names, req.per_doc)
    if not any(per_doc.values()):
        raise HTTPException(404, "None of the selected documents contain relevant text.")
    return {"topic": req.topic, "docs": req.doc_names, **llm.compare_documents(req.topic, per_doc)}


@router.post("/verify")
def verify(req: VerifyRequest, r: Retriever = Depends(get_retriever)):
    hits = r.search(req.claim, top_k=req.top_k)
    opp = llm.counter_claim(req.claim)           # retrieve for the opposite too, so contradictions can be found
    if opp:
        seen = {h["chunk_id"] for h in hits}
        hits += [h for h in r.search(opp, top_k=max(4, req.top_k // 2)) if h["chunk_id"] not in seen]
    if not hits:
        return {"claim": req.claim, "verdict": "unsupported", "confidence": 0, "reasoning": "No relevant text in the corpus.",
                "supporting_evidence": [], "contradicting_evidence": [], "caveats": [], "sources": {}, "verdict_adjusted": False}
    return llm.verify_claim(req.claim, hits)


@router.post("/memo")
def memo(req: MemoRequest, r: Retriever = Depends(get_retriever)):
    hits = r.search_across_docs(req.topic, n_docs=min(8, req.top_k), per_doc=2, doc_filter=req.doc_filter)
    if not hits:
        raise HTTPException(404, "No relevant text found.")
    return {"topic": req.topic, **llm.generate_memo(req.topic, hits)}
