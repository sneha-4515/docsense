"""core/evaluation.py — benchmark runner.

Deterministic metrics (no LLM involved, so they cannot be flattered by a lenient judge):
  retrieval_recall   gold page falls inside a retrieved chunk's page range
  citation_precision share of the answer's cited sources that cover a gold page
  citation_recall    share of gold pages covered by a cited source
  fact_exactness     share of gold_facts found verbatim (normalised) in the answer
  doc_recall         (cross-doc) share of gold documents cited
  abstention         (unanswerable) answer refuses instead of guessing
  verdict_accuracy   (claim verification) verdict == gold_verdict
LLM-judged (rubric against gold answer): completeness, consistency, outside-knowledge use.

Benchmark item schema (data/benchmarks/questions.json):
 {"question_id","category":"factual|extraction|cross_doc|comparison|claim|unanswerable","question",
  "gold_answer","gold_facts":[...],"gold_pages":[{"doc","page"}],"gold_docs":[...],"gold_verdict":null,
  "min_docs":null,"answerable":true,"reviewed":true,"reviewed_by":"...","human_checked":false}
Only items with reviewed=true are scored; human_checked says whether a person has confirmed the gold answer.
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from typing import Dict, List, Optional

from core import llm
from core.config import get_settings
from core.retriever import Retriever

CROSS_DOC_HINT = re.compile(r"\b(which ((\d+|two|three|four|five|of the) )?(documents|reports|papers|filings|companies|files)|"
                            r"across (all )?(the )?(documents|reports|papers|filings|companies)|each (document|report|paper|filing|company)|"
                            r"(all|both) (the )?(documents|reports|papers|filings|companies)|how (do|does|did) .* (differ|compare)|compare .* (and|with|to|across))\b", re.I)


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[,$]", "", t.lower())).strip()


def covers(hit_or_src: dict, doc: str, page: int) -> bool:
    return hit_or_src["doc_name"] == doc and hit_or_src["page"] <= page <= hit_or_src.get("page_end", hit_or_src["page"])


def is_cross_doc(q: str) -> bool:
    return bool(CROSS_DOC_HINT.search(q))


def answer_question(retriever: Retriever, question: str, top_k: int = 15, doc_filter=None, mode: str = "auto") -> dict:
    """Single entry point used by the API and the evaluator, so both measure the same pipeline."""
    multi = mode == "multi_doc" or (mode == "auto" and is_cross_doc(question))
    if doc_filter and mode == "auto":
        # The user picked short documents: send them whole. Nothing can be missed by ranking, and no gate is needed.
        whole = retriever.whole_documents(doc_filter, get_settings().full_context_tokens)
        if whole:
            return {**llm.answer_with_citations(question, whole), "hits": whole, "retrieval_mode": "full_document"}
    if multi:
        m = re.search(r"\bwhich (\d+)\b", question, re.I)
        n_docs = min(10, max(6, int(m.group(1)) + 3 if m else 0))      # a few spare, so the model can reject weak ones
        hits = retriever.search_across_docs(question, n_docs=n_docs, per_doc=2, doc_filter=doc_filter)
    else:
        hits = retriever.search(question, top_k=top_k, doc_filter=doc_filter)
    name = "multi_doc" if multi else "focused"
    if not hits or not (doc_filter or retriever.has_evidence(hits, question)):
        return {**llm.refusal_result("no_match"), "hits": hits, "retrieval_mode": name}
    return {**llm.answer_with_citations(question, hits), "hits": hits, "retrieval_mode": name}


def _mean(xs): xs = [x for x in xs if x is not None]; return round(100 * sum(xs) / len(xs), 1) if xs else None


def run_benchmark(retriever: Retriever, questions: List[dict], top_k: int = 15, use_judge: bool = True,
                  allow_unreviewed: bool = False) -> dict:
    results = []
    for q in questions:
        if not allow_unreviewed and not q.get("reviewed"):
            continue
        cat = q.get("category", "factual")
        gold_pages = q.get("gold_pages", [])
        r: Dict = {"question_id": q["question_id"], "category": cat, "question": q["question"]}
        t0 = time.time()
        if cat == "claim":
            hits = retriever.search(q["question"], top_k=top_k)
            v = llm.verify_claim(q["question"], hits) if hits else {"verdict": "unsupported"}
            r.update(answer=v.get("reasoning", ""), verdict=v["verdict"], verdict_correct=v["verdict"] == q.get("gold_verdict"))
            cited = [s for s in v.get("sources", {}).values()]
            res = {"hits": hits, "citations": [], "sources": v.get("sources", {})}
            r["retrieval_mode"] = "focused"
        else:
            res = answer_question(retriever, q["question"], top_k)
            r.update(answer=res["answer"], refused=res["refused"], invalid_citations=res["invalid_citations"],
                     citation_coverage=res["citation_coverage"], retrieval_mode=res["retrieval_mode"])
            cited = [res["sources"][c["source_id"]] for c in res["citations"]]
        hits = res["hits"]
        if cat == "unanswerable":
            r["abstained"] = bool(res.get("refused"))
        if gold_pages:
            r["retrieval_hit"] = any(covers(h, g["doc"], g["page"]) for h in hits for g in gold_pages)
            if cat != "claim":
                matching = [s for s in cited if any(covers(s, g["doc"], g["page"]) for g in gold_pages)]
                r["citation_precision"] = (len(matching) / len(cited)) if cited else 0.0
                r["citation_recall"] = sum(any(covers(s, g["doc"], g["page"]) for s in cited) for g in gold_pages) / len(gold_pages)
        if q.get("gold_facts") and cat != "claim":
            a = norm(r["answer"])
            r["fact_exactness"] = sum(norm(f) in a for f in q["gold_facts"]) / len(q["gold_facts"])
        if q.get("gold_docs") and cat != "claim":
            cd = {s["doc_name"] for s in cited}
            # min_docs: "which 3 documents..." is complete with any 3 of the documents that qualify
            r["doc_recall"] = min(1.0, len(cd & set(q["gold_docs"])) / q.get("min_docs", len(q["gold_docs"])))
        if use_judge and cat not in ("unanswerable", "claim") and q.get("gold_answer"):
            j = llm.judge_answer(q["question"], q["gold_answer"], r["answer"])
            r.update(complete=bool(j.get("complete")), consistent=bool(j.get("consistent")),
                     used_outside_knowledge=bool(j.get("used_outside_knowledge")), judge_notes=j.get("notes", ""))
        r["seconds"] = round(time.time() - t0, 2)
        results.append(r)

    def col(key, cats=None):
        return _mean([(1.0 if r[key] is True else 0.0 if r[key] is False else r[key])
                      for r in results if key in r and (not cats or r["category"] in cats)])

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    summary = {
        "n_questions": len(results),
        "retrieval_recall_pct": col("retrieval_hit"),
        "citation_precision_pct": col("citation_precision"),
        "citation_recall_pct": col("citation_recall"),
        "fact_exactness_pct": col("fact_exactness"),
        "answer_completeness_pct": col("complete"),
        "consistency_pct": col("consistent"),
        "outside_knowledge_rate_pct": col("used_outside_knowledge"),
        "cross_doc_doc_recall_pct": col("doc_recall", {"cross_doc", "comparison"}),
        "abstention_on_unanswerable_pct": col("abstained"),
        "claim_verdict_accuracy_pct": col("verdict_correct"),
        "invalid_citation_rate_pct": _mean([1.0 if r.get("invalid_citations") else 0.0 for r in results if "invalid_citations" in r]),
        "per_category_counts": {k: len(v) for k, v in by_cat.items()},
    }
    return {"summary": summary, "results": results, "config": {"top_k": top_k, "model": get_settings().llm_model,
            "chunk_size": get_settings().chunk_size, "overlap": get_settings().chunk_overlap, "judge": use_judge}}
