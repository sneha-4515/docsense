import json
import pytest
from core import llm
from core.evaluation import answer_question, is_cross_doc, run_benchmark
from utils.citation import build_sources, ground, locate_quote


# ── retrieval ────────────────────────────────────────────────────────────────
def test_retrieval_finds_right_document_and_page(indexed):
    hits = indexed.search("single-source supplier in Taiwan could halt production", top_k=3, rerank=False)
    assert hits[0]["doc_name"] == "acme_annual_report.pdf" and hits[0]["page"] == 2


def test_header_footer_noise_not_retrievable(indexed):
    for h in indexed.search("Confidential Annual Report Page 2", top_k=10, rerank=False):
        assert "Confidential" not in h["text"]


def test_exact_number_found_via_bm25(indexed):
    hits = indexed.search("total revenue 4.2 billion fiscal 2023", top_k=3, rerank=False)
    assert any("4.2 billion" in h["text"] or "4.2B" in h["text"] for h in hits)


def test_no_evidence_gate(indexed):
    hits = indexed.search("zebra quantum plumbing xylophone", top_k=5, rerank=False)
    assert not indexed.has_evidence(hits)


def test_cross_document_retrieval_returns_distinct_docs(indexed):
    hits = indexed.search_across_docs("supply chain risk mitigation", n_docs=2, per_doc=1)
    assert {h["doc_name"] for h in hits} == {"acme_annual_report.pdf", "initech_notes.pdf"}


def test_doc_filter(indexed):
    hits = indexed.search("supply chain", top_k=5, doc_filter=["initech_notes.pdf"], rerank=False)
    assert hits and {h["doc_name"] for h in hits} == {"initech_notes.pdf"}


def test_cross_doc_intent_detection():
    assert is_cross_doc("Which 3 documents mention supply-chain risk?")
    assert not is_cross_doc("What was ACME revenue in 2023?")


# ── citation grounding ───────────────────────────────────────────────────────
def _src():
    return build_sources([{"doc_name": "a.pdf", "page": 4, "page_end": 5, "section": "s", "text": "Revenue was $4.2 billion in 2023.", "page_breaks": [[0, 4]]},
                          {"doc_name": "b.pdf", "page": 9, "page_end": 9, "section": "s", "text": "Other text here.", "page_breaks": [[0, 9]]}])


def test_ground_strips_hallucinated_ids():
    g = ground("Revenue was $4.2 billion in fiscal 2023 as reported by the company [S1]. A made up fact appears here in this sentence too [S7].", _src())
    assert g.used == ["S1"] and g.invalid == ["S7"] and "S7" not in g.text


def test_ground_multi_cite_and_coverage():
    g = ground("Revenue was $4.2 billion in fiscal 2023 as reported by the company [S1, S2]. This second sentence has no citation at all and is long enough.", _src())
    assert g.used == ["S1", "S2"] and 0.4 < g.coverage < 0.6


def test_refusal_detected():
    assert ground("I cannot find this in the provided documents.", _src()).refused


def test_quote_verification():
    s = _src()["S1"]
    assert locate_quote("Revenue was $4.2   billion in 2023", s)[0]
    assert not locate_quote("Revenue was $9.9 billion in 2023", s)[0]


# ── pipeline with mocked LLM ─────────────────────────────────────────────────
def test_answer_resolves_citations_and_flags_fake_ones(indexed, monkeypatch):
    monkeypatch.setattr(llm, "_call_llm", lambda *a, **k: "ACME reported total revenue of $4.2 billion in fiscal 2023 according to the filing [S1]. It also claimed a fake thing about moons and tides [S99].")
    r = answer_question(indexed, "What was ACME total revenue in fiscal 2023?")
    assert r["citations"] and r["citations"][0]["doc_name"] == "acme_annual_report.pdf"
    assert r["invalid_citations"] == ["S99"] and "[S99]" not in r["answer"]


def test_refuses_without_calling_llm_when_no_evidence(indexed, monkeypatch):
    def boom(*a, **k): raise AssertionError("LLM must not be called without evidence")
    monkeypatch.setattr(llm, "_call_llm", boom)
    r = answer_question(indexed, "zebra quantum plumbing xylophone")
    assert r["refused"] and r["citations"] == []


def test_extraction_drops_fake_sources_and_verifies_quotes(indexed, monkeypatch):
    hits = indexed.search("risk supply chain single-source supplier", top_k=3, rerank=False)
    idx = next(i for i, h in enumerate(hits, 1) if "single-source" in h["text"])
    out = json.dumps([
        {"source_id": f"S{idx}", "risk": "Supplier concentration", "quote": "Supply chain disruption from a single-source supplier in Taiwan could halt ACME production"},
        {"source_id": f"S{idx}", "risk": "Invented", "quote": "ACME will go bankrupt next quarter for sure"},
        {"source_id": "S42", "risk": "Ghost", "quote": "does not matter"}])
    monkeypatch.setattr(llm, "_call_llm", lambda *a, **k: out)
    rows = llm.extract_structured("risk", hits)["records"]
    assert [r["risk"] for r in rows] == ["Supplier concentration", "Invented"]          # ghost source dropped
    assert rows[0]["quote_verified"] and rows[0]["page"] == 2 and not rows[1]["quote_verified"]


def test_verify_guardrail_downgrades_unverified_support(indexed, monkeypatch):
    hits = indexed.search("ACME revenue", top_k=3, rerank=False)
    fake = json.dumps({"verdict": "supported", "confidence": 95, "reasoning": "x",
                       "evidence": [{"source_id": "S1", "stance": "supports", "quote": "ACME revenue was ten trillion dollars"}], "caveats": []})
    monkeypatch.setattr(llm, "_call_llm", lambda *a, **k: fake)
    r = llm.verify_claim("ACME revenue was ten trillion dollars", hits)
    assert r["verdict"] == "unsupported" and r["verdict_adjusted"]


def test_verify_supported_with_contradiction_becomes_partial(indexed, monkeypatch):
    hits = indexed.search("ACME total revenue fiscal 2023", top_k=3, rerank=False)
    good = next((i, h) for i, h in enumerate(hits, 1) if "4.2 billion" in h["text"])
    q = "ACME reported total revenue of $4.2 billion in fiscal 2023"
    fake = json.dumps({"verdict": "supported", "confidence": 90, "reasoning": "x", "caveats": [],
                       "evidence": [{"source_id": f"S{good[0]}", "stance": "supports", "quote": q},
                                    {"source_id": f"S{good[0]}", "stance": "contradicts", "quote": "up from $3.8 billion in fiscal 2022"}]})
    monkeypatch.setattr(llm, "_call_llm", lambda *a, **k: fake)
    r = llm.verify_claim("claim", hits)
    assert r["verdict"] == "partially_supported" and r["verdict_adjusted"]


# ── evaluation metrics ───────────────────────────────────────────────────────
def test_benchmark_metrics(indexed, monkeypatch):
    monkeypatch.setattr(llm, "_call_llm", lambda s, u, *a, **k: "ACME reported total revenue of $4.2 billion in fiscal 2023 per the filing [S1].")
    monkeypatch.setattr(llm, "judge_answer", lambda *a, **k: {"complete": True, "consistent": True, "used_outside_knowledge": False})
    qs = [
        {"question_id": "q1", "category": "factual", "question": "What was ACME total revenue in fiscal 2023?", "gold_answer": "$4.2 billion",
         "gold_facts": ["$4.2 billion"], "gold_pages": [{"doc": "acme_annual_report.pdf", "page": 3}], "reviewed": True},
        {"question_id": "q2", "category": "unanswerable", "question": "zebra quantum plumbing xylophone", "reviewed": True},
        {"question_id": "q3", "category": "factual", "question": "unreviewed item", "gold_answer": "x", "reviewed": False},
    ]
    rep = run_benchmark(indexed, qs)
    s = rep["summary"]
    assert s["n_questions"] == 2                                  # unreviewed skipped
    assert s["retrieval_recall_pct"] == 100.0 and s["fact_exactness_pct"] == 100.0
    assert s["abstention_on_unanswerable_pct"] == 100.0


def test_eval_gold_page_miss_is_scored_zero(indexed, monkeypatch):
    monkeypatch.setattr(llm, "_call_llm", lambda *a, **k: "ACME reported total revenue of $4.2 billion in fiscal 2023 per the filing [S1].")
    monkeypatch.setattr(llm, "judge_answer", lambda *a, **k: {"complete": True, "consistent": True, "used_outside_knowledge": False})
    q = [{"question_id": "q1", "category": "factual", "question": "ACME total revenue fiscal 2023", "gold_answer": "x",
          "gold_pages": [{"doc": "globex_policy.pdf", "page": 1}], "reviewed": True}]
    s = run_benchmark(indexed, q)["summary"]
    assert s["citation_recall_pct"] == 0.0
