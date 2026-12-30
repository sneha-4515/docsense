"""Generate CANDIDATE benchmark questions (needs ingested corpus + OPENAI_API_KEY).

   python scripts/build_benchmark.py            -> data/benchmarks/candidates.json (reviewed=false)
   python scripts/review_benchmark.py           -> approve/edit/reject -> data/benchmarks/questions.json

LLM-written gold answers are DRAFTS. A human must verify each against the PDF page before it counts;
the evaluator ignores anything with reviewed=false. Quotas: 16 factual, 8 extraction, 10 cross_doc,
5 comparison, 6 claim (3 true / 3 altered-false), 5 unanswerable = 50.
"""
import argparse, json, random
from _common import ROOT
from core import llm
from core.config import get_settings
from core.embedder import Embedder
from core.retriever import Retriever
from utils.citation import build_sources, locate_quote

QUOTAS = {"factual": 16, "extraction": 8, "cross_doc": 10, "comparison": 5, "claim": 6, "unanswerable": 5}
TOPICS = ["supply chain risk and mitigation", "cybersecurity threats", "regulation and compliance", "revenue and financial performance",
          "model evaluation and benchmarks", "safety and alignment", "climate or environmental risk", "data privacy",
          "scaling and compute cost", "limitations and future work", "workforce and talent", "geopolitical risk"]

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--quick", action="store_true", help="~25 candidates instead of 50 (faster to review)")
a = ap.parse_args()
if a.quick:
    QUOTAS.update(factual=9, extraction=4, cross_doc=4, comparison=2, claim=4, unanswerable=2)
random.seed(a.seed)
emb = Embedder(); ret = Retriever(emb)
chunks = [c for c in emb.all_chunks() if c["token_count"] > 150]
assert chunks, "No chunks. Run scripts/ingest_all.py first."
text_chunks = [c for c in chunks if c["block_type"] == "text" and not c["is_appendix"]]
num_chunks = [c for c in chunks if sum(ch.isdigit() for ch in c["text"]) > 40]
out = []


def ask(system, user):
    try: return llm._json(llm._call_llm(system, user, 1500))
    except Exception as e: print("  gen failed:", str(e)[:80]); return None


def add(cat, q, **kw):
    out.append({"question_id": f"{cat[:3]}_{len(out)+1:03d}", "category": cat, "question": q, "reviewed": False, **kw})


GEN = 'Return ONLY JSON: {"question":str,"gold_answer":str,"gold_facts":[short exact strings from the passage],"evidence_quote":"verbatim span <=30 words"}'
for _ in range(QUOTAS["factual"]):
    c = random.choice(text_chunks)
    j = ask("You write exam questions answerable ONLY from the given passage (no outside knowledge, no 'according to the passage'). " + GEN, c["text"])
    if j:
        ok, page = locate_quote(j.get("evidence_quote", ""), build_sources([c])["S1"])
        add("factual", j["question"], gold_answer=j["gold_answer"], gold_facts=j.get("gold_facts", []),
            gold_pages=[{"doc": c["doc_name"], "page": page}], evidence=j.get("evidence_quote"), quote_found=ok)
for _ in range(QUOTAS["extraction"]):
    c = random.choice(num_chunks or text_chunks)
    j = ask("Write one question asking to LIST every numeric figure/date/named item of one kind in the passage, with the full list as gold_answer and each item in gold_facts. " + GEN, c["text"])
    if j:
        ok, page = locate_quote(j.get("evidence_quote", ""), build_sources([c])["S1"])
        add("extraction", j["question"], gold_answer=j["gold_answer"], gold_facts=j.get("gold_facts", []),
            gold_pages=[{"doc": c["doc_name"], "page": page}], evidence=j.get("evidence_quote"), quote_found=ok)
for cat, n_docs in (("cross_doc", 3), ("comparison", 2)):
    for t in random.sample(TOPICS, min(QUOTAS[cat], len(TOPICS))):
        hits = ret.search_across_docs(t, n_docs=n_docs, per_doc=1)
        if len({h["doc_name"] for h in hits}) < n_docs: continue
        ctx = "\n\n".join(f"DOC={h['doc_name']} PAGE={h['page']}\n{h['text']}" for h in hits)
        j = ask(f'Write ONE question like "Which {n_docs} documents discuss {t} and how do their approaches differ?" answerable from these excerpts, '
                'plus a gold_answer naming each document and its position. Return ONLY JSON {"question":str,"gold_answer":str}', ctx)
        if j: add(cat, j["question"], gold_answer=j["gold_answer"], gold_docs=sorted({h["doc_name"] for h in hits}),
                  gold_pages=[{"doc": h["doc_name"], "page": h["page"]} for h in hits],
                  note="Other documents may ALSO cover this topic; verify gold_docs is the complete set or the doc-recall metric will under-score correct answers.")
for i in range(QUOTAS["claim"]):
    c = random.choice(num_chunks or text_chunks); true = i % 2 == 0
    j = ask(("Write ONE claim that is exactly supported by the passage." if true else
             "Write ONE claim that looks like the passage but changes a key number/entity so it is FALSE.") +
            ' Return ONLY JSON {"claim":str,"evidence_quote":"verbatim span from passage"}', c["text"])
    if j: add("claim", j["claim"], gold_verdict="supported" if true else "unsupported",
              gold_pages=[{"doc": c["doc_name"], "page": c["page"]}], evidence=j.get("evidence_quote"))
for _ in range(QUOTAS["unanswerable"]):
    c = random.choice(text_chunks)
    j = ask('Write ONE plausible question on this document\'s topic whose answer is NOT in the passage and is unlikely to be in the document at all (e.g. a specific figure it never reports). Return ONLY JSON {"question":str}', c["text"])
    if j: add("unanswerable", j["question"], answerable=False, note="Search the corpus to confirm NO document answers this.")

p = get_settings().benchmark_dir / "candidates.json"
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
from collections import Counter
print(f"wrote {len(out)} candidates -> {p}\n{dict(Counter(q['category'] for q in out))}\nNext: python scripts/review_benchmark.py")
