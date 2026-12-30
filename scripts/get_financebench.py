"""Build a second, independent benchmark from FinanceBench (human-written questions, answers and evidence pages).

    python scripts/get_financebench.py      -> data/benchmarks/financebench.json

Only questions whose filing is in data/raw_pdfs are kept. The file is written locally and is NOT committed:
the questions belong to Patronus AI (https://github.com/patronus-ai/financebench, arXiv 2311.11944).
Then: python scripts/sweep.py --questions data/benchmarks/financebench.json
"""
import json
import httpx
from _common import ROOT
from core.config import get_settings

URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_open_source.jsonl"
s = get_settings()
have = {p.stem for p in s.raw_dir.glob("*.pdf")}
r = httpx.get(URL, timeout=60, follow_redirects=True)
r.raise_for_status()
out = []
for line in r.text.splitlines():
    q = json.loads(line)
    # FinanceBench pages are zero-indexed; ours start at 1
    pages = [{"doc": e.get("evidence_doc_name", e.get("doc_name", q["doc_name"])) + ".pdf", "page": e["evidence_page_num"] + 1} for e in q["evidence"]]
    if not {g["doc"][:-4] for g in pages} <= have:
        continue
    out.append({"question_id": q["financebench_id"], "category": "factual", "question": q["question"], "gold_answer": q["answer"],
                "gold_pages": pages, "reviewed": True, "human_checked": True, "reviewed_by": "FinanceBench annotators"})
p = s.benchmark_dir / "financebench.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"{len(out)} questions over {len({g['doc'] for q in out for g in q['gold_pages']})} filings -> {p}")
