"""Check the benchmark against the PDFs yourself.

    python scripts/review_benchmark.py

Goes through every question in data/benchmarks/questions.json that no person has checked yet, then any new drafts in
candidates.json. Progress is saved after each answer, so you can stop with q and carry on later.
"""
import json
from _common import ROOT
from core.config import get_settings

d = get_settings().benchmark_dir
qp, cp = d / "questions.json", d / "candidates.json"
load = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
save = lambda: qp.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
done = load(qp)
have = {q["question_id"] for q in done}
todo = [q for q in done if not q.get("human_checked")] + [q for q in load(cp) if q["question_id"] not in have]
print(f"{len(todo)} questions to check. PDFs: {get_settings().raw_dir}")

for i, q in enumerate(todo, 1):
    print("\n" + "=" * 90 + f"\n{i}/{len(todo)} [{q['category']}] {q['question']}")
    for k in ("gold_answer", "gold_facts", "gold_docs", "gold_pages", "gold_verdict", "evidence", "note"):
        if q.get(k) is not None:
            print(f"  {k}: {q[k]}")
    if q.get("quote_found") is False:
        print("  !! the evidence quote was NOT found in its passage: the gold page may be wrong")
    print("  -> open the PDF at the gold page and confirm before accepting")
    c = input("[y] correct  [e] edit the answer  [n] remove  [s] skip  [q] save and quit: ").strip().lower()
    if c == "q":
        break
    if c == "n":
        done = [x for x in done if x is not q]
    elif c in ("y", "e"):
        if c == "e":
            q["gold_answer"] = input("new gold answer: ").strip() or q.get("gold_answer")
            facts = input("gold_facts (comma-separated, blank to keep): ").strip()
            if facts:
                q["gold_facts"] = [f.strip() for f in facts.split(",")]
        q.update(reviewed=True, human_checked=True, reviewed_by="a person")
        if not any(x is q for x in done):
            done.append(q)
    save()
save()
print(f"\n{sum(bool(q.get('human_checked')) for q in done)} of {len(done)} questions checked by a person -> {qp}")
