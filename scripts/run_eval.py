"""python scripts/run_eval.py [--top-k 15] [--no-judge]   (runs the REVIEWED questions in data/benchmarks/questions.json)"""
import argparse, json, time
from _common import ROOT
from core.config import get_settings
from core.embedder import Embedder
from core.evaluation import run_benchmark
from core.retriever import Retriever

ap = argparse.ArgumentParser(); ap.add_argument("--top-k", type=int, default=15); ap.add_argument("--no-judge", action="store_true")
a = ap.parse_args()
s = get_settings()
qs = json.loads((s.benchmark_dir / "questions.json").read_text(encoding="utf-8"))
rep = run_benchmark(Retriever(Embedder()), qs, a.top_k, not a.no_judge)
print(json.dumps(rep["summary"], indent=2))
bad = [r for r in rep["results"] if r.get("retrieval_hit") is False or r.get("citation_recall") == 0 or r.get("invalid_citations")]
print(f"\n{len(bad)} questions with retrieval/citation problems (inspect these first):")
for r in bad[:15]: print(" -", r["question_id"], r["question"][:90])
out = s.benchmark_dir / "results" / f"run_{int(time.time())}.json"
out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(rep, indent=1), encoding="utf-8"); print("saved", out)
