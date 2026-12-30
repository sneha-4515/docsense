"""Retrieval tuning sweep: which chunk size / retrieval mode finds the gold evidence best?

    python scripts/sweep.py                       # defaults: chunk 128/256/512/1024 x dense|hybrid|hybrid+rerank
    python scripts/sweep.py --sizes 384 768 --top-k 5 --modes dense hybrid

Retrieval-only (no LLM calls, so it is free and fast). Uses the REVIEWED questions in data/benchmarks/questions.json.

FAIRNESS: bigger chunks inflate a naive "gold page is inside a retrieved chunk" metric twice over, because each chunk
covers more pages and k chunks carry more text. So
  * when a question has an `evidence` quote, a hit means the retrieved chunk CONTAINS that quote (chunk-size independent);
    questions without one (cross-doc, FinanceBench) fall back to page coverage;
  * besides recall@k we report recall@budget: hits within the first --budget tokens of ranked text. Compare configurations
    on that column, since it holds what the LLM is sent constant.
"""
import argparse, json, pickle, shutil, time
from pathlib import Path
from _common import ROOT
from core.chunker import Chunker
from core.config import get_settings
from core.embedder import Embedder
from core.retriever import Retriever
from utils.citation import locate_quote
from utils.pdf_parser import PDFParser

MODES = {"dense": dict(hybrid=False, rerank=False), "hybrid": dict(hybrid=True, rerank=False), "hybrid+rerank": dict(hybrid=True, rerank=True)}


def is_hit(q: dict, h: dict) -> bool:
    if q.get("evidence"):
        return locate_quote(q["evidence"], {"text": h["text"], "page": h["page"], "page_breaks": h.get("page_breaks", [])})[0] and \
               any(h["doc_name"] == g["doc"] for g in q.get("gold_pages", [{"doc": h["doc_name"]}]))
    return any(h["doc_name"] == g["doc"] and h["page"] <= g["page"] <= h.get("page_end", h["page"]) for g in q.get("gold_pages", []))


def evaluate(ret: Retriever, qs, top_k, mode, budget):
    at_k, at_budget, rr, toks = 0, 0, 0.0, 0
    for q in qs:
        res = ret.search(q["question"], top_k=60, **MODES[mode])
        toks += sum(h["token_count"] for h in res[:top_k])
        used = 0
        for rank, h in enumerate(res, 1):
            used += h["token_count"]
            if is_hit(q, h):
                at_k += rank <= top_k; at_budget += used <= budget; rr += 1 / rank
                break
    n = len(qs)
    return dict(recall=100 * at_k / n, budget=100 * at_budget / n, mrr=rr / n, tokens=toks // n)


ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512, 1024])
ap.add_argument("--overlap-ratio", type=float, default=0.125)
ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
ap.add_argument("--top-k", type=int, default=15)
ap.add_argument("--budget", type=int, default=3000, help="tokens of ranked text for recall@budget")
ap.add_argument("--questions", default=None)
ap.add_argument("--fresh", action="store_true", help="rebuild sweep indexes and parse cache")
a = ap.parse_args()

s = get_settings()
qp = a.questions or str(s.benchmark_dir / "questions.json")
qs = [q for q in json.loads(Path(qp).read_text(encoding="utf-8")) if q.get("reviewed") and q.get("category") != "unanswerable" and (q.get("gold_pages") or q.get("evidence"))]
assert qs, "No reviewed questions with gold evidence. Run build_benchmark.py + review_benchmark.py first."
print(f"{len(qs)} questions | embeddings={s.embedding_backend}:{s.embedding_model} | top_k={a.top_k}")

work = s.data_dir / "sweeps"; work.mkdir(parents=True, exist_ok=True)
cache = work / "parsed.pkl"
if a.fresh and work.exists():
    shutil.rmtree(work); work.mkdir()
if cache.exists():
    parsed = pickle.loads(cache.read_bytes()); print(f"parsed {len(parsed)} docs (cached)")
else:
    pdfs = sorted(s.raw_dir.glob("*.pdf")); parser = PDFParser(s.filter_headers_footers, s.preserve_tables, s.ocr_enabled, s.ocr_image_coverage)
    parsed = []
    for i, p in enumerate(pdfs, 1):
        try: parsed.append(parser.parse(p)); print(f"  parsed {i}/{len(pdfs)} {p.name}")
        except Exception as e: print("  skip", p.name, e)
    cache.write_bytes(pickle.dumps(parsed))

rows = []
for cs in a.sizes:
    ov = int(cs * a.overlap_ratio); d = work / f"cs{cs}_ov{ov}"
    emb = Embedder(persist_dir=d)
    t0 = time.time()
    if d.exists() and emb.count() > 0:
        print(f"[chunk {cs}/{ov}] reusing index ({emb.count()} chunks)")
    else:
        ch = Chunker(cs, ov, min(50, cs // 4), s.section_boundary_aware)
        chunks = [c for doc in parsed for c in ch.chunk_document(doc)]
        emb.add_chunks(chunks); print(f"[chunk {cs}/{ov}] indexed {len(chunks)} chunks in {time.time()-t0:.0f}s")
    ret = Retriever(emb)
    for m in a.modes:
        r = evaluate(ret, qs, a.top_k, m, a.budget); r.update(chunk=cs, overlap=ov, mode=m, chunks=emb.count()); rows.append(r)
        print(f"   {m:14} recall@{a.top_k}={r['recall']:5.1f}%  recall@{a.budget}tok={r['budget']:5.1f}%  MRR={r['mrr']:.3f}  ctx_tokens/q={r['tokens']}")

best = max(rows, key=lambda r: (r["budget"], r["mrr"], -r["tokens"]))
md = [f"| chunk/overlap | retrieval | recall@{a.top_k} | recall@{a.budget} tokens | MRR | ctx tokens/query | chunks |", "|---|---|---|---|---|---|---|"]
md += [f"| {r['chunk']}/{r['overlap']} | {r['mode']} | {r['recall']:.1f}% | {r['budget']:.1f}% | {r['mrr']:.3f} | {r['tokens']} | {r['chunks']} |" for r in rows]
md += ["", f"Best: chunk {best['chunk']}/{best['overlap']} with {best['mode']} -> recall@{a.budget} tokens {best['budget']:.1f}%, MRR {best['mrr']:.3f}",
       f"N = {len(qs)} questions over {len(parsed)} documents; embeddings {s.embedding_backend}:{s.embedding_model}"]
out = s.benchmark_dir / "results" / f"sweep_{int(time.time())}.md"; out.parent.mkdir(exist_ok=True, parents=True); out.write_text("\n".join(md), encoding="utf-8")
print("\n" + "\n".join(md) + f"\n\nsaved {out}")
