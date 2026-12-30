import { useEffect, useState } from "react";
import { api } from "../api";
import type { EvalReport } from "../types";
import { useRun } from "./useRun";

const METRICS: [string, string, string][] = [
  ["retrieval_recall_pct", "Retrieval recall", "gold page inside a retrieved chunk"],
  ["citation_precision_pct", "Citation precision", "cited sources that cover a gold page"],
  ["citation_recall_pct", "Citation recall", "gold pages that the answer cites"],
  ["fact_exactness_pct", "Fact exactness", "gold facts found verbatim"],
  ["answer_completeness_pct", "Completeness (judge)", "LLM judge vs gold answer"],
  ["cross_doc_doc_recall_pct", "Cross-doc recall", "gold documents cited"],
  ["abstention_on_unanswerable_pct", "Abstention", "refuses unanswerable questions"],
  ["claim_verdict_accuracy_pct", "Verdict accuracy", "claim verification"],
  ["outside_knowledge_rate_pct", "Outside-knowledge rate", "lower is better"],
  ["invalid_citation_rate_pct", "Invalid-citation rate", "lower is better"],
];

export default function EvalView() {
  const [count, setCount] = useState<{ total: number; reviewed: number; human_checked: number } | null>(null);
  const [err, setErr] = useState("");
  const { data, loading, error, run } = useRun<EvalReport>();
  useEffect(() => { api.evalCount().then(setCount).catch(e => setErr(e.message)); }, []);
  const bad = data?.results.filter(r => r.retrieval_hit === false || r.citation_recall === 0 || r.invalid_citations?.length) ?? [];
  return (
    <div>
      {err && <div className="banner warn">{err}</div>}
      {count && <div className="note">{count.reviewed} of {count.total} benchmark questions are ready to score. {count.human_checked === count.total ? "A person has checked every gold answer."
        : `A person has checked ${count.human_checked} of the gold answers: treat scores as provisional until all are checked (scripts/review_benchmark.py).`}</div>}
      <div className="row"><button className="primary" disabled={loading || !count?.reviewed} onClick={() => run(() => api.evalRun(true))}>{loading ? "Running benchmark… (can take minutes)" : "Run benchmark"}</button></div>
      {error && <div className="banner err">{error}</div>}
      {data && <>
        <div className="meta">{data.summary.n_questions} questions · model {data.config.model} · top_k {data.config.top_k} · chunk {data.config.chunk_size}/{data.config.overlap}</div>
        <div className="metrics">{METRICS.map(([k, l, d]) => <div key={k} className="metric" title={d}><div className="val">{data.summary[k] == null ? "n/a" : `${data.summary[k]}%`}</div><div className="lbl">{l}</div></div>)}</div>
        <h4>Needs attention ({bad.length})</h4>
        <div className="tablewrap"><table><thead><tr><th>ID</th><th>Category</th><th>Question</th><th>Problem</th></tr></thead>
          <tbody>{bad.map(r => <tr key={r.question_id}><td>{r.question_id}</td><td>{r.category}</td><td>{r.question}</td>
            <td>{[r.retrieval_hit === false && "gold page not retrieved", r.citation_recall === 0 && "gold page not cited", r.invalid_citations?.length && "invalid citations"].filter(Boolean).join(", ")}</td></tr>)}</tbody></table></div>
      </>}
    </div>
  );
}
