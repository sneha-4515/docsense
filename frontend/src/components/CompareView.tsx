import { useState } from "react";
import { api } from "../api";
import type { DocInfo, Grounded } from "../types";
import Cited from "./Cited";
import { useRun } from "./useRun";

export default function CompareView({ docs }: { docs: DocInfo[] }) {
  const ready = docs.filter(d => d.status === "ready");
  const [sel, setSel] = useState<string[]>([]);
  const [topic, setTopic] = useState("");
  const { data, loading, error, run } = useRun<Grounded>();
  const toggle = (n: string) => setSel(s => s.includes(n) ? s.filter(x => x !== n) : s.length < 8 ? [...s, n] : s);
  return (
    <div>
      <div className="picker">{ready.map(d => <label key={d.doc_name} className={sel.includes(d.doc_name) ? "on" : ""}><input type="checkbox" checked={sel.includes(d.doc_name)} onChange={() => toggle(d.doc_name)} />{d.doc_name}</label>)}
        {ready.length === 0 && <span className="muted">Upload documents first.</span>}</div>
      <div className="row"><input value={topic} onChange={e => setTopic(e.target.value)} placeholder="Topic, e.g. supply-chain risk mitigation strategies" />
        <button className="primary" disabled={loading || sel.length < 2 || topic.length < 3} onClick={() => run(() => api.compare(topic, sel))}>{loading ? "Comparing…" : `Compare ${sel.length || ""} docs`}</button></div>
      {sel.length === 1 && <div className="note">Select at least 2 documents.</div>}
      {error && <div className="banner err">{error}</div>}
      {data && <div className="card"><Cited g={data} /></div>}
    </div>
  );
}
