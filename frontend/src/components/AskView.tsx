import { useState } from "react";
import { api } from "../api";
import type { Grounded } from "../types";
import Cited from "./Cited";
import { useRun } from "./useRun";

const EXAMPLES = ["Which 3 documents mention supply-chain risk, and how do their mitigation strategies differ?", "List every stated revenue figure with year and page.", "What limitations do the authors acknowledge?"];

export default function AskView({ filter }: { filter: string[] }) {
  const [q, setQ] = useState("");
  const [mode, setMode] = useState("auto");
  const [history, setHistory] = useState<{ q: string; g: Grounded }[]>([]);
  const { loading, error, run } = useRun<Grounded>();
  const ask = (text = q) => { if (text.trim().length < 3) return; run(async () => { const g = await api.query(text, filter, mode); setHistory(h => [{ q: text, g }, ...h]); setQ(""); return g; }); };
  return (
    <div>
      <div className="row">
        <textarea value={q} onChange={e => setQ(e.target.value)} placeholder="Ask a question about your documents…" rows={2}
          onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); } }} />
        <div className="col">
          <button className="primary" disabled={loading} onClick={() => ask()}>{loading ? "Searching…" : "Ask"}</button>
          <select value={mode} onChange={e => setMode(e.target.value)} title="Retrieval mode">
            <option value="auto">Auto</option><option value="focused">Focused</option><option value="multi_doc">Across documents</option>
          </select>
        </div>
      </div>
      {filter.length > 0 && <div className="note">Restricted to {filter.length} selected document(s).</div>}
      {error && <div className="banner err">{error}</div>}
      {history.length === 0 && <div className="examples">{EXAMPLES.map(e => <button key={e} onClick={() => ask(e)}>{e}</button>)}</div>}
      {history.map((h, i) => <div key={i} className="card"><div className="q">{h.q}</div><Cited g={h.g} /></div>)}
    </div>
  );
}
