import { useState } from "react";
import { api, openPdf } from "../api";
import type { DocInfo, ExtractResult } from "../types";
import { useRun } from "./useRun";

const TYPES = [["risk", "Risk factors"], ["revenue", "Revenue / financial figures"], ["dates", "Dates & events"], ["entities", "Entities"], ["claims", "Key claims"], ["custom", "Custom…"]];
const HIDE = new Set(["doc_name", "page", "source_id", "quote", "quote_verified"]);

export default function ExtractView({ filter, docs }: { filter: string[]; docs: DocInfo[] }) {
  const [type, setType] = useState("risk");
  const [custom, setCustom] = useState("");
  const [full, setFull] = useState(true);
  const chosen = docs.filter(d => d.status === "ready" && (!filter.length || filter.includes(d.doc_name)));
  const passages = chosen.reduce((n, d) => n + (d.chunks ?? 0), 0);
  const { data, loading, error, run } = useRun<ExtractResult>();
  const cols = data ? Array.from(new Set(data.records.flatMap(r => Object.keys(r)))).filter(k => !HIDE.has(k)) : [];

  function csv() {
    if (!data) return;
    const all = [...cols, "doc_name", "page", "quote", "quote_verified"];
    const esc = (v: any) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const body = [all.join(","), ...data.records.map(r => all.map(c => esc(r[c])).join(","))].join("\n");
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\ufeff" + body], { type: "text/csv" })); a.download = `${type}_extraction.csv`; a.click();
  }
  return (
    <div>
      <div className="row">
        <select value={type} onChange={e => setType(e.target.value)}>{TYPES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
        {type === "custom" && <input value={custom} onChange={e => setCustom(e.target.value)} placeholder='e.g. List every stated revenue figure. Fields: "amount","year"' />}
        <button className="primary" disabled={loading || (type === "custom" && !custom)} onClick={() => run(() => api.extract(type, full ? "full" : "top", filter, custom))}>{loading ? "Extracting…" : "Extract"}</button>
        {data && <button onClick={csv}>Export CSV</button>}
      </div>
      <div className="picker" role="radiogroup" aria-label="How much to read">
        <label className={full ? "on" : ""}><input type="radio" name="scope" checked={full} onChange={() => setFull(true)} />Full scan: read every page</label>
        <label className={full ? "" : "on"}><input type="radio" name="scope" checked={!full} onChange={() => setFull(false)} />Quick scan: 24 best passages</label>
      </div>
      <div className="note">{full
        ? `Reads all ${passages} passages of ${filter.length ? `the ${chosen.length} selected` : `all ${chosen.length}`} document(s). Select documents on the left to read fewer.`
        : "Fast and cheap, but it can miss items. Use the full scan when you need every one."}</div>
      {error && <div className="banner err">{error}</div>}
      {data && <>
        <div className="meta">{data.records.length} records from {data.chunks_scanned} chunks / {data.docs_scanned} docs
          {data.complete && <span className="ok"> · every passage was read</span>}
          {data.unverified_quotes > 0 && <span className="bad"> · {data.unverified_quotes} with unverified quotes (flagged ⚠)</span>}</div>
        {data.failed_batches + data.truncated_batches > 0 && <div className="banner warn">This list is incomplete: {data.failed_batches + data.truncated_batches} of {data.batches} parts could not be read fully. Run it again, or select fewer documents.</div>}
        <div className="tablewrap"><table>
          <thead><tr>{cols.map(c => <th key={c}>{c}</th>)}<th>Document</th><th>Page</th><th>Evidence</th></tr></thead>
          <tbody>{data.records.map((r, i) => (
            <tr key={i} className={r.quote_verified ? "" : "unverified"}>
              {cols.map(c => <td key={c}>{String(r[c] ?? "—")}</td>)}
              <td>{r.doc_name}</td><td><button className="link" onClick={() => openPdf(r.doc_name, r.page)}>p.{r.page}</button></td>
              <td className="quote">{r.quote_verified ? "✓ " : "⚠ "}{r.quote}</td>
            </tr>))}</tbody></table></div>
        {data.records.length === 0 && <div className="note">Nothing found in the scanned chunks.</div>}
      </>}
    </div>
  );
}
