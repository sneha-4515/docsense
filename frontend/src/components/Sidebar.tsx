import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { DocInfo } from "../types";

interface Props { docs: DocInfo[]; refresh: () => void; filter: string[]; setFilter: (f: string[]) => void }

export default function Sidebar({ docs, refresh, filter, setFilter }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [msg, setMsg] = useState("");
  const [job, setJob] = useState<string | null>(null);

  useEffect(() => {
    if (!job) return;
    const t = setInterval(async () => {
      try {
        const j = await api.job(job);
        const n = Object.values(j.files);
        setMsg(`Indexing: ${n.filter((f: any) => f.status === "ready" || f.status === "error").length}/${n.length} done`);
        refresh();
        if (j.status === "done") { setJob(null); setMsg(`Indexed ${n.filter((f: any) => f.status === "ready").length} of ${n.length} files`); }
      } catch (e: any) { setMsg(e.message); setJob(null); }
    }, 1500);
    return () => clearInterval(t);
  }, [job]);

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    try { const r = await api.upload(Array.from(files)); setJob(r.job_id); setMsg(`Uploading ${r.accepted.length} file(s)…${r.rejected.length ? ` Not accepted: ${r.rejected.map((x: any) => `${x.file} (${x.reason})`).join(", ")}` : ""}`); }
    catch (e: any) { setMsg(e.message); }
  }
  const toggle = (n: string) => setFilter(filter.includes(n) ? filter.filter(x => x !== n) : [...filter, n]);

  return (
    <aside>
      <div className="drop" role="button" tabIndex={0} onKeyDown={e => { if (e.key === "Enter" || e.key === " ") input.current?.click(); }} onClick={() => input.current?.click()} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); upload(e.dataTransfer.files); }}>
        <input ref={input} type="file" accept=".pdf" multiple hidden onChange={e => { upload(e.target.files); e.target.value = ""; }} />
        Drop PDFs or click to upload
      </div>
      {msg && <div className="note">{msg}</div>}
      <div className="side-title">Documents ({docs.filter(d => d.status === "ready").length}) {filter.length > 0 && <button className="link" onClick={() => setFilter([])}>clear filter</button>}</div>
      <div className="doclist">
        {docs.map(d => (
          <div key={d.doc_name} className={`doc ${filter.includes(d.doc_name) ? "sel" : ""}`}>
            <input type="checkbox" checked={filter.includes(d.doc_name)} disabled={d.status !== "ready"} onChange={() => toggle(d.doc_name)} title="Restrict questions to selected documents" />
            <div className="docname" title={d.error ?? d.doc_name}>
              {d.doc_name}
              <div className="muted small">
                {d.status === "ready" ? `${d.pages} pp · ${d.chunks} chunks${d.tables ? ` · ${d.tables} tables` : ""}${d.ocr_pages ? ` · ${d.ocr_pages} OCR` : ""}` : d.status === "error" ? <span className="bad">{d.error}</span> : d.status}
              </div>
            </div>
            <button className="x" title="Delete" aria-label={`Delete ${d.doc_name}`} onClick={async () => { if (confirm(`Delete ${d.doc_name}? This also removes the uploaded file.`)) { await api.remove(d.doc_name); setFilter(filter.filter(f => f !== d.doc_name)); refresh(); } }}>×</button>
          </div>
        ))}
        {docs.length === 0 && <div className="muted small pad">No documents yet.</div>}
      </div>
    </aside>
  );
}
