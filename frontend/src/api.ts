import type { DocInfo, EvalReport, ExtractResult, Grounded, VerifyResult } from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const KEY = import.meta.env.VITE_API_KEY ?? "";

/** FastAPI details come as a string, {message, rejected[]} (uploads) or a validation list. */
function explain(d: any): string {
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map(x => x.msg).filter(Boolean).join("; ");
  if (d?.rejected) return d.rejected.map((x: any) => `${x.file}: ${x.reason}`).join("; ");
  return d ? JSON.stringify(d) : "";
}

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { ...(KEY ? { "X-API-Key": KEY } : {}) };
  if (init.body && !(init.body instanceof FormData)) headers["Content-Type"] = "application/json";
  let r: Response;
  try { r = await fetch(BASE + path, { ...init, headers: { ...headers, ...(init.headers as object) } }); }
  catch { throw new Error("Cannot reach the backend. Check that it is still running."); }
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = explain(j.detail) || msg; } catch { /* keep statusText */ }
    throw new Error(msg);
  }
  return r.json();
}
const post = <T,>(p: string, body: unknown) => req<T>(p, { method: "POST", body: JSON.stringify(body) });

export const api = {
  docs: () => req<DocInfo[]>("/api/ingest/documents"),
  upload: (files: File[]) => { const f = new FormData(); files.forEach(x => f.append("files", x)); return req<{ job_id: string; accepted: string[]; rejected: any[] }>("/api/ingest/upload", { method: "POST", body: f }); },
  job: (id: string) => req<{ status: string; files: Record<string, any> }>(`/api/ingest/jobs/${id}`),
  remove: (name: string) => req<unknown>(`/api/ingest/documents/${encodeURIComponent(name)}`, { method: "DELETE" }),
  query: (question: string, doc_filter: string[], mode: string) => post<Grounded>("/api/query", { question, doc_filter: doc_filter.length ? doc_filter : null, mode }),
  extract: (extraction_type: string, scope: "top" | "full", doc_filter: string[], custom_prompt?: string) => post<ExtractResult>("/api/extract", { extraction_type, scope, doc_filter: doc_filter.length ? doc_filter : null, custom_prompt: custom_prompt || null }),
  compare: (topic: string, doc_names: string[]) => post<Grounded & { docs: string[] }>("/api/compare", { topic, doc_names }),
  verify: (claim: string) => post<VerifyResult>("/api/verify", { claim }),
  memo: (topic: string, doc_filter: string[]) => post<Grounded>("/api/memo", { topic, doc_filter: doc_filter.length ? doc_filter : null }),
  evalCount: () => req<{ total: number; reviewed: number; human_checked: number }>("/api/eval/questions"),
  evalRun: (use_judge: boolean) => post<EvalReport>("/api/eval/run", { use_judge }),
};

/** Open the original PDF at a page in a new tab. Fetched rather than linked, so the API key header is sent. */
export async function openPdf(name: string, page: number) {
  const tab = window.open("", "_blank");            // opened before the await, or browsers block it as a pop-up
  try {
    const r = await fetch(`${BASE}/api/ingest/documents/${encodeURIComponent(name)}/file`, { headers: KEY ? { "X-API-Key": KEY } : {} });
    if (!r.ok) throw new Error();
    const url = URL.createObjectURL(await r.blob());
    if (tab) tab.location.href = `${url}#page=${page}`;
    setTimeout(() => URL.revokeObjectURL(url), 10 * 60_000);
  } catch {
    if (tab) tab.document.body.textContent = `Could not open ${name}. The file may have been deleted, or the backend is not running.`;
  }
}
