import { useState } from "react";
import { openPdf } from "../api";
import type { Grounded, Source } from "../types";

const CITE = /\[(S\d+(?:\s*,\s*S\d+)*)\]/g;
export const pages = (s: { page: number; page_end: number }) => (s.page === s.page_end ? `p.${s.page}` : `pp.${s.page}–${s.page_end}`);
const MODE: Record<string, string> = { focused: "best passages", multi_doc: "searched across documents", full_document: "whole document read" };
const short = (n: string) => n.replace(/\.pdf$/i, "").slice(0, 28);

/** Replace [S#] with "(doc p.N)" for plain-text export */
export function resolveText(g: Grounded): string {
  return g.answer.replace(CITE, (_m, ids: string) =>
    "(" + ids.split(",").map(i => g.sources[i.trim()]).filter(Boolean).map(s => `${s.doc_name} ${pages(s)}`).join("; ") + ")");
}

function Inline({ text, sources, onPick }: { text: string; sources: Record<string, Source>; onPick: (id: string) => void }) {
  const out: (string | JSX.Element)[] = [];
  let last = 0; let k = 0;
  for (const m of text.matchAll(CITE)) {
    out.push(...bold(text.slice(last, m.index), k++));
    for (const id of m[1].split(",").map(s => s.trim())) {
      const s = sources[id];
      if (s) out.push(<button key={`${k++}${id}`} className="chip" title={`${s.doc_name} · ${s.section}`} onClick={() => onPick(id)}>{short(s.doc_name)} {pages(s)}</button>);
    }
    last = (m.index ?? 0) + m[0].length;
  }
  out.push(...bold(text.slice(last), k++));
  return <>{out}</>;
}
const bold = (t: string, k: number) => t.split(/(\*\*[^*]+\*\*)/g).map((p, i) => p.startsWith("**") ? <strong key={`${k}-${i}`}>{p.slice(2, -2)}</strong> : p);

export default function Cited({ g }: { g: Grounded }) {
  const [active, setActive] = useState<string | null>(null);
  const lines = g.answer.split("\n");
  const cited = new Set(g.citations.map(c => c.source_id));
  const rest = Object.values(g.sources).filter(s => !cited.has(s.source_id));
  const act = active ? g.sources[active] : null;
  return (
    <div className="answer">
      {g.refused && <div className="banner warn">{g.refusal_reason === "model_declined"
        ? "Related passages were found, but the model did not find the answer in them. Check them under “Retrieved but not cited” below, or rephrase the question."
        : "Nothing in the indexed documents looks related to this question, so the model was not asked."}</div>}
      {lines.map((l, i) => {
        if (!l.trim()) return null;
        if (/^#{1,4}\s/.test(l)) return <h4 key={i}><Inline text={l.replace(/^#+\s/, "")} sources={g.sources} onPick={setActive} /></h4>;
        if (/^\s*[-*]\s/.test(l)) return <li key={i}><Inline text={l.replace(/^\s*[-*]\s/, "")} sources={g.sources} onPick={setActive} /></li>;
        return <p key={i}><Inline text={l} sources={g.sources} onPick={setActive} /></p>;
      })}
      {act && (
        <div className="passage">
          <div className="passage-head"><b>{act.doc_name}</b> · {pages(act)} · {act.section} <button className="link" onClick={() => openPdf(act.doc_name, act.page)}>Open PDF at p.{act.page}</button><button className="x" aria-label="Close passage" onClick={() => setActive(null)}>×</button></div>
          <pre>{act.text}</pre>
        </div>
      )}
      {(g.unverified_numbers?.length ?? 0) > 0 && <div className="banner warn">Check {g.unverified_numbers!.length === 1 ? "this figure" : "these figures"}: {g.unverified_numbers!.map(n => n.number).join(", ")}. Not written in the cited passage, so misread or calculated by the model.</div>}
      <div className="meta">
        {g.citations.length} cited source{g.citations.length === 1 ? "" : "s"} · citation coverage {Math.round(g.citation_coverage * 100)}%
        {g.retrieval_mode && ` · ${MODE[g.retrieval_mode] ?? g.retrieval_mode}`}
        {g.invalid_citations.length > 0 && <span className="bad"> · {g.invalid_citations.length} invalid citation(s) removed</span>}
      </div>
      {g.citations.length > 0 && (
        <details open><summary>Sources</summary>
          {g.citations.map(c => <button key={c.source_id} className="src" onClick={() => setActive(c.source_id)}><b>{c.doc_name}</b> <span className="pg">{pages(c)}</span> <span className="muted">{g.sources[c.source_id]?.section}</span></button>)}
        </details>)}
      {rest.length > 0 && (
        <details><summary>Retrieved but not cited ({rest.length})</summary>
          {rest.map(s => <button key={s.source_id} className="src muted" onClick={() => setActive(s.source_id)}>{s.doc_name} {pages(s)} · {s.section}</button>)}
        </details>)}
    </div>
  );
}
