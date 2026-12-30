import { useState } from "react";
import { api, openPdf } from "../api";
import type { Evidence, VerifyResult } from "../types";
import { useRun } from "./useRun";

const LABEL = { supported: "Supported", partially_supported: "Partially supported", unsupported: "Unsupported" } as const;
const Ev = ({ title, items, cls }: { title: string; items: Evidence[]; cls: string }) => items.length === 0 ? null : (
  <div><h4 className={cls}>{title} ({items.length})</h4>
    {items.map((e, i) => <div key={i} className="ev"><b>{e.doc_name}</b> · <button className="link" onClick={() => openPdf(e.doc_name, e.page)}>p.{e.page}</button> <span className={e.quote_verified ? "ok" : "bad"}>{e.quote_verified ? "✓ verbatim" : "⚠ quote not found in source"}</span><div className="quote">“{e.text}”</div></div>)}
  </div>);

export default function VerifyView() {
  const [claim, setClaim] = useState("");
  const { data, loading, error, run } = useRun<VerifyResult>();
  return (
    <div>
      <textarea value={claim} onChange={e => setClaim(e.target.value)} rows={3} placeholder="Paste a claim to check against the corpus…" />
      <div className="row"><button className="primary" disabled={loading || claim.length < 5} onClick={() => run(() => api.verify(claim))}>{loading ? "Checking evidence…" : "Verify claim"}</button></div>
      {error && <div className="banner err">{error}</div>}
      {data && <div className="card">
        <span className={`verdict ${data.verdict}`}>{LABEL[data.verdict]}</span> <span className="muted">model confidence {data.confidence}%</span>
        {data.verdict_adjusted && <div className="note">Verdict was downgraded automatically because the cited quotes could not be verified verbatim, or contradicting evidence exists.</div>}
        <p>{data.reasoning}</p>
        <Ev title="Supporting evidence" items={data.supporting_evidence} cls="ok" />
        <Ev title="Contradicting evidence" items={data.contradicting_evidence} cls="bad" />
        {data.caveats.length > 0 && <><h4>Caveats</h4><ul>{data.caveats.map((c, i) => <li key={i}>{c}</li>)}</ul></>}
      </div>}
    </div>
  );
}
