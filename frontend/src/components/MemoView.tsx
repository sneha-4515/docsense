import { useState } from "react";
import { api } from "../api";
import type { Grounded } from "../types";
import Cited, { resolveText } from "./Cited";
import { useRun } from "./useRun";

export default function MemoView({ filter }: { filter: string[] }) {
  const [topic, setTopic] = useState("");
  const { data, loading, error, run } = useRun<Grounded>();
  const download = () => { if (!data) return; const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([`# ${topic}\n\n${resolveText(data)}`], { type: "text/markdown" })); a.download = "memo.md"; a.click(); };
  return (
    <div>
      <div className="row"><input value={topic} onChange={e => setTopic(e.target.value)} placeholder="Memo topic, e.g. key risks and mitigations across the corpus" />
        <button className="primary" disabled={loading || topic.length < 3} onClick={() => run(() => api.memo(topic, filter))}>{loading ? "Writing…" : "Generate memo"}</button>
        {data && <button onClick={download}>Download .md</button>}</div>
      {error && <div className="banner err">{error}</div>}
      {data && <div className="card"><Cited g={data} /></div>}
    </div>
  );
}
