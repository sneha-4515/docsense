import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import type { DocInfo } from "./types";
import Sidebar from "./components/Sidebar";
import AskView from "./components/AskView";
import ExtractView from "./components/ExtractView";
import CompareView from "./components/CompareView";
import VerifyView from "./components/VerifyView";
import MemoView from "./components/MemoView";
import EvalView from "./components/EvalView";

const TABS = [["ask", "Ask"], ["extract", "Extract"], ["compare", "Compare"], ["verify", "Verify claim"], ["memo", "Memo"], ["eval", "Evaluation"]] as const;
type Tab = typeof TABS[number][0];

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [filter, setFilter] = useState<string[]>([]);
  const [offline, setOffline] = useState(false);
  const refresh = useCallback(() => api.docs().then(d => { setDocs(d); setOffline(false); }).catch(() => setOffline(true)), []);
  useEffect(() => { refresh(); }, [refresh]);

  return (
    <div className="app">
      <header><b>DocSense</b><span className="muted"> · cited answers from your PDFs</span></header>
      {offline && <div className="banner err">Cannot reach the API. Start the backend: <code>uvicorn api.main:app --port 8000</code></div>}
      <div className="layout">
        <Sidebar docs={docs} refresh={refresh} filter={filter} setFilter={setFilter} />
        <main>
          <nav>{TABS.map(([k, l]) => <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>)}</nav>
          <section>
            {tab === "ask" && <AskView filter={filter} />}
            {tab === "extract" && <ExtractView filter={filter} docs={docs} />}
            {tab === "compare" && <CompareView docs={docs} />}
            {tab === "verify" && <VerifyView />}
            {tab === "memo" && <MemoView filter={filter} />}
            {tab === "eval" && <EvalView />}
          </section>
        </main>
      </div>
    </div>
  );
}
