import React, { useEffect, useState } from "react";
import { getHealth, getSample, runResearch } from "./api.js";
import ReportView from "./components/ReportView.jsx";
import SourcePanel from "./components/SourcePanel.jsx";
import { PlanPanel, MetricsPanel, TracePanel } from "./components/InspectPanels.jsx";

const LEGEND = [
  ["supported", "Supported"],
  ["contradicted", "Contradicted"],
  ["unverifiable", "Unverifiable"],
];

export default function App() {
  const [report, setReport] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [question, setQuestion] = useState("Does intermittent fasting improve metabolic health?");
  const [criticEnabled, setCriticEnabled] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [config, setConfig] = useState(null);
  const [isSample, setIsSample] = useState(true);

  useEffect(() => {
    getHealth().then((h) => setConfig(h.config)).catch(() => {});
    loadSample();
  }, []);

  async function loadSample() {
    try {
      setError(null);
      const { report } = await getSample();
      setReport(report);
      setSelectedId(null);
      setIsSample(true);
    } catch (e) {
      setError(`Could not load sample (is the backend running?): ${e.message}`);
    }
  }

  async function onRun(e) {
    e?.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const { report } = await runResearch(question, criticEnabled);
      setReport(report);
      setSelectedId(null);
      setIsSample(false);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>Tribunal</h1>
          <p className="tagline">Multi-agent research where every sentence has receipts.</p>
        </div>
        {config && (
          <div className="config">
            <span>llm: <b>{config.llm_provider}</b></span>
            <span>search: <b>{config.search_provider}</b></span>
            <span>embed: <b>{config.embedder}</b></span>
          </div>
        )}
      </header>

      <form className="query-bar" onSubmit={onRun}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a research question…"
          aria-label="research question"
        />
        <label className="toggle" title="Disable to see the no-critic baseline">
          <input type="checkbox" checked={criticEnabled} onChange={(e) => setCriticEnabled(e.target.checked)} />
          critic
        </label>
        <button type="submit" disabled={loading}>{loading ? "Researching…" : "Run research"}</button>
        <button type="button" className="ghost" onClick={loadSample} disabled={loading}>Load sample</button>
      </form>

      <div className="legend">
        {LEGEND.map(([cls, label]) => (
          <span key={cls} className={`chip ${cls}`}>{label}</span>
        ))}
        {isSample && <span className="sample-tag">showing bundled sample (real critic output over the labeled set)</span>}
        {report && !report.critic_enabled && <span className="sample-tag warn">no-critic baseline — claims NOT verified</span>}
      </div>

      {error && <div className="error">{error}</div>}

      {report && (
        <main className="layout">
          <div className="left">
            <ReportView report={report} selectedId={selectedId} onSelect={setSelectedId} />
          </div>
          <div className="right">
            <SourcePanel report={report} selectedId={selectedId} />
            <PlanPanel plan={report.plan} />
            <MetricsPanel metrics={report.metrics} criticEnabled={report.critic_enabled} />
            <TracePanel trace={report.trace} />
          </div>
        </main>
      )}

      <footer className="footer">
        Tribunal · verifiability has to be measured, not assumed. See the README for the critic evaluation.
      </footer>
    </div>
  );
}
