import React from "react";

// Inspectable-state surfaces: the planner's decomposition, run metrics, and the raw
// state-machine event trace. These make the "explicit state, not vibes" pillar visible.

export function PlanPanel({ plan }) {
  if (!plan) return null;
  return (
    <details className="panel" open>
      <summary>Plan · {plan.sub_questions.length} sub-questions</summary>
      <ol className="plan-list">
        {plan.sub_questions.map((sq) => (
          <li key={sq.id}>
            <div className="sq-text">{sq.text}</div>
            {sq.rationale && <div className="sq-rationale">{sq.rationale}</div>}
          </li>
        ))}
      </ol>
    </details>
  );
}

export function MetricsPanel({ metrics, criticEnabled }) {
  if (!metrics) return null;
  const counts = metrics.status_counts || {};
  return (
    <details className="panel" open>
      <summary>Metrics {criticEnabled ? "" : "· (no-critic baseline)"}</summary>
      <div className="metrics-grid">
        <Metric label="Cost (USD)" value={`$${(metrics.total_cost_usd || 0).toFixed(4)}`} />
        <Metric label="Latency (s)" value={(metrics.total_latency_s || 0).toFixed(2)} />
        <Metric label="LLM calls" value={metrics.llm_calls} />
        <Metric label="Tokens in/out" value={`${metrics.tokens_in}/${metrics.tokens_out}`} />
      </div>
      <div className="status-bar">
        {["supported", "contradicted", "unverifiable"].map((s) =>
          counts[s] ? (
            <span key={s} className={`chip ${s}`}>{counts[s]} {s}</span>
          ) : null
        )}
      </div>
    </details>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <div className="metric-value">{value}</div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

export function TracePanel({ trace }) {
  if (!trace || trace.length === 0) return null;
  return (
    <details className="panel">
      <summary>State trace · {trace.length} steps</summary>
      <ol className="trace">
        {trace.map((e, i) => (
          <li key={i}>
            <code>{e.node}</code> {e.message}
          </li>
        ))}
      </ol>
    </details>
  );
}
