import React from "react";
import { statusMeta } from "../status.js";

// The "receipts" panel. For the selected claim it shows the critic's two-layer verdict
// (grounding score + judge rationale) and every source/quote behind it. This is what
// makes verifiability tangible: click a sentence, see exactly why it got its status.
export default function SourcePanel({ report, selectedId }) {
  if (!selectedId || !report.claims[selectedId]) {
    return (
      <aside className="sources empty">
        <p>Click any sentence to see the sources that back it — and the critic's verdict.</p>
      </aside>
    );
  }

  const claim = report.claims[selectedId];
  const meta = statusMeta(claim.status);
  const v = claim.verification || {};
  const evidence = claim.evidence || [];
  const evidenceSourceIds = new Set(evidence.map((e) => e.source_id));
  const otherSources = (claim.source_ids || []).filter((sid) => !evidenceSourceIds.has(sid));

  return (
    <aside className="sources">
      <div className={`claim-header ${meta.cls}`}>
        <span className={`badge ${meta.cls}`}>{meta.icon}</span>
        <strong>{meta.label}</strong>
      </div>
      <p className="selected-claim">“{claim.text}”</p>

      <div className="verdict">
        <h4>Critic verdict</h4>
        <ul className="kv">
          <li><span>Layer 1 · grounding</span><b>{fmt(v.grounding_score)} {v.grounding_passed ? "(passed)" : "(abstained)"}</b></li>
          <li><span>· lexical / semantic</span><b>{fmt(v.lexical_score)} / {fmt(v.semantic_score)}</b></li>
          <li><span>Layer 2 · judge</span><b>{v.judge_invoked ? (v.judge_verdict || "—") : "not invoked"}</b></li>
        </ul>
        {v.judge_rationale && <p className="rationale">{v.judge_rationale}</p>}
        {v.notes && <p className="note">{v.notes}</p>}
      </div>

      <div className="evidence">
        <h4>Sources ({evidence.length})</h4>
        {evidence.length === 0 && <p className="muted">No grounding passage was found.</p>}
        {evidence.map((e, i) => {
          const src = report.sources[e.source_id] || {};
          return (
            <div key={i} className={`source-card ${e.kind}`}>
              <div className="source-title">
                {src.url ? <a href={src.url} target="_blank" rel="noreferrer">{src.title || e.source_id}</a> : (src.title || e.source_id)}
                <span className={`kind ${e.kind}`}>{e.kind}</span>
              </div>
              {e.quote && e.quote !== "(unverified)" && <blockquote>“{e.quote}”</blockquote>}
            </div>
          );
        })}

        {otherSources.length > 0 && (
          <div className="other-sources">
            <h4>Also retrieved</h4>
            <ul>
              {otherSources.map((sid) => {
                const src = report.sources[sid] || {};
                return (
                  <li key={sid}>
                    {src.url ? <a href={src.url} target="_blank" rel="noreferrer">{src.title || sid}</a> : (src.title || sid)}
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>
    </aside>
  );
}

function fmt(x) {
  return typeof x === "number" ? x.toFixed(2) : "—";
}
