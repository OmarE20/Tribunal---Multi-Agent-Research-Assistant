import React from "react";
import ClaimSentence from "./ClaimSentence.jsx";
import { statusMeta } from "../status.js";

// The report body: sub-question sections, each a paragraph of clickable claim sentences.
// Dropped claims (if the synthesizer was set to drop rather than flag) are listed at the
// end so abstention stays visible.
export default function ReportView({ report, selectedId, onSelect }) {
  return (
    <div className="report">
      <h2 className="report-question">{report.question}</h2>

      {report.sections.map((section) => (
        <section key={section.sub_question_id || section.heading} className="report-section">
          <h3>{section.heading}</h3>
          <p className="prose">
            {section.sentences.map((s) => (
              <ClaimSentence
                key={s.claim_id}
                sentence={s}
                active={s.claim_id === selectedId}
                onSelect={onSelect}
              />
            ))}
          </p>
        </section>
      ))}

      {report.dropped_claim_ids?.length > 0 && (
        <section className="report-section dropped">
          <h3>Dropped (not shown in the report)</h3>
          <ul>
            {report.dropped_claim_ids.map((cid) => {
              const c = report.claims[cid];
              const meta = statusMeta(c?.status);
              return (
                <li key={cid} className={meta.cls} onClick={() => onSelect(cid)}>
                  <span className={`badge ${meta.cls}`}>{meta.icon}</span> {c?.text}
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </div>
  );
}
