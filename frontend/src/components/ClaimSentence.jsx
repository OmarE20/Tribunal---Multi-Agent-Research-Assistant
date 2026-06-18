import React from "react";
import { statusMeta } from "../status.js";

// One clickable sentence in the report. Clicking selects the claim so the SourcePanel
// can show its receipts. Visual status comes straight from the critic's verdict.
export default function ClaimSentence({ sentence, active, onSelect }) {
  const meta = statusMeta(sentence.status);
  return (
    <span
      className={`claim ${meta.cls} ${active ? "active" : ""}`}
      role="button"
      tabIndex={0}
      title={`${meta.label} — click for sources`}
      onClick={() => onSelect(sentence.claim_id)}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onSelect(sentence.claim_id)}
    >
      <span className={`badge ${meta.cls}`} aria-hidden="true">{meta.icon}</span>
      <span className="claim-text">{sentence.text}</span>
    </span>
  );
}
