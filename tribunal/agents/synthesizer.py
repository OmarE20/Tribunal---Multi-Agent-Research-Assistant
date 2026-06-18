"""Synthesizer — assembles verified claims into the final report.

Design decision: the synthesizer is **deterministic and never rewrites claim text**.
Letting an LLM paraphrase here would be the easiest place to silently sever the
claim->source link (the rephrased sentence no longer matches what was verified). Instead
it groups claims under their sub-question headings, orders them (supported first, flags
last), and emits each claim verbatim as one clickable `ReportSentence` carrying its id
and status. Provenance is preserved by construction.

Policy for non-supported claims (spec: "dropped or visibly marked"):
  * default  -> keep them, visibly flagged (richer demo, honest about uncertainty)
  * drop_statuses -> any status listed is moved to `dropped_claim_ids` instead of rendered
Either way every claim stays in the `claims` registry so the UI can list what was dropped.
"""

from __future__ import annotations

from tribunal.schema import (
    Claim,
    ClaimStatus,
    Plan,
    Report,
    ReportSection,
    ReportSentence,
    Source,
)

# Render order within a section.
_STATUS_ORDER = {
    ClaimStatus.SUPPORTED: 0,
    ClaimStatus.CONTRADICTED: 1,
    ClaimStatus.UNVERIFIABLE: 2,
    ClaimStatus.UNCHECKED: 3,
}


class Synthesizer:
    def __init__(self, drop_statuses: tuple[ClaimStatus, ...] = ()):
        self.drop_statuses = set(drop_statuses)

    def synthesize(
        self,
        question: str,
        plan: Plan | None,
        claims: list[Claim],
        sources: dict[str, Source],
        *,
        critic_enabled: bool = True,
    ) -> Report:
        claims_by_sq: dict[str | None, list[Claim]] = {}
        for c in claims:
            claims_by_sq.setdefault(c.sub_question_id, []).append(c)

        dropped: list[str] = []
        sections: list[ReportSection] = []

        # Preserve plan order; append any orphan groups at the end.
        ordered_sqs = list(plan.sub_questions) if plan else []
        seen_ids = {sq.id for sq in ordered_sqs}
        heading_for = {sq.id: sq.text for sq in ordered_sqs}
        for sq_id in claims_by_sq:
            if sq_id not in seen_ids:
                heading_for[sq_id] = "Additional findings"

        section_ids = [sq.id for sq in ordered_sqs] + [k for k in claims_by_sq if k not in seen_ids]
        for sq_id in section_ids:
            group = claims_by_sq.get(sq_id, [])
            if not group:
                continue
            group = sorted(group, key=lambda c: _STATUS_ORDER.get(c.status, 9))
            sentences: list[ReportSentence] = []
            for c in group:
                if c.status in self.drop_statuses:
                    dropped.append(c.id)
                    continue
                sentences.append(ReportSentence(text=c.text, claim_id=c.id, status=c.status))
            if sentences:
                sections.append(
                    ReportSection(
                        heading=heading_for.get(sq_id, "Findings"),
                        sub_question_id=sq_id,
                        sentences=sentences,
                    )
                )

        report = Report(
            question=question,
            plan=plan,
            sections=sections,
            claims={c.id: c for c in claims},
            sources=sources,
            dropped_claim_ids=dropped,
            critic_enabled=critic_enabled,
        )
        report.metrics.status_counts = _count_statuses(claims)
        return report


def _count_statuses(claims: list[Claim]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in claims:
        counts[c.status.value] = counts.get(c.status.value, 0) + 1
    return counts
