"""Critic — the heart of Tribunal.

For each claim it runs the two-layer cascade and assigns a status:

    layer 1 (grounding):  cheap. If the best retrieved passage doesn't even look like the
                          claim, abstain -> UNVERIFIABLE, and DO NOT call the judge.
    layer 2 (judge):      only for claims that pass layer 1. Maps the LLM verdict to a
                          final status.

Verdict -> status mapping (this is where "thin or conflicting evidence routes to
unverifiable, not supported" is enforced):

    supported     -> SUPPORTED      (downgraded to UNVERIFIABLE if no quote and
                                      require_quote_for_support is set)
    contradicted  -> CONTRADICTED
    not_addressed -> UNVERIFIABLE
    mixed         -> UNVERIFIABLE    (conflicting evidence => abstain)

Every decision is recorded on the claim's VerificationResult so the whole thing is
inspectable in the UI and the eval.
"""

from __future__ import annotations

import time

from tribunal.llm.base import LLMProvider
from tribunal.retrieve.index import Passage, SourceIndex
from tribunal.schema import Claim, ClaimStatus, Evidence, JudgeVerdict, VerificationResult
from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG, CriticConfig
from tribunal.verify.grounding import Grounder
from tribunal.verify.judge import Judge, JudgeResult


def map_verdict_to_status(jr: JudgeResult, cfg: CriticConfig) -> ClaimStatus:
    if jr.verdict == JudgeVerdict.SUPPORTED:
        if cfg.require_quote_for_support and not jr.supporting_quote:
            return ClaimStatus.UNVERIFIABLE
        return ClaimStatus.SUPPORTED
    if jr.verdict == JudgeVerdict.CONTRADICTED:
        return ClaimStatus.CONTRADICTED
    # not_addressed and mixed both abstain
    return ClaimStatus.UNVERIFIABLE


class Critic:
    def __init__(self, llm: LLMProvider, index: SourceIndex, config: CriticConfig = DEFAULT_CRITIC_CONFIG):
        self.index = index
        self.cfg = config
        self.grounder = Grounder(config)
        self.judge = Judge(llm, config)

    def verify_claim(self, claim: Claim) -> VerificationResult:
        t0 = time.time()
        passages = self.index.query(
            claim.text,
            k=self.cfg.grounding_top_k,
            source_ids=claim.source_ids or None,
        )
        g = self.grounder.ground(claim.text, passages)

        vr = VerificationResult(
            status=ClaimStatus.UNVERIFIABLE,
            grounding_score=round(g.score, 4),
            grounding_passed=g.passed,
            lexical_score=round(g.lexical, 4),
            semantic_score=round(g.semantic, 4),
            best_source_id=g.best_passage.source_id if g.best_passage else None,
            best_passage=g.best_passage.text if g.best_passage else None,
        )

        # --- Layer 1 gate: abstain cheaply -------------------------------- #
        if not g.passed:
            vr.notes = "Grounding below threshold; abstained without invoking the judge."
            vr.latency_s = round(time.time() - t0, 4)
            return vr

        # --- Layer 2: LLM-as-judge ---------------------------------------- #
        ordered = [p for _score, p in g.scored_passages]
        jr = self.judge.judge(claim.text, ordered)
        vr.judge_invoked = True
        vr.judge_verdict = jr.verdict
        vr.judge_rationale = jr.rationale
        vr.supporting_quote = jr.supporting_quote
        vr.refuting_quote = jr.refuting_quote
        vr.cost_usd = round(jr.usage.cost_usd, 6)
        vr.status = map_verdict_to_status(jr, self.cfg)
        if vr.status == ClaimStatus.UNVERIFIABLE and jr.verdict == JudgeVerdict.SUPPORTED:
            vr.notes = "Judge said supported but supplied no verbatim quote; downgraded."
        vr.latency_s = round(time.time() - t0, 4)
        return vr

    def _evidence_for(self, claim: Claim, vr: VerificationResult) -> list[Evidence]:
        """Attach the confirmed evidence span + its source so provenance survives."""
        quote = None
        kind = "related"
        if vr.status == ClaimStatus.SUPPORTED:
            quote, kind = vr.supporting_quote or vr.best_passage, "supporting"
        elif vr.status == ClaimStatus.CONTRADICTED:
            quote, kind = vr.refuting_quote or vr.best_passage, "refuting"
        else:
            quote, kind = vr.best_passage, "related"  # closest thing we found
        if not quote or not vr.best_source_id:
            return []
        return [Evidence(source_id=vr.best_source_id, quote=quote, kind=kind,
                         grounding_score=vr.grounding_score)]

    def verify_all(self, claims: list[Claim]) -> list[Claim]:
        for claim in claims:
            vr = self.verify_claim(claim)
            claim.verification = vr
            claim.status = vr.status
            claim.evidence = self._evidence_for(claim, vr)
        return claims
