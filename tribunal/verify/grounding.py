"""Verification layer 1 — string/semantic grounding (the cheap gate).

Given a claim and candidate passages (already retrieved from the Chroma index), score
how well the best passage *grounds* the claim, combining a lexical signal (content-token
recall) with a semantic signal (embedding similarity from the index). If the best score
is below the configured threshold, the claim is abstained on as UNVERIFIABLE and the
expensive LLM judge is never called. This is the cascade: cheap filter first.

This layer is pure and has no LLM/network dependency, so it is unit-tested in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

from tribunal.retrieve.index import Passage
from tribunal.textutil import token_recall
from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG, CriticConfig


@dataclass
class GroundingResult:
    score: float
    passed: bool
    lexical: float
    semantic: float
    threshold: float
    best_passage: Passage | None
    scored_passages: list[tuple[float, Passage]]  # (combined_score, passage), best first


class Grounder:
    def __init__(self, config: CriticConfig = DEFAULT_CRITIC_CONFIG):
        self.cfg = config

    def score_passage(self, claim: str, passage: Passage) -> tuple[float, float, float]:
        """Return (combined, lexical, semantic) for one passage."""
        lexical = token_recall(claim, passage.text)
        if passage.similarity is None:
            # No semantic signal available -> grounding is lexical-only (no penalty).
            return lexical, lexical, 0.0
        semantic = float(passage.similarity)
        combined = self.cfg.lexical_weight * lexical + self.cfg.semantic_weight * semantic
        return combined, lexical, semantic

    def ground(self, claim: str, passages: list[Passage]) -> GroundingResult:
        if not passages:
            return GroundingResult(0.0, False, 0.0, 0.0, self.cfg.grounding_pass_threshold, None, [])
        scored = []
        for p in passages:
            combined, lex, sem = self.score_passage(claim, p)
            scored.append((combined, lex, sem, p))
        scored.sort(key=lambda t: t[0], reverse=True)
        best_combined, best_lex, best_sem, best_p = scored[0]
        return GroundingResult(
            score=best_combined,
            passed=best_combined >= self.cfg.grounding_pass_threshold,
            lexical=best_lex,
            semantic=best_sem,
            threshold=self.cfg.grounding_pass_threshold,
            best_passage=best_p,
            scored_passages=[(c, p) for (c, _l, _s, p) in scored],
        )
