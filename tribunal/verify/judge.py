"""Verification layer 2 — LLM-as-judge (the expensive arbiter).

Only invoked for claims that pass layer-1 grounding. Given the claim and its grounded
passages, the LLM returns a structured verdict: supported / contradicted / not_addressed
/ mixed, with a verbatim quote. The critic agent maps that verdict to a ClaimStatus.

Independently testable: with the offline provider it is fully deterministic; with a
mocked LLM it parses whatever JSON the model returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tribunal.llm.base import LLMProvider, LLMUsage
from tribunal.retrieve.index import Passage
from tribunal.schema import JudgeVerdict
from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG, CriticConfig


@dataclass
class JudgeResult:
    verdict: JudgeVerdict
    rationale: str = ""
    supporting_quote: str | None = None
    refuting_quote: str | None = None
    usage: LLMUsage = field(default_factory=LLMUsage)


def _parse_verdict(raw: str | None) -> JudgeVerdict:
    v = (raw or "").strip().lower()
    for member in JudgeVerdict:
        if v == member.value:
            return member
    # tolerate synonyms / partials from real models
    if "contradict" in v or "refut" in v:
        return JudgeVerdict.CONTRADICTED
    if "support" in v or "entail" in v:
        return JudgeVerdict.SUPPORTED
    if "mixed" in v or "both" in v:
        return JudgeVerdict.MIXED
    return JudgeVerdict.NOT_ADDRESSED


class Judge:
    def __init__(self, llm: LLMProvider, config: CriticConfig = DEFAULT_CRITIC_CONFIG):
        self.llm = llm
        self.cfg = config

    def _format_passages(self, passages: list[Passage]) -> str:
        lines = []
        for i, p in enumerate(passages, 1):
            lines.append(f"[{i}] (source {p.source_id}) {p.text}")
        return "\n".join(lines)

    def judge(self, claim: str, passages: list[Passage]) -> JudgeResult:
        passages = passages[: self.cfg.judge_max_passages]
        user = self.cfg.judge_user_template.format(
            claim=claim, passages=self._format_passages(passages)
        )
        resp = self.llm.generate(
            self.cfg.judge_system,
            user,
            json_mode=True,
            temperature=self.cfg.judge_temperature,
            max_tokens=self.cfg.judge_max_tokens,
            model=getattr(self.llm, "judge_model", None),
            task="judge",
            data={
                "claim": claim,
                "passages": [{"source_id": p.source_id, "text": p.text} for p in passages],
            },
        )
        d = resp.json()
        return JudgeResult(
            verdict=_parse_verdict(d.get("verdict")),
            rationale=d.get("rationale", "") or "",
            supporting_quote=d.get("supporting_quote") or None,
            refuting_quote=d.get("refuting_quote") or None,
            usage=resp.usage,
        )
