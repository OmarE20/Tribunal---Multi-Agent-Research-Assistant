"""Planner — decomposes the research question into focused, answerable sub-questions.

Produces an explicit `Plan` (no opaque chain-of-thought): downstream agents and the UI
both read it. Constrained to single-hop / shallow multi-hop by capping the number of
sub-questions (scope discipline from the spec).
"""

from __future__ import annotations

from tribunal.llm.base import LLMProvider, LLMUsage
from tribunal.schema import Plan, SubQuestion

PLANNER_SYSTEM = """You are the planner in a research pipeline. Decompose the user's
research question into a small set of focused, independently answerable sub-questions
(single-hop or shallow multi-hop only — do not chain more than two reasoning steps).
Prefer 2-4 sub-questions. Each should be concrete enough that a web search can answer it.
Return a JSON object: {"sub_questions": [{"text": "...", "rationale": "..."}, ...]}."""

PLANNER_USER = """Research question: {question}

Return the JSON plan only."""


class Planner:
    def __init__(self, llm: LLMProvider, max_subquestions: int = 4):
        self.llm = llm
        self.max_subquestions = max_subquestions

    def plan(self, question: str) -> tuple[Plan, LLMUsage]:
        resp = self.llm.generate(
            PLANNER_SYSTEM,
            PLANNER_USER.format(question=question),
            json_mode=True,
            temperature=0.2,
            task="plan",
            data={"question": question, "max_subquestions": self.max_subquestions},
        )
        data = resp.json()
        subs: list[SubQuestion] = []
        for item in (data.get("sub_questions") or [])[: self.max_subquestions]:
            text = (item.get("text") or "").strip()
            if text:
                subs.append(SubQuestion.create(text=text, rationale=item.get("rationale")))
        if not subs:  # never return an empty plan
            subs = [SubQuestion.create(text=question, rationale="Answer the question directly.")]
        return Plan(question=question, sub_questions=subs), resp.usage
