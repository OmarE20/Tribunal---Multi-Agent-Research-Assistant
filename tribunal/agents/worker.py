"""Worker — answers one sub-question.

Searches the web and asks the LLM to synthesize a draft answer broken into atomic
claims, each with the ids of the sources it actually used attached. Source ids returned
by the model are validated against what was really retrieved — a claim can only cite a
source that exists. This is where the claim->source link is first formed.

Workers run in parallel, so they do NOT touch the shared Chroma index themselves; the
orchestration graph indexes all retrieved sources once, after fan-in, before the critic
runs. The worker just returns its sources.
"""

from __future__ import annotations

from tribunal.llm.base import LLMProvider, LLMUsage
from tribunal.retrieve.search import SearchProvider
from tribunal.schema import Claim, Source, SubQuestion, WorkerDraft

WORKER_SYSTEM = """You are a research worker. Using ONLY the provided sources, write a
short synthesized answer to the sub-question, then break it into atomic, checkable
claims. Every claim must be a single factual statement. For each claim, list the ids of
the sources that actually support it (from the provided source ids only). Do not invent
facts that are not in the sources.
Return JSON: {"summary": "...", "claims": [{"text": "...", "source_ids": ["..."]}, ...]}."""

WORKER_USER = """Sub-question: {sub_question}

Sources:
{sources}

Return the JSON only."""


class Worker:
    def __init__(self, llm: LLMProvider, search: SearchProvider, max_results: int = 5):
        self.llm = llm
        self.search = search
        self.max_results = max_results

    def run(self, sub_question: SubQuestion) -> tuple[WorkerDraft, list[Source], LLMUsage]:
        results = self.search.search(sub_question.text, max_results=self.max_results)
        sources = [
            Source.create(
                title=r.title or "(untitled)",
                content=r.content or "",
                url=r.url,
                provider=self.search.name,
                score=r.score,
            )
            for r in results
            if (r.content or "").strip()
        ]
        valid_ids = {s.id for s in sources}
        source_block = "\n".join(f"- id={s.id} | {s.title}: {s.content}" for s in sources) or "(none)"

        resp = self.llm.generate(
            WORKER_SYSTEM,
            WORKER_USER.format(sub_question=sub_question.text, sources=source_block),
            json_mode=True,
            temperature=0.2,
            max_tokens=1400,
            task="work",
            data={
                "sub_question": sub_question.text,
                "sources": [{"id": s.id, "title": s.title, "content": s.content} for s in sources],
            },
        )
        data = resp.json()

        claims: list[Claim] = []
        for item in data.get("claims") or []:
            text = (item.get("text") or "").strip()
            if not text:
                continue
            cited = [sid for sid in (item.get("source_ids") or []) if sid in valid_ids]
            if not cited:  # fall back to all of this worker's sources so the critic can still check
                cited = list(valid_ids)
            claims.append(Claim.create(text=text, sub_question_id=sub_question.id, source_ids=cited))

        draft = WorkerDraft(
            sub_question_id=sub_question.id,
            summary=data.get("summary", "") or "",
            claims=claims,
            source_ids=list(valid_ids),
        )
        return draft, sources, resp.usage
