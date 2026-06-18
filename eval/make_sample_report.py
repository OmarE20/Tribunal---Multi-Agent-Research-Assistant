"""Generate a sample Report for the UI demo by running the REAL two-layer critic over
the labeled set, then synthesizing. This is genuine critic output (not hand-authored),
so it honestly exercises all three statuses including contradicted — useful because a
live *offline* research run rarely surfaces contradictions (the heuristic judge's
contradiction recall is low; that is the whole point of upgrading to the LLM judge).

Writes the report JSON to both the server and the frontend so the demo works with or
without the backend running.

    python -m eval.make_sample_report
"""

from __future__ import annotations

import json
import os

from tribunal.agents.critic import Critic
from tribunal.agents.synthesizer import Synthesizer
from tribunal.config import get_settings
from tribunal.llm.factory import get_llm
from tribunal.retrieve.embeddings import get_embedder
from tribunal.retrieve.index import SourceIndex
from tribunal.schema import Claim, Plan, Source, SubQuestion
from tribunal.verify.critic_config import DEFAULT_CRITIC_CONFIG

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELED = os.path.join(ROOT, "eval", "labeled_set.json")
OUT_PATHS = [
    os.path.join(ROOT, "server", "sample_report.json"),
    os.path.join(ROOT, "frontend", "public", "sample_report.json"),
]

# Group labeled claims into plausible research sub-questions (does NOT leak gold labels;
# the critic still decides each status independently).
BUCKETS = [
    ("What does established science say on these questions?",
     ["c01", "c02", "c03", "c04", "c05", "c06", "c07"]),
    ("Which widely repeated beliefs are actually false?",
     ["c08", "c09", "c10", "c11", "c12", "c13"]),
    ("Which claims could not be settled from the available sources?",
     ["c14", "c15", "c16", "c17", "c18", "c19", "c20"]),
]


def main() -> int:
    settings = get_settings()
    with open(LABELED, "r", encoding="utf-8") as f:
        items = {it["id"]: it for it in json.load(f)["claims"]}

    llm = get_llm(settings)
    index = SourceIndex(get_embedder(settings))
    sources: dict[str, Source] = {}
    claims: list[Claim] = []
    sub_questions: list[SubQuestion] = []

    for heading, ids in BUCKETS:
        sq = SubQuestion.create(heading)
        sub_questions.append(sq)
        for cid in ids:
            item = items[cid]
            srcs = [Source.create(id=s["id"], title=s["title"], content=s["content"]) for s in item["sources"]]
            for s in srcs:
                sources[s.id] = s
            index.add_sources(srcs)
            claims.append(Claim.create(text=item["claim"], sub_question_id=sq.id,
                                       source_ids=[s.id for s in srcs]))

    Critic(llm, index, DEFAULT_CRITIC_CONFIG).verify_all(claims)
    plan = Plan(question="Sample fact-check across mixed-topic claims", sub_questions=sub_questions)
    report = Synthesizer().synthesize(plan.question, plan, claims, sources, critic_enabled=True)

    payload = report.model_dump_json(indent=2)
    for path in OUT_PATHS:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
        print(f"wrote {path}")
    print("status counts:", report.metrics.status_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
