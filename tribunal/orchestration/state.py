"""The single mutable state object that flows through the state machine.

Everything a node needs is here, and every node appends a `StateEvent` so the full run
is replayable/inspectable (the "explicit state, not vibes" pillar). `snapshot()` returns
a JSON-able view used by the CLI and the API's state-trace endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tribunal.llm.base import LLMUsage
from tribunal.schema import Claim, Plan, Report, Source, StateEvent, WorkerDraft


@dataclass
class ResearchState:
    question: str
    critic_enabled: bool = True

    plan: Plan | None = None
    drafts: list[WorkerDraft] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    sources: dict[str, Source] = field(default_factory=dict)
    report: Report | None = None

    events: list[StateEvent] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    node_latency: dict[str, float] = field(default_factory=dict)
    current_node: str = "init"

    def log(self, node: str, message: str, **data) -> None:
        self.current_node = node
        self.events.append(StateEvent(node=node, message=message, data=data))

    def add_usage(self, usage: LLMUsage) -> None:
        self.usage = self.usage + usage

    def snapshot(self) -> dict:
        return {
            "question": self.question,
            "critic_enabled": self.critic_enabled,
            "current_node": self.current_node,
            "plan": self.plan.model_dump() if self.plan else None,
            "num_claims": len(self.claims),
            "num_sources": len(self.sources),
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
                "cost_usd": self.usage.cost_usd,
            },
            "node_latency_s": self.node_latency,
            "events": [e.model_dump() for e in self.events],
        }
