"""Provider-agnostic LLM interface.

Every agent (and the critic's judge) talks to the model through `LLMProvider.generate`.
Swapping OpenAI <-> Anthropic <-> offline is a one-line change in the factory, and the
rest of the system never imports a vendor SDK directly.

The `task`/`data` kwargs are hints consumed *only* by deterministic providers (the
offline provider). Real providers build messages from `system`+`prompt` and ignore
them. This lets the offline provider return structured, deterministic output without
any prompt-parsing hackery, while keeping real-provider calls clean.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# Approximate USD per 1M tokens (input, output). Used for cost/latency reporting.
# These are estimates for a reviewer-facing number, not billing-accurate.
PRICE_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "offline": (0.0, 0.0),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    inp, out = PRICE_PER_MTOK.get(model, (0.0, 0.0))
    return (prompt_tokens * inp + completion_tokens * out) / 1_000_000.0


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "LLMUsage") -> "LLMUsage":
        return LLMUsage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass
class LLMResponse:
    text: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    model: str = ""
    raw: object = None

    def json(self) -> dict:
        return parse_json_loose(self.text)


class LLMProvider(ABC):
    name: str = "base"
    is_offline: bool = False

    @abstractmethod
    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        model: str | None = None,
        task: str | None = None,
        data: dict | None = None,
    ) -> LLMResponse: ...

    def generate_json(self, system: str, prompt: str, **kw) -> dict:
        kw.setdefault("json_mode", True)
        return self.generate(system, prompt, **kw).json()


_JSON_BLOCK = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)


def parse_json_loose(text: str) -> dict:
    """Parse JSON from a model response, tolerating code fences and surrounding prose."""
    if not text:
        return {}
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = _JSON_BLOCK.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}
