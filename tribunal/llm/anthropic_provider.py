"""Anthropic implementation of LLMProvider (Claude Sonnet), behind the same interface.

Anthropic has no native JSON response_format, so in json_mode we append a strict
instruction and rely on `parse_json_loose` to extract the object.
"""

from __future__ import annotations

from tribunal.llm.base import LLMProvider, LLMResponse, LLMUsage, estimate_cost


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    is_offline = False

    def __init__(self, api_key: str, model: str):
        import anthropic  # lazy import

        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.judge_model = model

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
    ) -> LLMResponse:
        mdl = model or self.model
        sys = system
        if json_mode:
            sys = (system + "\n\nRespond with a single valid JSON object and nothing else.").strip()

        resp = self._client.messages.create(
            model=mdl,
            max_tokens=max_tokens,
            temperature=temperature,
            system=sys,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(getattr(b, "text", "") for b in resp.content)
        u = resp.usage
        pt = getattr(u, "input_tokens", 0) or 0
        ct = getattr(u, "output_tokens", 0) or 0
        usage = LLMUsage(pt, ct, estimate_cost(mdl, pt, ct))
        return LLMResponse(text=text, usage=usage, model=mdl, raw=resp)
