"""OpenAI implementation of LLMProvider (GPT-4o family)."""

from __future__ import annotations

from tribunal.llm.base import LLMProvider, LLMResponse, LLMUsage, estimate_cost


class OpenAIProvider(LLMProvider):
    name = "openai"
    is_offline = False

    def __init__(self, api_key: str, model: str, judge_model: str | None = None):
        from openai import OpenAI  # lazy import

        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.judge_model = judge_model or model

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        model: str | None = None,
        task: str | None = None,  # ignored by real providers
        data: dict | None = None,  # ignored by real providers
    ) -> LLMResponse:
        mdl = model or self.model
        kwargs: dict = {
            "model": mdl,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        u = resp.usage
        pt = getattr(u, "prompt_tokens", 0) or 0
        ct = getattr(u, "completion_tokens", 0) or 0
        usage = LLMUsage(pt, ct, estimate_cost(mdl, pt, ct))
        return LLMResponse(text=text, usage=usage, model=mdl, raw=resp)
