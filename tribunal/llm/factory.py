"""Pick the active LLM provider from settings. Falls back to offline whenever the
chosen provider lacks a key, so nothing ever crashes for want of a secret.
"""

from __future__ import annotations

from tribunal.config import Settings, get_settings
from tribunal.llm.base import LLMProvider
from tribunal.llm.offline_provider import OfflineProvider


def get_llm(settings: Settings | None = None) -> LLMProvider:
    s = settings or get_settings()
    if s.llm_provider == "openai" and s.openai_api_key:
        from tribunal.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(s.openai_api_key, s.openai_model, s.openai_judge_model)
    if s.llm_provider == "anthropic" and s.anthropic_api_key:
        from tribunal.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(s.anthropic_api_key, s.anthropic_model)
    return OfflineProvider()
