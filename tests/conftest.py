"""Shared test fixtures. Everything here runs offline — no network, no keys.

Adds the project root to sys.path (no install needed) and provides a controllable
MockLLM and a StubIndex so the critic's two layers can be tested in isolation.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tribunal.llm.base import LLMProvider, LLMResponse, LLMUsage  # noqa: E402
from tribunal.retrieve.index import Passage  # noqa: E402


class MockLLM(LLMProvider):
    """Returns a fixed JSON payload and counts calls (to assert the judge is/ isn't run)."""

    name = "mock"
    is_offline = False

    def __init__(self, payload: dict, usage: LLMUsage | None = None):
        self._text = json.dumps(payload)
        self._usage = usage or LLMUsage(10, 5, 0.001)
        self.judge_model = "mock"
        self.calls = 0

    def generate(self, system, prompt, **kw) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=self._text, usage=self._usage, model="mock")


class StubIndex:
    """Returns preset passages for any query — lets tests control layer-1 inputs."""

    def __init__(self, passages: list[Passage]):
        self._passages = passages

    def add_sources(self, sources) -> int:
        return 0

    def query(self, text, k: int = 4, source_ids=None) -> list[Passage]:
        return self._passages[:k]

    def count(self) -> int:
        return len(self._passages)


@pytest.fixture
def make_mock_llm():
    return lambda payload, usage=None: MockLLM(payload, usage)


@pytest.fixture
def make_stub_index():
    return lambda passages: StubIndex(passages)


@pytest.fixture
def passage():
    return lambda source_id, text, similarity=None: Passage(source_id, text, similarity)
