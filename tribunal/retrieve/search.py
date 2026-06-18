"""Web search behind a provider interface (Tavily / Brave), with an offline fixture.

All providers degrade gracefully: a network/auth failure returns an empty result list
rather than raising, so the pipeline still completes (claims simply end up unverifiable
for want of evidence — the honest outcome).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from tribunal.config import Settings, get_settings
from tribunal.retrieve.offline_corpus import OFFLINE_DOCUMENTS
from tribunal.textutil import token_recall


@dataclass
class SearchResult:
    title: str
    content: str
    url: str | None = None
    score: float | None = None


class SearchProvider(ABC):
    name: str = "base"

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[SearchResult]: ...


class OfflineSearch(SearchProvider):
    """Ranks the built-in corpus by lexical overlap with the query. Fully offline."""

    name = "offline"

    def __init__(self, documents: list[dict] | None = None):
        self._docs = documents if documents is not None else OFFLINE_DOCUMENTS

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        scored = [(token_recall(query, d["content"] + " " + d["title"]), d) for d in self._docs]
        scored.sort(key=lambda t: t[0], reverse=True)
        hits = [d for s, d in scored if s > 0][:max_results]
        if not hits:  # nothing matched -> return top corpus docs so the run still flows
            hits = [d for _, d in scored[:max_results]]
        return [
            SearchResult(title=d["title"], content=d["content"], url=d.get("url"), score=s)
            for s, d in zip([token_recall(query, h["content"]) for h in hits], hits)
        ]


class TavilySearch(SearchProvider):
    name = "tavily"

    def __init__(self, api_key: str):
        from tavily import TavilyClient

        self._client = TavilyClient(api_key=api_key)

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        try:
            resp = self._client.search(query=query, max_results=max_results, search_depth="advanced")
        except Exception:
            return []
        out = []
        for r in resp.get("results", []):
            out.append(
                SearchResult(
                    title=r.get("title", ""),
                    content=r.get("content", "") or r.get("raw_content", "") or "",
                    url=r.get("url"),
                    score=r.get("score"),
                )
            )
        return out


class BraveSearch(SearchProvider):
    name = "brave"
    ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str):
        self._api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        import httpx

        headers = {"X-Subscription-Token": self._api_key, "Accept": "application/json"}
        params = {"q": query, "count": max_results}
        try:
            resp = httpx.get(self.ENDPOINT, headers=headers, params=params, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return []
        out = []
        for r in (data.get("web", {}) or {}).get("results", []):
            desc = r.get("description", "") or ""
            extra = " ".join(s.get("snippet", "") for s in r.get("extra_snippets", []) if isinstance(s, dict))
            out.append(
                SearchResult(
                    title=r.get("title", ""),
                    content=(desc + " " + extra).strip(),
                    url=r.get("url"),
                )
            )
        return out


def get_search_provider(settings: Settings | None = None) -> SearchProvider:
    s = settings or get_settings()
    if s.search_provider == "tavily" and s.tavily_api_key:
        return TavilySearch(s.tavily_api_key)
    if s.search_provider == "brave" and s.brave_api_key:
        return BraveSearch(s.brave_api_key)
    return OfflineSearch()
