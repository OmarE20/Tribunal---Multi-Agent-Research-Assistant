"""Retrieval: live web search + a ChromaDB index of retrieved sources."""

from tribunal.retrieve.embeddings import Embedder, get_embedder
from tribunal.retrieve.index import Passage, SourceIndex
from tribunal.retrieve.search import SearchProvider, SearchResult, get_search_provider

__all__ = [
    "Embedder",
    "get_embedder",
    "Passage",
    "SourceIndex",
    "SearchProvider",
    "SearchResult",
    "get_search_provider",
]
