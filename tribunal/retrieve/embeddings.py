"""Pluggable embedders.

We compute embeddings ourselves and hand *precomputed* vectors to ChromaDB. That
avoids Chroma's evolving embedding-function protocol and, more importantly, lets the
whole stack run offline: the default `HashingEmbedder` needs no model download and no
network, so grounding's semantic signal works with zero keys (weaker, but real).

  openai  -> text-embedding-3-small (needs OPENAI_API_KEY)
  local   -> Chroma's bundled ONNX MiniLM (downloads ~80MB once, then offline)
  hashing -> deterministic hashed bag-of-words (no deps, no network) [default offline]
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from tribunal.config import Settings, get_settings
from tribunal.textutil import tokenize


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class HashingEmbedder:
    """Deterministic hashed bag-of-words. Cosine similarity tracks token overlap.

    Not semantically deep, but fully offline and stable across runs — ideal as the
    default fallback and for tests (no model download, identical vectors every time).
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                h = hash_token(tok) % self.dim
                out[i, h] += 1.0
        return _normalize(out).tolist()


def hash_token(tok: str) -> int:
    # Stable across processes (Python's built-in hash is salted); FNV-1a 32-bit.
    h = 2166136261
    for ch in tok.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


class LocalEmbedder:
    """Chroma's bundled MiniLM (ONNX). Downloads once, then runs locally."""

    def __init__(self):
        from chromadb.utils import embedding_functions

        self._ef = embedding_functions.DefaultEmbeddingFunction()
        self.dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._ef(texts)
        return [list(map(float, v)) for v in vecs]


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedder == "openai" and s.openai_api_key:
        return OpenAIEmbedder(s.openai_api_key, s.embedding_model)
    if s.embedder == "local":
        try:
            return LocalEmbedder()
        except Exception:
            pass  # fall through to hashing if the model can't be loaded offline
    return HashingEmbedder()
