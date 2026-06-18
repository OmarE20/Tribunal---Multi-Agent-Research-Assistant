"""ChromaDB index of retrieved sources.

Sources are chunked, embedded (via the pluggable `Embedder`), and stored so the
grounding pass (verification layer 1) can ask "is there a passage that looks like this
claim?" and get back candidate passages with a semantic-similarity score. Embeddings
are precomputed and handed to Chroma directly, so Chroma is pure vector storage/search
and no embedding-function protocol is involved.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from tribunal.retrieve.embeddings import Embedder
from tribunal.schema import Source
from tribunal.textutil import sentence_split


@dataclass
class Passage:
    """A candidate evidence span returned from the index."""

    source_id: str
    text: str
    similarity: float | None = None  # 1 - cosine distance; None if no embedder used


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Group sentences into ~max_chars chunks so passages are coherent but searchable."""
    sents = sentence_split(text) or ([text] if text.strip() else [])
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) + 1 > max_chars:
            chunks.append(cur.strip())
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


class SourceIndex:
    def __init__(self, embedder: Embedder, chroma_dir: str | None = None,
                 collection_name: str | None = None):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        cfg = ChromaSettings(anonymized_telemetry=False)  # no outbound telemetry
        if chroma_dir:
            client = chromadb.PersistentClient(path=chroma_dir, settings=cfg)
            name = collection_name or "tribunal_sources"
        else:
            client = chromadb.EphemeralClient(settings=cfg)
            # Unique name per ephemeral index so concurrent runs/tests never collide.
            name = collection_name or f"tribunal_{uuid.uuid4().hex[:8]}"
        self._client = client
        self._collection = client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder

    def add_sources(self, sources: list[Source]) -> int:
        ids, docs, metas = [], [], []
        for src in sources:
            for i, chunk in enumerate(chunk_text(src.content)):
                ids.append(f"{src.id}::{i}")
                docs.append(chunk)
                metas.append({"source_id": src.id, "title": src.title})
        if not ids:
            return 0
        embeddings = self.embedder.embed(docs)
        self._collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
        return len(ids)

    def query(self, text: str, k: int = 4, source_ids: list[str] | None = None) -> list[Passage]:
        if self.count() == 0:
            return []
        qvec = self.embedder.embed([text])[0]
        where = {"source_id": {"$in": list(source_ids)}} if source_ids else None
        res = self._collection.query(
            query_embeddings=[qvec],
            n_results=max(1, min(k, self.count())),  # avoid Chroma's "k > n" warning
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[Passage] = []
        for doc, meta, dist in zip(docs, metas, dists):
            out.append(
                Passage(
                    source_id=(meta or {}).get("source_id", ""),
                    text=doc,
                    similarity=None if dist is None else max(0.0, 1.0 - float(dist)),
                )
            )
        return out

    def count(self) -> int:
        try:
            return self._collection.count()
        except Exception:
            return 0
