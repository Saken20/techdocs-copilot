"""Sparse (BM25), dense (Qdrant) and fusion (RRF) retrieval primitives."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from techdocs.core.config import Settings
from techdocs.core.types import Chunk
from techdocs.index.text import index_text, tokens

Hit = tuple[str, float]  # (chunk_id, score)


class BM25Index:
    """In-memory BM25 over all chunks; rebuilt after ingest (a few thousand chunks -> ms)."""

    def __init__(self, chunks: Sequence[Chunk] = ()) -> None:
        self.rebuild(chunks)

    def rebuild(self, chunks: Sequence[Chunk]) -> None:
        self.ids = [c.chunk_id for c in chunks]
        self._docs = [tokens(index_text(c)) for c in chunks]
        self._bm25 = BM25Okapi(self._docs) if self._docs else None
        self._postings: dict[str, set[int]] = {}
        for i, toks in enumerate(self._docs):
            for t in toks:
                self._postings.setdefault(t, set()).add(i)

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[Hit]:
        q = tokens(query)
        if self._bm25 is None or not q:
            return []
        scores = self._bm25.get_scores(q)
        # only docs sharing a token: Okapi idf can be <= 0 for common terms in small corpora
        cands = set().union(*(self._postings.get(t, set()) for t in q))
        order = sorted(cands, key=lambda i: (-scores[i], i))
        out: list[Hit] = []
        for i in order:
            if allowed is None or self.ids[i] in allowed:
                out.append((self.ids[i], float(scores[i])))
                if len(out) >= k:
                    break
        return out


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorIndex:
    """Qdrant collection: server when QDRANT_URL is set, else embedded local mode."""

    def __init__(self, settings: Settings, dim: int) -> None:
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, timeout=30)
        elif settings.qdrant_location == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=settings.qdrant_location)
        self.collection = settings.qdrant_collection
        self.dim = dim
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        points = [
            qm.PointStruct(
                id=point_id(c.chunk_id),
                vector=list(v),
                payload={
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "kind": c.kind.value,
                    "model": c.meta.get("model", ""),
                },
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self.client.delete(
                self.collection,
                points_selector=qm.PointIdsList(points=[point_id(i) for i in chunk_ids]),
            )

    def search(
        self,
        vector: Sequence[float],
        k: int,
        *,
        models: Sequence[str] = (),
        kinds: Sequence[str] = (),
    ) -> list[Hit]:
        must: list[qm.Condition] = []
        if models:
            must.append(qm.FieldCondition(key="model", match=qm.MatchAny(any=list(models))))
        if kinds:
            must.append(qm.FieldCondition(key="kind", match=qm.MatchAny(any=list(kinds))))
        res = self.client.query_points(
            self.collection,
            query=list(vector),
            limit=k,
            query_filter=qm.Filter(must=must) if must else None,
            with_payload=True,
        )
        return [(str((p.payload or {})["chunk_id"]), float(p.score)) for p in res.points]

    def set_model(self, doc_id: str, model: str) -> None:
        self.client.set_payload(
            self.collection,
            payload={"model": model},
            points=qm.Filter(
                must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))]
            ),
        )

    def count(self) -> int:
        return int(self.client.count(self.collection).count)

    def close(self) -> None:
        self.client.close()


def rrf(rankings: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion; ties keep first-seen order."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])
