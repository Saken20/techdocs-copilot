"""SQL storage (SQLite locally/tests, Postgres in compose): docs, chunks and the knowledge graph."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    func,
    insert,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from techdocs.core.types import BBox, Chunk, ChunkKind, Language

metadata = MetaData()

docs_t = Table(
    "docs",
    metadata,
    Column("doc_id", String(128), primary_key=True),
    Column("file", String(512)),
    Column("title", Text),
    Column("model", String(64)),
    Column("lang", String(4)),
    Column("pages", Integer),
    Column("sha256", String(64)),
)

chunks_t = Table(
    "chunks",
    metadata,
    Column("chunk_id", String(160), primary_key=True),
    Column("doc_id", String(128), index=True),
    Column("page", Integer),
    Column("bbox", String(128)),
    Column("kind", String(16)),
    Column("text", Text),
    Column("section", Text),
    Column("lang", String(4)),
    Column("content_hash", String(64)),
    Column("image_ref", Text, nullable=True),
    Column("meta", Text),
)

entities_t = Table(
    "entities",
    metadata,
    Column("entity_id", String(128), primary_key=True),  # "<type>:<key>"
    Column("type", String(24), index=True),
    Column("key", String(64)),
    Column("name", Text),
    Column("model", String(64), index=True),
)

relations_t = Table(
    "relations",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("src", String(128), index=True),
    Column("rel", String(32)),
    Column("dst", String(128), index=True),
    Column("doc_id", String(128), index=True),
    Column("page", Integer),
    Column("bbox", String(128)),
    Column("chunk_id", String(160)),
    Column("method", String(16)),  # table | text | llm
    Column("confidence", Float, default=1.0),
)


@dataclass(frozen=True)
class DocRecord:
    doc_id: str
    file: str
    title: str
    model: str
    lang: str
    pages: int
    sha256: str


@dataclass(frozen=True)
class Relation:
    src: str
    rel: str
    dst: str
    doc_id: str
    page: int
    bbox: BBox
    chunk_id: str
    method: str = "table"
    confidence: float = 1.0


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        if url in ("sqlite://", "sqlite:///:memory:"):
            # one shared in-memory DB across threads (tests, FastAPI threadpool)
            return create_engine(
                url, connect_args={"check_same_thread": False}, poolclass=StaticPool
            )
        path = url.split("///", 1)[-1]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True)


def _chunk_row(c: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "doc_id": c.doc_id,
        "page": c.page,
        "bbox": json.dumps(c.bbox),
        "kind": c.kind.value,
        "text": c.text,
        "section": c.section,
        "lang": c.lang.value,
        "content_hash": c.content_hash,
        "image_ref": c.image_ref,
        "meta": json.dumps(c.meta, ensure_ascii=False),
    }


def _row_chunk(r: Any) -> Chunk:
    return Chunk(
        chunk_id=r.chunk_id,
        doc_id=r.doc_id,
        page=r.page,
        bbox=tuple(json.loads(r.bbox)),
        kind=ChunkKind(r.kind),
        text=r.text,
        section=r.section or "",
        lang=Language(r.lang),
        content_hash=r.content_hash,
        image_ref=r.image_ref,
        meta=json.loads(r.meta or "{}"),
    )


class Store:
    def __init__(self, url: str) -> None:
        self.engine = make_engine(url)
        metadata.create_all(self.engine)

    # docs
    def upsert_doc(self, d: DocRecord) -> None:
        with self.engine.begin() as cx:
            cx.execute(delete(docs_t).where(docs_t.c.doc_id == d.doc_id))
            cx.execute(insert(docs_t).values(**d.__dict__))

    def docs(self) -> list[DocRecord]:
        with self.engine.connect() as cx:
            rows = cx.execute(select(docs_t).order_by(docs_t.c.doc_id)).all()
        return [DocRecord(**r._mapping) for r in rows]

    def doc(self, doc_id: str) -> DocRecord | None:
        with self.engine.connect() as cx:
            r = cx.execute(select(docs_t).where(docs_t.c.doc_id == doc_id)).first()
        return DocRecord(**r._mapping) if r else None

    # chunks
    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        if chunks:
            with self.engine.begin() as cx:
                cx.execute(insert(chunks_t), [_chunk_row(c) for c in chunks])

    def delete_chunks(self, ids: Iterable[str]) -> None:
        ids = list(ids)
        if ids:
            with self.engine.begin() as cx:
                cx.execute(delete(chunks_t).where(chunks_t.c.chunk_id.in_(ids)))

    def delete_doc_chunks(self, doc_id: str) -> None:
        with self.engine.begin() as cx:
            cx.execute(delete(chunks_t).where(chunks_t.c.doc_id == doc_id))

    def chunk_ids(self, doc_id: str) -> set[str]:
        with self.engine.connect() as cx:
            rows = cx.execute(select(chunks_t.c.chunk_id).where(chunks_t.c.doc_id == doc_id))
            return {r[0] for r in rows}

    def doc_chunks(self, doc_id: str) -> list[Chunk]:
        with self.engine.connect() as cx:
            q = select(chunks_t).where(chunks_t.c.doc_id == doc_id).order_by(chunks_t.c.chunk_id)
            return [_row_chunk(r) for r in cx.execute(q).all()]

    def all_chunks(self) -> list[Chunk]:
        with self.engine.connect() as cx:
            rows = cx.execute(select(chunks_t).order_by(chunks_t.c.chunk_id)).all()
        return [_row_chunk(r) for r in rows]

    def get_chunks(self, ids: Sequence[str]) -> list[Chunk]:
        if not ids:
            return []
        with self.engine.connect() as cx:
            rows = cx.execute(select(chunks_t).where(chunks_t.c.chunk_id.in_(list(ids)))).all()
        by_id = {r.chunk_id: _row_chunk(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def count_chunks(self) -> int:
        with self.engine.connect() as cx:
            return int(cx.execute(select(func.count()).select_from(chunks_t)).scalar_one())

    # graph
    def upsert_entities(self, entities: Iterable[tuple[str, str, str, str]]) -> None:
        """(type, key, name, model); a longer name wins over an existing shorter one."""
        with self.engine.begin() as cx:
            for etype, key, name, model in entities:
                eid = f"{etype}:{key}"
                cur = cx.execute(select(entities_t).where(entities_t.c.entity_id == eid)).first()
                if cur is None:
                    cx.execute(
                        insert(entities_t).values(
                            entity_id=eid, type=etype, key=key, name=name, model=model
                        )
                    )
                elif len(name) > len(cur.name or ""):
                    cx.execute(
                        entities_t.update().where(entities_t.c.entity_id == eid).values(name=name)
                    )

    def replace_relations(self, doc_id: str, rels: Sequence[Relation]) -> None:
        with self.engine.begin() as cx:
            cx.execute(delete(relations_t).where(relations_t.c.doc_id == doc_id))
            if rels:
                cx.execute(
                    insert(relations_t),
                    [{**r.__dict__, "bbox": json.dumps(r.bbox)} for r in rels],
                )

    def entities(self, etype: str | None = None, model: str | None = None) -> list[Any]:
        q = select(entities_t)
        if etype:
            q = q.where(entities_t.c.type == etype)
        if model:
            q = q.where(entities_t.c.model == model)
        with self.engine.connect() as cx:
            return list(cx.execute(q).all())

    def relations(
        self, entity_ids: Sequence[str] = (), doc_id: str | None = None
    ) -> list[Relation]:
        q = select(relations_t)
        if doc_id:
            q = q.where(relations_t.c.doc_id == doc_id)
        if entity_ids:
            ids = list(entity_ids)
            q = q.where(relations_t.c.src.in_(ids) | relations_t.c.dst.in_(ids))
        with self.engine.connect() as cx:
            rows = cx.execute(q).all()
        return [
            Relation(
                src=r.src,
                rel=r.rel,
                dst=r.dst,
                doc_id=r.doc_id,
                page=r.page,
                bbox=tuple(json.loads(r.bbox)),
                chunk_id=r.chunk_id,
                method=r.method,
                confidence=r.confidence,
            )
            for r in rows
        ]

    def graph_stats(self) -> dict[str, int]:
        with self.engine.connect() as cx:
            ents = cx.execute(
                select(entities_t.c.type, func.count()).group_by(entities_t.c.type)
            ).all()
            rels = cx.execute(select(func.count()).select_from(relations_t)).scalar_one()
        return {**{f"entities_{t}": int(n) for t, n in ents}, "relations": int(rels)}

    def delete_doc(self, doc_id: str) -> None:
        with self.engine.begin() as cx:
            for t in (chunks_t, relations_t, docs_t):
                cx.execute(delete(t).where(t.c.doc_id == doc_id))
