"""Retrieval pipelines (ablation): bm25 | hybrid | hybrid_rerank | +graph | agentic."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from techdocs.core.config import PipelineName, Settings
from techdocs.core.logging import get_logger
from techdocs.core.protocols import LLM, Embedder, Reranker
from techdocs.core.telemetry import span
from techdocs.core.types import Chunk, ChunkKind, RetrievedChunk, content_hash
from techdocs.graph.query import GraphResult, GraphRetriever
from techdocs.index.search import BM25Index, Hit, VectorIndex, rrf
from techdocs.index.text import designators, find_models, identifiers, index_text
from techdocs.store.db import Store

log = get_logger(__name__)

Tool = Literal["text", "table", "diagram", "graph"]
TOOL_KINDS: dict[str, tuple[str, ...]] = {
    "text": (ChunkKind.TEXT.value, ChunkKind.HEADING.value, ChunkKind.OCR.value),
    "table": (ChunkKind.TABLE.value,),
    "diagram": (ChunkKind.DIAGRAM.value, ChunkKind.TABLE.value),
}
DESIG_BOOST = 0.4  # exact schematic designator match beats a graph neighbour


class ToolPlan(BaseModel):
    tools: list[Tool] = Field(min_length=1)
    query: str = Field(description="search query; keep codes, part numbers and model names")


class Reformulation(BaseModel):
    query: str


PLAN_PROMPT = (
    "You route a question about equipment documentation to search tools. Tools: "
    "text (manuals, procedures, scanned bulletins), table (error-code, parts and parameter "
    "tables), diagram (schematics, assembly drawings, legends), graph (relations "
    "model->assembly->part->error code->procedure; use for 'which codes/parts belong to ...'). "
    "Pick 1-3 tools and write a concise search query in Russian, keeping identifiers."
)
REFORMULATE_PROMPT = (
    "The search results for the query were weak. Rewrite it as a different, more specific "
    "search query in Russian (synonyms, technical terms, identifiers). Return only the query."
)


@dataclass
class Retrieval:
    query: str
    pipeline: str
    chunks: list[RetrievedChunk]
    best_score: float | None = None  # cross-encoder relevance, None without a reranker
    graph: GraphResult | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        *,
        settings: Settings,
        store: Store,
        vectors: VectorIndex,
        embedder: Embedder,
        reranker: Reranker,
        graph: GraphRetriever,
        llm: LLM | None = None,
    ) -> None:
        self.s = settings
        self.store = store
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self.graph = graph
        self.llm = llm
        self.bm25 = BM25Index()
        self.chunks: dict[str, Chunk] = {}
        self.models: list[str] = []
        self.known_ids: set[str] = set()
        self.refresh()

    def refresh(self) -> None:
        all_chunks = self.store.all_chunks()
        self.chunks = {c.chunk_id: c for c in all_chunks}
        self.bm25.rebuild(all_chunks)
        self.models = sorted({d.model for d in self.store.docs() if d.model})
        self.known_ids = {i for c in all_chunks for i in identifiers(c.text)}
        self.graph.invalidate()

    def unknown_ids(self, question: str) -> list[str]:
        """Identifiers the question names but no document contains (e.g. a non-existent model)."""
        if not self.known_ids:
            return []
        return sorted(identifiers(question) - self.known_ids)

    # ---------- primitives ----------

    def _allowed(self, models: Sequence[str], kinds: Sequence[str] = ()) -> set[str] | None:
        if not models and not kinds:
            return None
        return {
            cid
            for cid, c in self.chunks.items()
            if (not models or c.meta.get("model") in models)
            and (not kinds or c.kind.value in kinds)
        }

    async def _hybrid(
        self, q: str, models: Sequence[str], kinds: Sequence[str] = (), dense: bool = True
    ) -> list[Hit]:
        k = self.s.candidate_k
        bm = self.bm25.search(q, k, self._allowed(models, kinds))
        if not dense:
            return bm
        qv = (await self.embedder.embed([q]))[0]
        dn = self.vectors.search(qv, k, models=models, kinds=kinds)
        return rrf([bm, dn], self.s.rrf_k)

    def _rerank(
        self, q: str, hits: Sequence[Hit], boost: frozenset[str] | set[str] = frozenset()
    ) -> list[RetrievedChunk]:
        pool = [self.chunks[cid] for cid, _ in hits[: self.s.rerank_pool] if cid in self.chunks]
        if not pool:
            return []
        with span("retrieval.rerank", n=len(pool)):
            scores = self.reranker.score(q, [index_text(c)[:1500] for c in pool])
        want = designators(q)
        out = [
            RetrievedChunk(
                chunk=c,
                score=s
                + (self.s.graph_boost if c.chunk_id in boost else 0.0)
                + (DESIG_BOOST if want and want & designators(c.text) else 0.0),
                source="rerank+graph" if c.chunk_id in boost else "rerank",
            )
            for c, s in zip(pool, scores, strict=True)
        ]
        out.sort(key=lambda r: -r.score)
        return out

    def _as_retrieved(self, hits: Sequence[Hit], source: str) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(chunk=self.chunks[cid], score=s, source=source)
            for cid, s in hits
            if cid in self.chunks
        ]

    def _graph_chunk(self, g: GraphResult) -> RetrievedChunk | None:
        prov = [self.chunks[c] for c in g.chunk_ids if c in self.chunks]
        if not prov or not g.facts:
            return None
        text = "Граф знаний (связи из документации):\n" + "\n".join(g.facts[:20])
        first = prov[0]
        chunk = Chunk(
            chunk_id=f"graph:{content_hash(text)[:16]}",
            doc_id=first.doc_id,
            page=first.page,
            bbox=first.bbox,
            kind=ChunkKind.TEXT,
            text=text,
            section="graph",
            lang=first.lang,
            content_hash=content_hash(text),
            meta={"graph": True, "provenance": [c.chunk_id for c in prov], **first.meta},
        )
        return RetrievedChunk(chunk=chunk, score=1.0, source="graph")

    # ---------- pipelines ----------

    async def retrieve(self, question: str, pipeline: PipelineName | None = None) -> Retrieval:
        name: PipelineName = pipeline or self.s.pipeline
        models = find_models(question, self.models) if self.s.model_filter else []
        t0 = time.perf_counter()
        with span("retrieval", pipeline=name, models=",".join(models)) as sp:
            if name == "agentic":
                r = await self._agentic(question, models)
            else:
                r = await self._static(question, name, models)
            sp.set_attribute("techdocs.best_score", r.best_score or 0.0)
        r.trace.insert(0, {"step": "retrieve", "pipeline": name, "models": models,
                           "ms": round((time.perf_counter() - t0) * 1000, 1)})  # fmt: skip
        return r

    async def _static(self, q: str, name: PipelineName, models: list[str]) -> Retrieval:
        k = self.s.top_k
        if name == "bm25":
            return Retrieval(
                q, name, self._as_retrieved(await self._hybrid(q, models, dense=False), "bm25")[:k]
            )
        fused = await self._hybrid(q, models)
        if name == "hybrid":
            return Retrieval(q, name, self._as_retrieved(fused, "rrf")[:k])
        g: GraphResult | None = None
        boost: set[str] = set()
        if name == "hybrid_rerank_graph":
            g = await self.graph.search(q, models)
            if not g.empty:
                fused = rrf([fused, [(c, 1.0) for c in g.chunk_ids]], self.s.rrf_k)
                boost = set(g.chunk_ids)
        ranked = self._rerank(q, fused, boost)
        best = max((r.score for r in ranked), default=0.0)
        out = ranked[:k]
        trace: list[dict[str, Any]] = []
        if g is not None:
            trace.append({"step": "graph", "anchors": g.anchors, "facts": g.facts[:10]})
            gc = self._graph_chunk(g)
            if gc is not None:
                out = [gc, *out][:k]
        return Retrieval(q, name, out, best_score=min(best, 1.0), graph=g, trace=trace)

    async def _agentic(self, question: str, models: list[str]) -> Retrieval:
        trace: list[dict[str, Any]] = []
        plan = ToolPlan(tools=["text", "table", "diagram", "graph"], query=question)
        if self.llm is not None:
            try:
                plan, _ = await self.llm.chat_structured(
                    [
                        {"role": "system", "content": PLAN_PROMPT},
                        {"role": "user", "content": question},
                    ],
                    ToolPlan,
                    tag="agent_plan",
                )
            except Exception as e:
                trace.append({"step": "plan_failed", "error": str(e)[:120]})
        trace.append({"step": "plan", "tools": plan.tools, "query": plan.query})

        best: Retrieval | None = None
        queries = [plan.query or question]
        for attempt in range(self.s.agentic_max_reformulations + 1):
            q = queries[-1]
            r = await self._run_tools(question, q, plan.tools, models)
            trace.append({"step": "search", "attempt": attempt, "query": q,
                          "best_score": round(r.best_score or 0.0, 3)})  # fmt: skip
            if best is None or (r.best_score or 0) > (best.best_score or 0):
                best = r
            if (r.best_score or 0) >= 2 * self.s.not_found_threshold or self.llm is None:
                break
            if attempt == self.s.agentic_max_reformulations:
                break
            try:
                ref, _ = await self.llm.chat_structured(
                    [
                        {"role": "system", "content": REFORMULATE_PROMPT},
                        {"role": "user", "content": f"Вопрос: {question}\nЗапрос: {q}"},
                    ],
                    Reformulation,
                    tag="agent_reformulate",
                )
            except Exception as e:
                trace.append({"step": "reformulate_failed", "error": str(e)[:120]})
                break
            if not ref.query.strip() or ref.query in queries:
                break
            queries.append(ref.query)
        assert best is not None
        best.pipeline = "agentic"
        best.trace = trace + best.trace
        return best

    async def _run_tools(
        self, question: str, q: str, tools: Sequence[str], models: list[str]
    ) -> Retrieval:
        rankings: list[list[Hit]] = []
        g: GraphResult | None = None
        for tool in dict.fromkeys(tools):
            if tool == "graph":
                g = await self.graph.search(question, models)
                if not g.empty:
                    rankings.append([(c, 1.0) for c in g.chunk_ids])
            else:
                rankings.append(await self._hybrid(q, models, TOOL_KINDS[tool]))
        fused = rrf(rankings, self.s.rrf_k)
        boost = set(g.chunk_ids) if g else set()
        ranked = self._rerank(question, fused, boost)
        out = ranked[: self.s.top_k]
        if g is not None and (gc := self._graph_chunk(g)) is not None:
            out = [gc, *out][: self.s.top_k]
        best = min(max((r.score for r in ranked), default=0.0), 1.0)
        trace = [{"step": "graph", "anchors": g.anchors, "facts": g.facts[:10]}] if g else []
        return Retrieval(q, "agentic", out, best_score=best, graph=g, trace=trace)
