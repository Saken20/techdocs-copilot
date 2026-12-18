"""Graph retrieval: find anchor entities in the question, walk 1-2 hops, return provenance."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from techdocs.core.protocols import Embedder
from techdocs.graph.extract import code_key
from techdocs.index.text import ASM_RE, CODE_RE, PART_RE, PROC_RE, overlap
from techdocs.store.db import Relation, Store

_WANT_CODES = re.compile(r"код|ошиб|error|code|fault|қате|ақау", re.I)
_WANT_PARTS = re.compile(r"детал|запчаст|состоит|part|consist|component|бөлшек", re.I)
_ASM_HINT = re.compile(r"узел|узл|assembly|unit|drive|торап", re.I)
_PART_HINT = re.compile(r"детал|part|бөлшек", re.I)
_WANT_PROC = re.compile(
    r"процедур|устран|делать|чек-?лист|fix|procedure|checklist|рәсім|түзет", re.I
)

_RELATIONAL = re.compile(
    "|".join(p.pattern for p in (_WANT_CODES, _WANT_PARTS, _WANT_PROC, _ASM_HINT)), re.I
)
NAME_SIM_MIN = 0.45  # cosine floor for name-based anchors (bge-m3 cross-lingual)


@dataclass
class GraphResult:
    anchors: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.chunk_ids


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b, strict=False))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0


class GraphRetriever:
    def __init__(self, store: Store, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self._name_vecs: dict[str, list[float]] = {}
        self._names: dict[str, tuple[str, str, str]] = {}  # entity_id -> (type, name, model)

    def invalidate(self) -> None:
        self._name_vecs.clear()
        self._names.clear()

    async def _ensure_names(self) -> None:
        if self._names:
            return
        rows = [
            r
            for t in ("assembly", "part")
            for r in self.store.entities(t)
            if r.name and len(r.name) > 2
        ]
        self._names = {r.entity_id: (r.type, r.name, r.model) for r in rows}
        if rows:
            vecs = await self.embedder.embed([r.name for r in rows])
            self._name_vecs = {r.entity_id: v for r, v in zip(rows, vecs, strict=True)}

    async def _anchors(self, q: str, models: Sequence[str]) -> list[str]:
        ids: list[str] = []
        for m in models:
            ids += [f"error_code:{code_key(m, c)}" for c in CODE_RE.findall(q)]
        ids += [f"part:{p}" for p in PART_RE.findall(q) if p not in models]
        ids += [f"assembly:{a}" for a in ASM_RE.findall(q)]
        ids += [f"procedure:{p}" for p in PROC_RE.findall(q)]
        if ids:
            return list(dict.fromkeys(ids))
        if not _RELATIONAL.search(q):
            return []  # name similarity alone anchors almost anything (e.g. parameter questions)
        await self._ensure_names()
        if not self._names:
            return []
        qv = (await self.embedder.embed([q]))[0]
        best: tuple[float, str] | None = None
        hint = "assembly" if _ASM_HINT.search(q) else "part" if _PART_HINT.search(q) else ""
        for eid, (etype, name, model) in self._names.items():
            if models and model not in models:
                continue
            s = _cos(qv, self._name_vecs[eid]) + 0.5 * overlap(name, q)
            s += 0.1 if etype == hint else 0.0
            if best is None or s > best[0]:
                best = (s, eid)
        return [best[1]] if best and best[0] >= NAME_SIM_MIN else []

    async def search(self, question: str, models: Sequence[str] = ()) -> GraphResult:
        anchors = await self._anchors(question, models)
        res = GraphResult(anchors=anchors)
        if not anchors:
            return res
        names = {r.entity_id: r.name for t in ("assembly", "part", "error_code", "procedure")
                 for r in self.store.entities(t)}  # fmt: skip
        want_codes = bool(_WANT_CODES.search(question))
        want_parts = bool(_WANT_PARTS.search(question))
        want_proc = bool(_WANT_PROC.search(question))
        rels = self.store.relations(anchors)
        picked: list[Relation] = []
        for r in rels:
            other = r.dst if r.src in anchors else r.src
            otype = other.split(":", 1)[0]
            if want_codes and otype != "error_code" and not want_proc:
                continue
            if want_parts and not want_codes and r.rel != "HAS_PART":
                continue
            if r.rel in ("HAS_ASSEMBLY", "HAS_ERROR"):
                continue
            picked.append(r)
        # error -> procedure -> procedure text (2nd hop) for "how to fix E-xx"
        procs = [r.dst for r in picked if r.rel == "FIXED_BY"]
        if want_proc and procs:
            picked += [r for r in self.store.relations(procs) if r.rel == "DESCRIBED_IN"]
        picked.sort(key=lambda r: (r.method != "table", -r.confidence))
        for r in picked:
            src = names.get(r.src, "")
            dst = names.get(r.dst, "")
            fact = f"{_short(r.src)} {src} -[{r.rel}]-> {_short(r.dst)} {dst}".strip()
            if fact not in res.facts:
                res.facts.append(re.sub(r"\s+", " ", fact))
            if r.chunk_id not in res.chunk_ids:
                res.chunk_ids.append(r.chunk_id)
        res.relations = picked
        return res


def _short(eid: str) -> str:
    key = eid.split(":", 1)[-1]
    return key.split("/", 1)[-1]
