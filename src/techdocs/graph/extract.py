"""Knowledge-graph extraction: model -> assembly -> part -> error_code -> procedure.

Rules over table rows/text segments give high-precision edges; the optional LLM pass adds
edges from free text, and every LLM edge must reference ids present in its source chunk.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from techdocs.core.logging import get_logger
from techdocs.core.protocols import LLM
from techdocs.core.types import Chunk, ChunkKind
from techdocs.index.text import ASM_RE, CODE_RE, PART_RE, PROC_RE
from techdocs.store.db import Relation

log = get_logger(__name__)

Entity = tuple[str, str, str, str]  # (type, key, name, model)


_CODE_NORM = re.compile(r"E-?(\d+)")


def code_key(model: str, code: str) -> str:
    return model + "/" + _CODE_NORM.sub(r"E-\1", code)


def _name_after(cell: str, ident: str) -> str:
    rest = cell.split(ident, 1)[1] if ident in cell else ""
    rest = re.sub(r"^[\s—\-:]*(узел|node|торап)?\s*", "", rest, flags=re.I)
    return re.split(r"[:;(]", rest, maxsplit=1)[0].strip(" «»\"'.,")


def _name_before(cell: str, ident: str) -> str:
    head = cell.split(ident, 1)[0]
    return head.rstrip(" ,(—-").split(";")[-1].strip(" «»\"'.,")


class _Collector:
    def __init__(self, model: str) -> None:
        self.model = model
        self.entities: list[Entity] = []
        self.relations: list[Relation] = []

    def ent(self, etype: str, key: str, name: str = "") -> str:
        self.entities.append((etype, key, name, self.model))
        return f"{etype}:{key}"

    def rel(self, src: str, rel: str, dst: str, c: Chunk, method: str, conf: float = 1.0) -> None:
        self.relations.append(
            Relation(src, rel, dst, c.doc_id, c.page, c.bbox, c.chunk_id, method, conf)
        )


def _row_edges(col: _Collector, c: Chunk, cells: Sequence[str], header: Sequence[str]) -> None:
    joined = " | ".join(cells)
    codes = [m.group(0) for m in CODE_RE.finditer(joined)]
    parts = [m.group(0) for m in PART_RE.finditer(joined) if m.group(0) != col.model]
    asms = [m.group(0) for m in ASM_RE.finditer(joined)]
    procs = [m.group(0) for m in PROC_RE.finditer(joined)]
    model_id = col.ent("model", col.model, col.model) if col.model else ""

    asm_ids: list[str] = []
    for a in dict.fromkeys(asms):
        cell = next(x for x in cells if a in x)
        asm_ids.append(col.ent("assembly", a, _name_after(cell, a)))
        if model_id:
            col.rel(model_id, "HAS_ASSEMBLY", asm_ids[-1], c, "table")
    part_ids: list[str] = []
    for p in dict.fromkeys(parts):
        idx = next(i for i, x in enumerate(cells) if p in x)
        cell = cells[idx]
        if cell.strip() == p and idx + 1 < len(cells):
            name = cells[idx + 1]  # parts list: "PN | name | ..."
        elif cell.strip() == p:
            name = cells[1] if idx > 1 else ""  # legend: "label | name | ... | PN"
        else:
            name = _name_before(cell, p)
        part_ids.append(col.ent("part", p, name))
        for a in asm_ids:
            col.rel(a, "HAS_PART", part_ids[-1], c, "table")
    if c.doc_id.find("-sch-") >= 0 and part_ids:
        sch = col.ent("schematic", c.doc_id, str(c.meta.get("title", c.doc_id)))
        for p_id in part_ids:
            col.rel(p_id, "SHOWN_ON", sch, c, "table")
    for code in dict.fromkeys(codes):
        if not col.model:
            continue
        desc = next((x for x in cells if x and code not in x and not PART_RE.search(x)), "")
        cid = col.ent("error_code", code_key(col.model, code), desc)
        col.rel(model_id, "HAS_ERROR", cid, c, "table")
        for a in asm_ids:
            col.rel(cid, "IN_ASSEMBLY", a, c, "table")
        for p_id in part_ids:
            col.rel(cid, "AFFECTS", p_id, c, "table")
        for pr in dict.fromkeys(procs):
            col.rel(cid, "FIXED_BY", col.ent("procedure", pr), c, "table")


def _text_edges(col: _Collector, c: Chunk) -> None:
    text = c.text
    m = PROC_RE.search(c.section)
    if m:  # procedure body: heading "P-LF-01. Name"
        pid = col.ent("procedure", m.group(0), c.section.split(".", 1)[-1].strip())
        col.rel(pid, "DESCRIBED_IN", f"doc:{c.doc_id}", c, "text")
        for p in dict.fromkeys(PART_RE.findall(text)):
            if p == col.model:
                continue
            col.rel(pid, "INVOLVES", col.ent("part", p), c, "text")
    # "LF-A1 — узел ...: part (LF-7312); ..." -> segment text between assembly ids
    hits = list(ASM_RE.finditer(text))
    for i, h in enumerate(hits):
        seg = text[h.start() : hits[i + 1].start() if i + 1 < len(hits) else len(text)]
        aid = col.ent("assembly", h.group(0), _name_after(seg.split("\n")[0], h.group(0)))
        if col.model:
            col.rel(col.ent("model", col.model, col.model), "HAS_ASSEMBLY", aid, c, "text")
        for p in dict.fromkeys(PART_RE.findall(seg)):
            if p == col.model:
                continue
            col.rel(aid, "HAS_PART", col.ent("part", p), c, "text")


def extract_rules(chunks: Sequence[Chunk]) -> tuple[list[Entity], list[Relation]]:
    by_model: dict[str, _Collector] = {}
    for c in chunks:
        model = str(c.meta.get("model", ""))
        col = by_model.setdefault(model, _Collector(model))
        if c.kind == ChunkKind.TABLE:
            _row_edges(col, c, c.meta.get("cells", []), c.meta.get("header", []))
        elif c.kind in (ChunkKind.TEXT, ChunkKind.OCR):
            _text_edges(col, c)
    ents = [e for col in by_model.values() for e in col.entities]
    rels = [r for col in by_model.values() for r in col.relations]
    return ents, _dedupe(rels)


def _dedupe(rels: list[Relation]) -> list[Relation]:
    seen: set[tuple[str, str, str, str]] = set()
    out: list[Relation] = []
    for r in rels:
        k = (r.src, r.rel, r.dst, r.chunk_id)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


# ---------- LLM extraction ----------

EntityType = Literal["assembly", "part", "error_code", "procedure"]


class Triple(BaseModel):
    head: str = Field(description="identifier exactly as in text, e.g. LF-A1, LF-8317, E-32")
    head_type: EntityType
    relation: Literal["HAS_PART", "AFFECTS", "IN_ASSEMBLY", "FIXED_BY", "INVOLVES"]
    tail: str
    tail_type: EntityType


class Triples(BaseModel):
    triples: list[Triple] = Field(default_factory=list)


EXTRACT_PROMPT = (
    "Extract relations between equipment entities from the text. Entity identifiers: "
    "assembly like XX-A1, part like XX-1234, error code like E-32, procedure like P-XX-01. "
    "Relations: assembly HAS_PART part; error_code AFFECTS part; error_code IN_ASSEMBLY "
    "assembly; error_code FIXED_BY procedure; procedure INVOLVES part. Use only identifiers "
    "that literally appear in the text. Return an empty list if there are none."
)

SIGNATURES = {
    ("assembly", "part"): "HAS_PART",
    ("error_code", "part"): "AFFECTS",
    ("error_code", "assembly"): "IN_ASSEMBLY",
    ("error_code", "procedure"): "FIXED_BY",
    ("procedure", "part"): "INVOLVES",
}

_ID_RE = {
    "assembly": ASM_RE,
    "part": PART_RE,
    "error_code": CODE_RE,
    "procedure": PROC_RE,
}


async def extract_llm(llm: LLM, chunks: Sequence[Chunk]) -> tuple[list[Entity], list[Relation]]:
    """LLM edges from free text; ids not literally in the chunk are dropped (no hallucinations)."""
    ents: list[Entity] = []
    rels: list[Relation] = []
    for c in chunks:
        if c.kind not in (ChunkKind.TEXT, ChunkKind.OCR):
            continue
        found = sum(bool(r.search(c.text)) for r in _ID_RE.values())
        if found < 2:  # a relation needs two ids
            continue
        model = str(c.meta.get("model", ""))
        try:
            out, _ = await llm.chat_structured(
                [
                    {"role": "system", "content": EXTRACT_PROMPT},
                    {"role": "user", "content": c.text},
                ],
                Triples,
                tag="graph_extract",
            )
        except Exception as e:
            log.warning("graph_llm_failed", chunk_id=c.chunk_id, error=str(e)[:200])
            continue
        col = _Collector(model)
        for t in out.triples:
            ok = all(
                _ID_RE[typ].fullmatch(x) and x in c.text
                for x, typ in ((t.head, t.head_type), (t.tail, t.tail_type))
            )
            if not ok or (model == "" and "error_code" in (t.head_type, t.tail_type)):
                continue
            h = t.head if t.head_type != "error_code" else code_key(model, t.head)
            tl = t.tail if t.tail_type != "error_code" else code_key(model, t.tail)
            rel = SIGNATURES.get((t.head_type, t.tail_type))
            if rel is None:  # the label is derived from types; 1.7B models mislabel it
                continue
            col.rel(col.ent(t.head_type, h), rel, col.ent(t.tail_type, tl), c, "llm", 0.7)
        ents += col.entities
        rels += col.relations
    return ents, _dedupe(rels)
