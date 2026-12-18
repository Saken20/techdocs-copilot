"""Shared pure-data types.

Conventions: ``page`` is 1-based (as shown in PDF.js); ``bbox`` is (x0, y0, x1, y1) in PDF
points with a top-left origin, i.e. PyMuPDF coordinates.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

BBox = tuple[float, float, float, float]


class Language(StrEnum):
    KK = "kk"
    RU = "ru"
    EN = "en"


class ChunkKind(StrEnum):
    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    DIAGRAM = "diagram"  # VLM description + labels of an image / vector drawing
    OCR = "ocr"  # text recognised on a scanned page


class QuestionCategory(StrEnum):
    TEXT = "text"
    TABLE = "table"
    DIAGRAM = "diagram"
    SCAN = "scan"
    PROCEDURE = "procedure"
    GRAPH = "graph"
    UNANSWERABLE = "unanswerable"


def content_hash(*parts: str) -> str:
    """Stable sha256 over parts; used for chunk ids and incremental reindex."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def bbox_union(boxes: list[BBox]) -> BBox:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def bbox_iou(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


class Chunk(BaseModel):
    """Retrievable unit. ``chunk_id`` is derived from doc_id + content_hash, so unchanged
    content keeps its id across re-ingests."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    page: int
    bbox: BBox
    kind: ChunkKind
    text: str
    section: str = ""
    lang: Language = Language.RU
    content_hash: str
    image_ref: str | None = None  # path of the cropped image for DIAGRAM chunks
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def build(
        cls,
        *,
        doc_id: str,
        page: int,
        bbox: BBox,
        kind: ChunkKind,
        text: str,
        section: str = "",
        lang: Language = Language.RU,
        image_ref: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Chunk:
        h = content_hash(kind.value, section, text)
        return cls(
            chunk_id=f"{doc_id}:{h[:16]}",
            doc_id=doc_id,
            page=page,
            bbox=bbox,
            kind=kind,
            text=text,
            section=section,
            lang=lang,
            content_hash=h,
            image_ref=image_ref,
            meta=meta or {},
        )


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    source: str = ""  # which retriever/stage produced it (bm25, dense, rrf, rerank, graph)


class Citation(BaseModel):
    doc_id: str
    page: int
    bbox: BBox
    chunk_id: str = ""
    quote: str = ""


class ChecklistStep(BaseModel):
    n: int = Field(ge=1)
    action: str
    caution: str | None = None


class ProcedureChecklist(BaseModel):
    """Structured output for procedure answers (JSON schema sent to the LLM)."""

    title: str
    steps: list[ChecklistStep] = Field(min_length=1)
    tools: list[str] = Field(default_factory=list)
    citations: list[int] = Field(default_factory=list, description="indices of context chunks")


class Answer(BaseModel):
    question: str
    lang: Language
    text: str
    found: bool
    citations: list[Citation] = Field(default_factory=list)
    checklist: ProcedureChecklist | None = None
    pipeline: str = ""
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = 0.0
    trace: list[dict[str, Any]] = Field(default_factory=list)


class LLMUsage(BaseModel):
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class LLMResponse(BaseModel):
    content: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    raw_content: str = ""
    finish_reason: str | None = None


class Message(BaseModel):
    role: str
    content: str

    def to_openai(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}
