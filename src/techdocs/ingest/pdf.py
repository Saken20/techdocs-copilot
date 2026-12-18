"""PDF -> chunks with PyMuPDF: text by heading, table rows, diagram regions (VLM), OCR for scans."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from techdocs.core.lang import detect_language
from techdocs.core.logging import get_logger
from techdocs.core.protocols import VLM, OCREngine, OCRLine
from techdocs.core.types import BBox, Chunk, ChunkKind, Language, bbox_union
from techdocs.store.db import DocRecord

log = get_logger(__name__)

DIAGRAM_PROMPT = (
    "Briefly describe this technical drawing in Russian in 3 sentences: drawing type, main "
    "components with their labels, and how they are connected. Use only labels you can see."
)
OCR_PROMPT = (
    "Transcribe all text in this image exactly as written, line by line, keeping the original "
    "language (Russian/Kazakh/English) and numbers. Output only the text."
)

MAX_CHUNK_CHARS = 900
_MODEL_IN_TITLE = re.compile(r"(?<![\w-])[A-Z]{2}-\d{2,4}(?![\w-])")


def is_heading(ln: Line, body: float) -> bool:
    if len(ln.text) >= 160 or len(ln.text) < 3 or not re.search(r"[^\W\d_]", ln.text):
        return False
    return (ln.bold and ln.size >= body + 1.0) or ln.size >= body + 3.0


@dataclass
class Line:
    text: str
    bbox: BBox
    size: float = 10.0
    bold: bool = False


@dataclass
class ParseStats:
    pages: int = 0
    scanned_pages: int = 0
    tables: int = 0
    diagrams: int = 0
    vlm_calls: int = 0
    vlm_cache_hits: int = 0
    ocr_lines: int = 0
    ocr_failed: int = 0


@dataclass
class ParsedDoc:
    record: DocRecord
    chunks: list[Chunk]
    stats: ParseStats = field(default_factory=ParseStats)


class VLMCache:
    """sha256(image) + model + prompt -> text, persisted as JSON so re-ingest skips the VLM."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, str] = {}
        if path and path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def key(png: bytes, model: str, prompt: str) -> str:
        return hashlib.sha256(png + model.encode() + prompt.encode()).hexdigest()

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=0), "utf-8")


def _r(b: Any) -> BBox:
    return (round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2))


def _inside(inner: BBox, outer: BBox, tol: float = 2.0) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] - tol <= cx <= outer[2] + tol and outer[1] - tol <= cy <= outer[3] + tol


def _overlap_frac(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("­", "")).strip()


class PdfParser:
    def __init__(
        self,
        *,
        vlm: VLM | None = None,
        ocr: OCREngine | None = None,
        ocr_with_vlm: bool = False,
        vlm_cache: VLMCache | None = None,
        crops_dir: Path | None = None,
        ocr_dpi: int = 200,
    ) -> None:
        self.vlm = vlm
        self.ocr = ocr
        self.ocr_with_vlm = ocr_with_vlm and vlm is not None
        self.cache = vlm_cache or VLMCache(None)
        self.crops_dir = crops_dir
        self.ocr_dpi = ocr_dpi

    async def _vlm(self, png: bytes, prompt: str, stats: ParseStats) -> str:
        if self.vlm is None:
            return ""
        key = VLMCache.key(png, self.vlm.model, prompt)
        if key in self.cache.data:
            stats.vlm_cache_hits += 1
            return self.cache.data[key]
        try:
            text = (await self.vlm.describe(png, prompt)).strip()
        except Exception as e:  # VLM is best-effort: labels still make the diagram searchable
            log.warning("vlm_failed", error=str(e)[:200])
            return ""
        stats.vlm_calls += 1
        if text:  # empty = thinking ran out of tokens; retry on the next ingest
            self.cache.data[key] = text
        return text

    async def _vlm_lines(
        self, page: pymupdf.Page, pairs: list[tuple[str, BBox]], stats: ParseStats
    ) -> list[str]:
        out: list[str] = []
        for _, b in pairs:
            crop = page.get_pixmap(clip=_line_clip(b), dpi=self.ocr_dpi).tobytes("png")
            text = " ".join(
                _clean(v) for v in (await self._vlm(crop, OCR_PROMPT, stats)).splitlines()
            )
            out.append(text.strip())
        # keep line/bbox alignment only if every line was read
        return out if all(out) else [t for t in out if t]

    def _save_crop(self, doc_id: str, page_no: int, png: bytes) -> str | None:
        if self.crops_dir is None:
            return None
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        name = f"{doc_id}-p{page_no}-{hashlib.sha256(png).hexdigest()[:12]}.png"
        (self.crops_dir / name).write_bytes(png)
        return f"crops/{name}"

    async def parse(self, path: Path, doc_id: str | None = None) -> ParsedDoc:
        doc_id = doc_id or path.stem
        raw = path.read_bytes()
        stats = ParseStats()
        chunks: list[Chunk] = []
        title = ""
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            stats.pages = len(pdf)
            for pno, page in enumerate(pdf, start=1):
                page_chunks, page_title = await self._parse_page(doc_id, pno, page, stats)
                title = title or page_title
                chunks.extend(page_chunks)
        full = " ".join(c.text for c in chunks)
        lang = detect_language(full) if full else Language.RU
        # model only from a real title; scans get it later from known models (Ingestor)
        in_title = _MODEL_IN_TITLE.findall(title)
        model = in_title[0] if in_title else ""
        title = title or doc_id
        record = DocRecord(
            doc_id=doc_id,
            file=path.name,
            title=title,
            model=model,
            lang=lang.value,
            pages=stats.pages,
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        meta = {"title": title, "model": model}
        final: list[Chunk] = []
        seen: set[str] = set()
        for c in chunks:
            c2 = Chunk.build(
                doc_id=doc_id,
                page=c.page,
                bbox=c.bbox,
                kind=c.kind,
                text=c.text,
                section=c.section,
                lang=c.lang if c.lang else lang,
                image_ref=c.image_ref,
                meta={**c.meta, **meta},
            )
            if c2.chunk_id not in seen:  # identical repeated text keeps its first occurrence
                seen.add(c2.chunk_id)
                final.append(c2)
        return ParsedDoc(record=record, chunks=final, stats=stats)

    # ---------- page ----------

    async def _parse_page(
        self, doc_id: str, pno: int, page: pymupdf.Page, stats: ParseStats
    ) -> tuple[list[Chunk], str]:
        h = page.rect.height
        lines = [ln for ln in self._lines(page) if ln.bbox[3] > h * 0.05 and ln.bbox[1] < h * 0.955]
        if sum(len(ln.text) for ln in lines) < 20 and page.get_images():
            stats.scanned_pages += 1
            return await self._ocr_page(doc_id, pno, page, stats), ""

        body = self._body_size(lines)
        heads = [ln for ln in lines if is_heading(ln, body)]
        title = max(heads, key=lambda ln: ln.size).text if heads and pno == 1 else ""

        out: list[Chunk] = []
        tables = self._tables(doc_id, pno, page, heads, out, stats)
        diagrams = await self._diagrams(doc_id, pno, page, lines, tables, heads, out, stats)
        busy = tables + diagrams
        free = [ln for ln in lines if not any(_inside(ln.bbox, b) for b in busy)]
        self._text_chunks(doc_id, pno, free, body, out)
        return out, title

    @staticmethod
    def _lines(page: pymupdf.Page) -> list[Line]:
        out: list[Line] = []
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                spans = [s for s in ln["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = _clean("".join(s["text"] for s in ln["spans"]))
                size = max(s["size"] for s in spans)
                bold = any(s["flags"] & 16 for s in spans)
                out.append(Line(text, _r(ln["bbox"]), size, bold))
        return out

    @staticmethod
    def _body_size(lines: list[Line]) -> float:
        weights: Counter[float] = Counter()
        for ln in lines:
            weights[round(ln.size, 1)] += len(ln.text)
        return weights.most_common(1)[0][0] if weights else 10.0

    @staticmethod
    def _section_at(heads: list[Line], y: float) -> str:
        above = [hd for hd in heads if hd.bbox[1] < y]
        return above[-1].text if above else ""

    def _tables(
        self,
        doc_id: str,
        pno: int,
        page: pymupdf.Page,
        heads: list[Line],
        out: list[Chunk],
        stats: ParseStats,
    ) -> list[BBox]:
        boxes: list[BBox] = []
        for tb in page.find_tables().tables:
            rows = tb.extract()
            if len(rows) < 2 or tb.col_count < 2:
                continue
            stats.tables += 1
            tbox = _r(tb.bbox)
            boxes.append(tbox)
            header = [_clean(c) for c in rows[0]]
            section = self._section_at(heads, tbox[1])
            for i, row in enumerate(rows[1:], start=1):
                cells = [_clean(c) for c in row]
                if not any(cells):
                    continue
                text = "; ".join(
                    f"{hd}: {c}" if hd else c for hd, c in zip(header, cells, strict=False) if c
                )
                out.append(
                    Chunk.build(
                        doc_id=doc_id,
                        page=pno,
                        bbox=_r(tb.rows[i].bbox),
                        kind=ChunkKind.TABLE,
                        text=text,
                        section=section,
                        lang=detect_language(text),
                        meta={"header": header, "cells": cells, "table_bbox": list(tbox)},
                    )
                )
        return boxes

    async def _diagrams(
        self,
        doc_id: str,
        pno: int,
        page: pymupdf.Page,
        lines: list[Line],
        tables: list[BBox],
        heads: list[Line],
        out: list[Chunk],
        stats: ParseStats,
    ) -> list[BBox]:
        pr = page.rect
        regions: list[BBox] = []
        drawings = [
            d
            for d in page.get_drawings()
            if not any(_overlap_frac(_r(d["rect"]), t) > 0.8 for t in tables)
        ]
        if len(drawings) >= 6:
            for r in page.cluster_drawings(drawings=drawings):
                box = _r(r)
                if (box[2] - box[0]) * (box[3] - box[1]) < 0.04 * pr.width * pr.height:
                    continue
                if any(_overlap_frac(box, t) > 0.5 for t in tables):
                    continue
                regions.append(box)
        # embedded raster figures (not full-page scans)
        for info in page.get_image_info():
            box = _r(info["bbox"])
            if (box[2] - box[0]) * (box[3] - box[1]) > 0.02 * pr.width * pr.height:
                regions.append(box)

        for box in regions:
            labels = [
                ln
                for ln in lines
                if _inside(ln.bbox, box)
                and ln not in heads
                and not any(_inside(ln.bbox, t) for t in tables)
            ]
            png = page.get_pixmap(clip=pymupdf.Rect(box), dpi=100).tobytes("png")
            desc = await self._vlm(png, DIAGRAM_PROMPT, stats)
            label_text = "; ".join(ln.text for ln in labels)
            text = "\n".join(
                p
                for p in (f"Описание схемы: {desc}" if desc else "", f"Обозначения: {label_text}")
                if p and not p.endswith(": ")
            )
            if not text:
                continue
            stats.diagrams += 1
            out.append(
                Chunk.build(
                    doc_id=doc_id,
                    page=pno,
                    bbox=box,
                    kind=ChunkKind.DIAGRAM,
                    text=text,
                    section=self._section_at(heads, box[1] + 1) or "",
                    lang=Language.RU,
                    image_ref=self._save_crop(doc_id, pno, png),
                    meta={
                        "lines": [[ln.text, list(ln.bbox)] for ln in labels],
                        "vlm": bool(desc),
                    },
                )
            )
        return regions

    def _text_chunks(
        self, doc_id: str, pno: int, lines: list[Line], body: float, out: list[Chunk]
    ) -> None:
        section = ""
        buf: list[Line] = []

        def flush() -> None:
            if not buf:
                return
            text = "\n".join(ln.text for ln in buf)
            out.append(
                Chunk.build(
                    doc_id=doc_id,
                    page=pno,
                    bbox=bbox_union([ln.bbox for ln in buf]),
                    kind=ChunkKind.TEXT,
                    text=text,
                    section=section,
                    lang=detect_language(text),
                    meta={"lines": [[ln.text, list(ln.bbox)] for ln in buf]},
                )
            )
            buf.clear()

        for ln in lines:
            if is_heading(ln, body):
                flush()
                section = ln.text
                continue
            if buf and sum(len(b.text) for b in buf) + len(ln.text) > MAX_CHUNK_CHARS:
                flush()
            buf.append(ln)
        flush()

    # ---------- scans ----------

    async def _ocr_page(
        self, doc_id: str, pno: int, page: pymupdf.Page, stats: ParseStats
    ) -> list[Chunk]:
        if self.ocr is None:
            log.warning("scan_without_ocr", doc_id=doc_id, page=pno)
            return []
        pix = page.get_pixmap(dpi=self.ocr_dpi)
        png = pix.tobytes("png")
        scale = page.rect.width / pix.width
        try:
            found = self.ocr.recognize(png)
        except Exception as e:  # e.g. onnxruntime OOM on a small box: skip the page, keep going
            log.error("ocr_failed", doc_id=doc_id, page=pno, error=str(e)[-200:])
            stats.ocr_failed += 1
            return []
        ocr_lines = sorted(found, key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        stats.ocr_lines += len(ocr_lines)
        out: list[Chunk] = []
        for block in _group_lines(ocr_lines):
            px = bbox_union([ln.bbox for ln in block])
            box = _r(tuple(v * scale for v in px))
            pairs = [(ln.text, _r(tuple(v * scale for v in ln.bbox))) for ln in block]
            text = "\n".join(t for t, _ in pairs)
            if self.ocr_with_vlm:
                pad = 6
                clip = pymupdf.Rect(box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
                crop = page.get_pixmap(clip=clip, dpi=self.ocr_dpi).tobytes("png")
                vtext = await self._vlm(crop, OCR_PROMPT, stats)
                vlines = [_clean(v) for v in vtext.splitlines() if _clean(v)]
                if not vlines and len(block) > 1:
                    # empty = the VLM spent its budget thinking on a dense crop; go line by line
                    vlines = await self._vlm_lines(page, pairs, stats)
                if vlines:
                    text = "\n".join(vlines)
                    pairs = (
                        [(v, b) for v, (_, b) in zip(vlines, pairs, strict=True)]
                        if len(vlines) == len(pairs)
                        else [(text, box)]
                    )
            if not text.strip():
                continue
            out.append(
                Chunk.build(
                    doc_id=doc_id,
                    page=pno,
                    bbox=box,
                    kind=ChunkKind.OCR,
                    text=text,
                    lang=detect_language(text),
                    meta={"lines": [[t, list(b)] for t, b in pairs], "scanned": True},
                )
            )
        return out


def _line_clip(box: tuple[float, ...], pad: float = 4) -> pymupdf.Rect:
    return pymupdf.Rect(box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)


def _group_lines(lines: list[OCRLine], max_lines: int = 6) -> list[list[OCRLine]]:
    """Paragraph-ish blocks: split on vertical gaps larger than ~1 line height."""
    if not lines:
        return []
    lh = statistics.median(ln.bbox[3] - ln.bbox[1] for ln in lines)
    blocks: list[list[OCRLine]] = [[lines[0]]]
    for ln in lines[1:]:
        prev = blocks[-1][-1]
        if ln.bbox[1] - prev.bbox[3] > 1.1 * lh or len(blocks[-1]) >= max_lines:
            blocks.append([ln])
        else:
            blocks[-1].append(ln)
    return blocks
