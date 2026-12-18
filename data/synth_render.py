"""Minimal reportlab layout engine that records ground-truth fact boxes while drawing.

Boxes are converted to PyMuPDF top-left coordinates and later verified against the PDF.
"""

from __future__ import annotations

import io
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAGE_W, PAGE_H = A4
MARGIN = 50.0
FONT, FONT_B = "Body", "Body-Bold"

_FONT_CANDIDATES = [
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/Library/Fonts/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf"),
]


def register_fonts() -> str:
    """Register a TTF with Cyrillic + Kazakh glyphs; TECHDOCS_FONT[_BOLD] override."""
    env = os.environ.get("TECHDOCS_FONT")
    cands = [(env, os.environ.get("TECHDOCS_FONT_BOLD", env))] if env else _FONT_CANDIDATES
    for reg, bold in cands:
        if reg and bold and Path(reg).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont(FONT, reg))
            pdfmetrics.registerFont(TTFont(FONT_B, bold))
            return reg
    raise RuntimeError("no Cyrillic TTF font found; set TECHDOCS_FONT=/path/to/font.ttf")


@dataclass
class Fact:
    fact_id: str
    doc_id: str
    page: int  # 1-based
    bbox: tuple[float, float, float, float]  # PyMuPDF top-left coords, points
    kind: str
    anchor: str  # must be found by page.get_textbox(bbox)
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = [round(v, 2) for v in self.bbox]
        return d


class Writer:
    def __init__(self, doc_id: str, title: str, *, scanned: bool = False) -> None:
        self.doc_id, self.title = doc_id, title
        self.buf = io.BytesIO()
        self.c = canvas.Canvas(self.buf, pagesize=A4, invariant=1)
        self.c.setTitle(title)
        self.c.setAuthor("TechDocs Copilot synthetic corpus (CC0)")
        self.page = 1
        self.y = PAGE_H - MARGIN
        self.facts: list[Fact] = []
        self._scanned = scanned
        self._decorate()

    # ---------------------------------------------------------------- page plumbing
    def _decorate(self) -> None:
        self.c.setFont(FONT, 7)
        self.c.setFillGray(0.45)
        self.c.drawString(MARGIN, PAGE_H - 30, f"{self.title}")
        self.c.drawRightString(PAGE_W - MARGIN, 25, f"{self.doc_id} · {self.page}")
        self.c.setFillGray(0)
        self.y = PAGE_H - MARGIN - 6

    def new_page(self) -> None:
        self.c.showPage()
        self.page += 1
        self._decorate()

    def ensure(self, h: float) -> None:
        if self.y - h < MARGIN:
            self.new_page()

    def space(self, h: float = 6) -> None:
        self.y -= h

    def fact(
        self,
        key: str,
        kind: str,
        x0: float,
        top: float,
        x1: float,
        bottom: float,
        anchor: str,
        text: str,
        **meta: Any,
    ) -> Fact:
        f = Fact(
            f"{self.doc_id}#{key}",
            self.doc_id,
            self.page,
            (x0 - 1, PAGE_H - top - 1, x1 + 1, PAGE_H - bottom + 1),
            kind,
            anchor,
            text,
            meta,
        )
        self.facts.append(f)
        return f

    # ---------------------------------------------------------------- flow content
    def _lines(self, text: str, size: float, width: float, bold: bool = False) -> list[str]:
        return list(simpleSplit(text, FONT_B if bold else FONT, size, width))

    def heading(self, text: str, size: float = 14, key: str | None = None) -> None:
        lines = self._lines(text, size, PAGE_W - 2 * MARGIN, bold=True)
        lh = size * 1.3
        self.ensure(len(lines) * lh + 24)
        self.space(size * 0.4)
        top = self.y
        self.c.setFont(FONT_B, size)
        for ln in lines:
            self.c.drawString(MARGIN, self.y - size, ln)
            self.y -= lh
        if key:
            self.fact(key, "heading", MARGIN, top, PAGE_W - MARGIN, self.y, text[:20], text)
        self.space(4)

    def para(
        self,
        text: str,
        size: float = 10,
        key: str | None = None,
        anchor: str | None = None,
        kind: str = "text",
        indent: float = 0,
        bold: bool = False,
        **meta: Any,
    ) -> None:
        x0 = MARGIN + indent
        lines = self._lines(text, size, PAGE_W - MARGIN - x0, bold)
        lh = size * 1.35
        self.ensure(len(lines) * lh)
        top = self.y
        self.c.setFont(FONT_B if bold else FONT, size)
        for ln in lines:
            self.c.drawString(x0, self.y - size, ln)
            self.y -= lh
        if key:
            self.fact(
                key, kind, x0, top, PAGE_W - MARGIN, self.y, anchor or text[:12], text, **meta
            )
        self.space(3)

    def table(
        self,
        headers: list[str],
        rows: list[list[str]],
        widths: list[float],
        keys: list[str | None] | None = None,
        anchors: list[str] | None = None,
        size: float = 8.5,
        kind: str = "table_row",
        metas: list[dict[str, Any]] | None = None,
    ) -> None:
        total = sum(widths)
        scale = (PAGE_W - 2 * MARGIN) / total
        ws = [w * scale for w in widths]
        lh = size * 1.3

        def row_h(cells: list[str], bold: bool) -> tuple[float, list[list[str]]]:
            wrapped = [
                self._lines(c, size, w - 6, bold) or [""] for c, w in zip(cells, ws, strict=True)
            ]
            return max(len(w) for w in wrapped) * lh + 5, wrapped

        def draw_row(cells: list[str], bold: bool) -> tuple[float, float]:
            h, wrapped = row_h(cells, bold)
            top = self.y
            if bold:
                self.c.setFillGray(0.88)
                self.c.rect(MARGIN, top - h, sum(ws), h, stroke=0, fill=1)
                self.c.setFillGray(0)
            self.c.setFont(FONT_B if bold else FONT, size)
            x = MARGIN
            for w, lines in zip(ws, wrapped, strict=True):
                for i, ln in enumerate(lines):
                    self.c.drawString(x + 3, top - 2 - size - i * lh, ln)
                self.c.rect(x, top - h, w, h, stroke=1, fill=0)
                x += w
            self.y -= h
            return top, self.y

        self.c.setLineWidth(0.5)
        self.ensure(row_h(headers, True)[0] + row_h(rows[0], False)[0])
        draw_row(headers, True)
        for i, cells in enumerate(rows):
            h, _ = row_h(cells, False)
            if self.y - h < MARGIN:
                self.new_page()
                draw_row(headers, True)
            top, bottom = draw_row(cells, False)
            if keys and keys[i]:
                anchor = anchors[i] if anchors else cells[0]
                self.fact(
                    str(keys[i]),
                    kind,
                    MARGIN,
                    top,
                    MARGIN + sum(ws),
                    bottom,
                    anchor,
                    " | ".join(cells),
                    **(metas[i] if metas else {}),
                )
        self.space(8)

    def save(self) -> bytes:
        self.c.showPage()
        self.c.save()
        return self.buf.getvalue()
