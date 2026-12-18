"""Tokenisation shared by BM25, the fake reranker, graph matching and citation refinement."""

from __future__ import annotations

import re

from techdocs.core.types import Chunk

# keeps identifiers like E-32, LF-1000, P-LF-01, KM1 intact
_TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
MODEL_RE = re.compile(r"\b([A-Z]{2})-?(\d{2,4})\b")
CODE_RE = re.compile(r"\bE-?\d{2}\b")
PART_RE = re.compile(r"\b[A-Z]{2}-\d{4}\b")
ASM_RE = re.compile(r"\b[A-Z]{2}-A\d\b")
PROC_RE = re.compile(r"\bP-[A-Z]{2}-\d{2}\b")
# schematic designators (B1, QF1, KM1); rerankers barely tell B1 from M1
DESIG_RE = re.compile(r"(?<![\w-])[A-Z]{1,3}\d{1,2}(?![\w-])")

_STOP = {
    "и", "в", "на", "с", "по", "для", "что", "как", "какой", "какая", "какие", "это", "the",
    "a", "an", "of", "on", "in", "for", "what", "which", "is", "are", "to", "and", "does",
    "қандай", "не", "және", "үшін", "мен",
}  # fmt: skip


def stem(tok: str) -> str:
    # crude prefix stemming is enough for ru/kk inflection in short technical texts
    return tok[:6] if tok.isalpha() and len(tok) > 6 else tok


def tokens(text: str) -> list[str]:
    out: list[str] = []
    for t in _TOKEN.findall(text.lower().replace("ё", "е")):
        if t in _STOP:
            continue
        out.append(stem(t))
        if "-" in t:
            out.extend(p for p in t.split("-") if len(p) > 1 and not p.isdigit())
    return out


def overlap(query: str, text: str) -> float:
    q = set(tokens(query))
    if not q:
        return 0.0
    return len(q & set(tokens(text))) / len(q)


def find_models(text: str, known: list[str]) -> list[str]:
    """Known equipment models mentioned in text, tolerant to "LF1000" / "lf-1000"."""
    flat = re.sub(r"[\s\-]", "", text.upper())
    return [m for m in known if m and re.sub(r"[\s\-]", "", m.upper()) in flat]


def index_text(c: Chunk) -> str:
    """Text that is embedded / BM25-indexed: doc title + section give the rows their context."""
    title = str(c.meta.get("title", ""))
    head = " / ".join(p for p in (title, c.section) if p)
    return f"{head}\n{c.text}" if head else c.text


def identifiers(text: str) -> set[str]:
    """Models, part numbers, error codes and procedures, dash-insensitive (E32 == E-32)."""
    found = (m.group(0) for r in (MODEL_RE, PART_RE, CODE_RE, PROC_RE) for m in r.finditer(text))
    return {f.replace("-", "") for f in found}


def designators(text: str) -> set[str]:
    return set(DESIG_RE.findall(text))
