"""Pure metric helpers (no models): retrieval hits, citations, fact match, WER, aggregates."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from techdocs.core.config import DATA_DIR

QUESTIONS = DATA_DIR / "questions.jsonl"
Box = Sequence[float]
Loc = dict[str, Any]  # {"doc_id", "page", "bbox"}

# a retrieved chunk "hits" a gold fact if it covers at least this share of the fact's bbox
COVER_MIN = 0.5


def load_questions(
    path: Path = QUESTIONS, split: str | None = None, ids: Iterable[str] | None = None
) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    if split and split != "all":
        rows = [r for r in rows if r["split"] == split]
    if ids is not None:
        keep = set(ids)
        rows = [r for r in rows if r["id"] in keep]
    return rows


def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a: Box, b: Box) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a: Box, b: Box) -> float:
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u > 0 else 0.0


def coverage(chunk: Box, gold: Box) -> float:
    g = _area(gold)
    return _inter(chunk, gold) / g if g > 0 else 0.0


def loc_hits(loc: Loc, gold: Sequence[Loc]) -> bool:
    return any(
        loc["doc_id"] == g["doc_id"]
        and loc["page"] == g["page"]
        and coverage(loc["bbox"], g["bbox"]) >= COVER_MIN
        for g in gold
    )


def first_hit_rank(ranked: Sequence[Sequence[Loc]], gold: Sequence[Loc], k: int = 5) -> int | None:
    """``ranked[i]`` = locations behind result i (a graph summary expands to its provenance)."""
    for i, locs in enumerate(ranked[:k], start=1):
        if any(loc_hits(loc, gold) for loc in locs):
            return i
    return None


def page_ok(cite: Loc, gold: Sequence[Loc]) -> bool:
    return any(cite["doc_id"] == g["doc_id"] and cite["page"] == g["page"] for g in gold)


def best_iou(cites: Sequence[Loc], gold: Sequence[Loc]) -> float:
    return max(
        (
            iou(c["bbox"], g["bbox"])
            for c in cites
            for g in gold
            if c["doc_id"] == g["doc_id"] and c["page"] == g["page"]
        ),
        default=0.0,
    )


_NORM = str.maketrans({"–": "-", "—": "-", "‑": "-", "ё": "е", "Ё": "Е", " ": " "})


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_NORM)).strip().lower()


_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)


def words(text: str) -> list[str]:
    return _WORD.findall(norm(text))


def _stems(text: str) -> set[str]:
    # 5-char prefixes absorb ru/kk inflection ("ошибка калибровки" ~ "калибровочная ошибка")
    out = {w[:5] if w.isalpha() else w for w in words(text)}
    # ranges and suffixes ("KV01696-KV02268", "2025-де") also count by their parts
    return out | {p[:5] if p.isalpha() else p for w in out if "-" in w for p in w.split("-")}


def fact_match(answer: str, must: Sequence[str]) -> float:
    """Share of required facts (codes, part numbers, key phrases) whose stems all occur."""
    if not must:
        return 1.0
    a = _stems(answer)
    return sum(_stems(m) <= a for m in must) / len(must)


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)


def rescore(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recompute fact match with the current definition (records keep the raw answer text)."""
    must = {q["id"]: q["must_include"] for q in load_questions()}
    out = []
    for r in rows:
        if "found" in r:
            ok = r["found"] and r["answerable"]
            r = {**r, "fact_match": fact_match(r["text"], must[r["id"]]) if ok else 0.0}
        out.append(r)
    return out


def mean(xs: Iterable[float]) -> float | None:
    v = list(xs)
    return sum(v) / len(v) if v else None


def pct(xs: Iterable[float], q: float) -> float | None:
    v = sorted(xs)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-question records produced by ``evals.run``."""
    ans = [r for r in rows if r["answerable"]]
    out: dict[str, Any] = {
        "n": len(rows),
        "n_answerable": len(ans),
        "hit@5": mean(1.0 if r["rank"] else 0.0 for r in ans),
        "mrr@5": mean(1.0 / r["rank"] if r["rank"] else 0.0 for r in ans),
    }
    with_answers = [r for r in rows if "found" in r]
    if not with_answers:
        return out
    ans = [r for r in with_answers if r["answerable"]]
    found_ans = [r for r in ans if r["found"]]
    refused = [r for r in with_answers if not r["found"]]
    unans = [r for r in with_answers if not r["answerable"]]
    judged = [r for r in ans if r.get("judge_correct") is not None]
    faith = [r for r in with_answers if r["found"] and r.get("judge_faithful") is not None]
    cited = [r for r in found_ans if r["citations"]]
    agree = [r for r in judged if r["judge_correct"] == (r["fact_match"] == 1.0)]
    out.update(
        {
            "n_answered": len(with_answers),
            "correct_judge": mean(1.0 if r.get("judge_correct") else 0.0 for r in ans),
            "fact_match": mean(r["fact_match"] for r in ans),
            "fact_match_full": mean(1.0 if r["fact_match"] == 1.0 else 0.0 for r in ans),
            "judge_fact_agreement": len(agree) / len(judged) if judged else None,
            "faithful_judge": mean(1.0 if r["judge_faithful"] else 0.0 for r in faith),
            "ids_grounded": mean(1.0 if r["ids_grounded"] else 0.0 for r in found_ans),
            "citation_page_acc": mean(1.0 if r["cite_page_ok"] else 0.0 for r in cited),
            "citation_all_pages_ok": mean(r["cite_page_share"] for r in cited),
            "citation_bbox_iou": mean(r["cite_iou"] for r in cited),
            "not_found_precision": mean(0.0 if r["answerable"] else 1.0 for r in refused),
            "not_found_recall": mean(0.0 if r["found"] else 1.0 for r in unans),
            "false_refusal_rate": mean(0.0 if r["found"] else 1.0 for r in ans),
            "latency_p50_ms": pct((r["latency_ms"] for r in with_answers), 0.5),
            "latency_p95_ms": pct((r["latency_ms"] for r in with_answers), 0.95),
        }
    )
    return out


def slice_by(rows: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r[key]), []).append(r)
    return {k: summarize(v) for k, v in sorted(groups.items())}
