"""Checks the committed synthetic corpus against the task's dataset requirements."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from techdocs.core.config import DATA_DIR

sys.path.insert(0, str(DATA_DIR))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@pytest.fixture(scope="module")
def corpus() -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((DATA_DIR / "corpus.json").read_text("utf-8"))
    return data


@pytest.fixture(scope="module")
def questions() -> list[dict[str, Any]]:
    lines = (DATA_DIR / "questions.jsonl").read_text("utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def test_corpus_requirements(corpus: list[dict[str, Any]]) -> None:
    assert len(corpus) >= 30
    assert sum(d["scanned"] for d in corpus) >= 5
    assert sum(d["has_schematic"] for d in corpus) >= 10
    assert len({d["model"] for d in corpus}) == 4
    langs = Counter(d["lang"] for d in corpus)
    assert langs["ru"] > langs["kk"] > 0 and langs["en"] > 0
    for d in corpus:
        assert (DATA_DIR / "docs" / d["file"]).exists()


def test_fact_boxes_match_pdf_text(corpus: list[dict[str, Any]]) -> None:
    for d in corpus:
        gt = json.loads((DATA_DIR / "docs" / f"{d['doc_id']}.gt.json").read_text("utf-8"))
        with pymupdf.open(DATA_DIR / "docs" / d["file"]) as pdf:
            assert pdf.page_count == d["pages"]
            for f in gt["facts"]:
                page = pdf[f["page"] - 1]
                x0, y0, x1, y1 = f["bbox"]
                assert 0 <= x0 < x1 <= page.rect.width and 0 <= y0 < y1 <= page.rect.height
                if d["scanned"]:
                    assert not page.get_text().strip()
                else:
                    assert _norm(f["anchor"]) in _norm(page.get_textbox(pymupdf.Rect(f["bbox"])))


def test_questions_requirements(questions: list[dict[str, Any]]) -> None:
    ans = [q for q in questions if q["answerable"]]
    assert len(ans) >= 180 and len(questions) - len(ans) >= 30
    assert {q["category"] for q in ans} == {
        "text",
        "table",
        "diagram",
        "scan",
        "procedure",
        "graph",
    }
    assert {q["lang"] for q in questions} == {"ru", "kk", "en"}
    assert sum(q["manual_review"] for q in questions) == 30
    assert all(q["split"] == "test" for q in questions if q["manual_review"])
    assert len({q["id"] for q in questions}) == len(questions)
    assert len({q["question"] for q in questions}) == len(questions)
    for q in ans:
        assert q["gold"], q["id"]


def test_split_by_template_without_fact_leakage(questions: list[dict[str, Any]]) -> None:
    tpl_split: dict[str, str] = {}
    for q in questions:
        assert tpl_split.setdefault(q["template"], q["split"]) == q["split"]
    for split in ("dev", "test"):
        cats = {q["category"] for q in questions if q["split"] == split}
        assert len(cats) == 7
    seen: dict[tuple[str, str], str] = {}
    for q in questions:
        if q["answerable"]:
            key = (q["intent"], q["gold"][0]["fact_id"])
            assert seen.setdefault(key, q["split"]) == q["split"], key


def test_gold_points_to_known_facts(questions: list[dict[str, Any]]) -> None:
    facts: dict[str, dict[str, Any]] = {}
    for p in (DATA_DIR / "docs").glob("*.gt.json"):
        facts.update({f["fact_id"]: f for f in json.loads(p.read_text("utf-8"))["facts"]})
    for q in questions:
        for g in q["gold"]:
            f = facts[g["fact_id"]]
            assert (f["doc_id"], f["page"]) == (g["doc_id"], g["page"])
            assert g["bbox"] == f["bbox"]


def test_v2_revision() -> None:
    changes = json.loads((DATA_DIR / "docs_v2" / "CHANGES.json").read_text("utf-8"))
    assert changes["changed"] and changes["added"] and not changes["removed"]
    v1 = pymupdf.open(DATA_DIR / "docs" / "lf1000-errors.pdf")
    v2 = pymupdf.open(DATA_DIR / "docs_v2" / "lf1000-errors.pdf")
    assert v1[1].get_text() == v2[1].get_text()
    assert v1[0].get_text() != v2[0].get_text()


@pytest.mark.integration
def test_generator_reproduces_questions(tmp_path: Path) -> None:
    import generate

    assert generate.main(["--out", str(tmp_path)]) == 0
    new = (tmp_path / "questions.jsonl").read_text("utf-8").splitlines()
    old = (DATA_DIR / "questions.jsonl").read_text("utf-8").splitlines()
    strip = [lambda s: re.sub(r'"bbox": \[[^\]]*\]', "", s)][0]
    assert [strip(x) for x in new] == [strip(x) for x in old]
