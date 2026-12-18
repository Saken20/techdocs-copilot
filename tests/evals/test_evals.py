"""Eval metric helpers and the offline runner (fake models, temp index)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals import metrics as m
from evals import report
from evals.run import ids_in
from evals.run import main as run_main


def test_iou_and_coverage() -> None:
    assert m.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert m.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert m.coverage((0, 0, 100, 100), (10, 10, 20, 20)) == 1.0


def test_hit_rank_needs_doc_page_and_bbox() -> None:
    gold = [{"doc_id": "d", "page": 1, "bbox": [10, 10, 20, 20]}]
    miss_page = [{"doc_id": "d", "page": 2, "bbox": [0, 0, 100, 100]}]
    hit = [{"doc_id": "d", "page": 1, "bbox": [0, 0, 100, 100]}]
    assert m.first_hit_rank([miss_page, hit], gold) == 2
    assert m.first_hit_rank([miss_page], gold) is None


def test_fact_match_tolerates_inflection_and_dashes() -> None:
    assert m.fact_match("Это калибровочная ошибка датчика", ["Ошибка калибровки"]) == 1.0
    assert m.fact_match("Коды E–48 и E-57", ["E-48", "E-57"]) == 1.0
    assert m.fact_match("только E-48", ["E-48", "E-57"]) == 0.5
    assert m.fact_match("anything", []) == 1.0


def test_wer() -> None:
    assert m.wer("код ошибки E-32", "код ошибки E-32") == 0.0
    assert m.wer("a b c d", "a x c") == 0.5


def test_ids_in_normalizes_codes() -> None:
    assert ids_in("E32 и KV-2121, P-KV-04") >= {"E-32", "KV-2121", "P-KV-04"}


def test_summarize_not_found_metrics() -> None:
    base = {"rank": None, "citations": [], "latency_ms": 1.0, "fact_match": 0.0}
    rows = [
        {**base, "answerable": False, "found": False},
        {**base, "answerable": True, "found": False},
        {**base, "answerable": True, "found": True, "rank": 1, "fact_match": 1.0,
         "judge_correct": True, "judge_faithful": True, "ids_grounded": True},
    ]  # fmt: skip
    s = m.summarize(rows)
    assert s["not_found_precision"] == 0.5
    assert s["not_found_recall"] == 1.0
    assert s["hit@5"] == 0.5
    assert s["correct_judge"] == 0.5  # a refused answerable question counts as incorrect


@pytest.mark.integration
def test_offline_runner_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run_main(["--llm", "fake", "--split", "dev", "--limit", "3"]) == 0
    monkeypatch.setattr(report, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(report, "RESULTS", tmp_path / "results.md")
    monkeypatch.setattr(report, "MANUAL", tmp_path / "manual.md")
    report.write_results()
    assert "Ablation" in (tmp_path / "results.md").read_text("utf-8")


def test_fact_match_splits_ranges() -> None:
    assert m.fact_match("номера KV01696-KV02268", ["KV01696"]) == 1.0
    assert m.fact_match("деталь LF-1642", ["LF-1642-R2"]) == 0.0


def test_rescore_recomputes_from_text() -> None:
    q = m.load_questions(split="dev")[0]
    row = {"id": q["id"], "found": True, "answerable": True, "text": "", "fact_match": 1.0}
    assert m.rescore([row])[0]["fact_match"] == 0.0
