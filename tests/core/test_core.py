from __future__ import annotations

import io
import json

import pytest

from techdocs.core.config import PIPELINES, Settings
from techdocs.core.lang import detect_language
from techdocs.core.logging import configure_logging, get_logger
from techdocs.core.types import (
    Chunk,
    ChunkKind,
    Language,
    ProcedureChecklist,
    bbox_iou,
    bbox_union,
    content_hash,
)


def test_content_hash_stable_and_separator_safe() -> None:
    assert content_hash("a", "b") == content_hash("a", "b")
    assert content_hash("ab", "") != content_hash("a", "b")


def test_chunk_id_depends_on_content_not_position() -> None:
    a = Chunk.build(doc_id="d", page=1, bbox=(0, 0, 1, 1), kind=ChunkKind.TEXT, text="x")
    b = Chunk.build(doc_id="d", page=2, bbox=(5, 5, 9, 9), kind=ChunkKind.TEXT, text="x")
    c = Chunk.build(doc_id="d", page=1, bbox=(0, 0, 1, 1), kind=ChunkKind.TEXT, text="y")
    assert a.chunk_id == b.chunk_id != c.chunk_id
    assert a.chunk_id.startswith("d:")


def test_bbox_helpers() -> None:
    assert bbox_union([(0, 0, 1, 1), (2, 3, 4, 5)]) == (0, 0, 4, 5)
    assert bbox_iou((0, 0, 2, 2), (0, 0, 2, 2)) == 1.0
    assert bbox_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert bbox_iou((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Что означает код ошибки E-32?", Language.RU),
        ("E-32 қатесі нені білдіреді?", Language.KK),
        ("What does error E-32 mean?", Language.EN),
        ("LF-1000 үшін", Language.KK),
        ("12345", Language.RU),
    ],
)
def test_detect_language(text: str, lang: Language) -> None:
    assert detect_language(text) == lang


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PIPELINE", "bm25")
    monkeypatch.setenv("VLM_BASE_URL", "http://vlm:8000/v1")
    s = Settings()
    assert s.pipeline == "bm25"
    assert s.effective_vlm_base_url == "http://vlm:8000/v1"
    assert s.effective_embed_base_url == s.llm_base_url
    assert "agentic" in PIPELINES


def test_checklist_schema_requires_steps() -> None:
    with pytest.raises(ValueError):
        ProcedureChecklist(title="x", steps=[])
    schema = ProcedureChecklist.model_json_schema()
    assert "steps" in schema["required"]


def test_json_logging() -> None:
    buf = io.StringIO()
    configure_logging("INFO", json=True, stream=buf)
    get_logger("t").info("hello", code="E-32", lang="kk")
    rec = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert rec["event"] == "hello" and rec["code"] == "E-32" and rec["level"] == "info"
