"""End-to-end with offline fakes: ingest real PDFs -> graph -> pipelines -> answers -> API/voice."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from techdocs.api.app import create_app
from techdocs.app import Container
from techdocs.core.config import DATA_DIR, PIPELINES, Settings
from techdocs.core.protocols import OCRLine
from techdocs.core.types import ChunkKind, Language
from techdocs.ingest.ocr import FakeOCR
from techdocs.llm.fake import FakeLLM, FakeRule
from techdocs.voice.engines import silent_wav

DOCS = [
    "lf1000-errors",
    "lf1000-procedures",
    "lf1000-manual",
    "lf1000-parts",
    "lf1000-sch-electrical",
    "lf1000-sch-assembly",
    "lf1000-bulletin",
    "es30-errors",
]

CHECKLIST = {
    "title": "P-LF-02. Проверка узла «Лебёдка»",
    "steps": [
        {"n": 1, "action": "Отключите питание вводным автоматом QF1", "caution": "Опасно"},
        {"n": 2, "action": "Проверьте электродвигатель лебёдки (LF-5179)"},
    ],
    "tools": ["Мегаомметр"],
    "citations": [1],
}


def _llm() -> FakeLLM:
    return FakeLLM(
        rules=[
            FakeRule(r"Вопрос:.*телефон", "NOT_FOUND", tag="answer"),
            FakeRule(r"Вопрос:.*E-32", "E-32: «Нет сигнала: двигатель лебёдки» [1].", tag="answer"),
        ],
        structured_defaults={
            "ProcedureChecklist": CHECKLIST,
            "ToolPlan": {"tools": ["table", "graph"], "query": "E-32 LF-1000"},
            "Reformulation": {"query": "код ошибки E-32"},
            "Triples": {"triples": [
                {"head": "LF-A2", "head_type": "assembly", "relation": "HAS_PART",
                 "tail": "LF-5179", "tail_type": "part"},
                {"head": "LF-A9", "head_type": "assembly", "relation": "HAS_PART",
                 "tail": "LF-0000", "tail_type": "part"},
            ]},
        },
        default="Ответ по документации [1].",
    )  # fmt: skip


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Container:
    tmp = tmp_path_factory.mktemp("td")
    docs = tmp / "docs"
    docs.mkdir()
    for d in DOCS:
        shutil.copy(DATA_DIR / "docs" / f"{d}.pdf", docs / f"{d}.pdf")
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        model_provider="fake",
        llm_base_url="http://localhost:9/v1",
        qdrant_url=None,
        qdrant_path=":memory:",
        database_url="sqlite://",
        var_dir=tmp / "var",
        docs_dir=docs,
        graph_llm_extract=True,
    )
    c = Container(s)
    c.__dict__["llm"] = _llm()
    # scan page: two detected lines (pixel boxes at 200 dpi); FakeVLM reads them
    c.__dict__["ocr"] = FakeOCR(
        [OCRLine(text="SB-LF-39", bbox=(130, 60, 440, 95), confidence=0.9),
         OCRLine(text="LF01160-LF01952", bbox=(130, 100, 900, 135), confidence=0.9)]
    )  # fmt: skip
    ing = c.ingestor(graph_llm=False)
    ing.llm = c.llm  # exercise the LLM extraction path with the fake
    c.__dict__["_report"] = asyncio.run(ing.ingest_dir(docs))
    return c


def test_ingest_counts_and_kinds(env: Container) -> None:
    rep = env.__dict__["_report"]
    assert rep.totals()["new"] == len(DOCS)
    kinds = {c.kind for c in env.retriever.chunks.values()}
    assert {ChunkKind.TABLE, ChunkKind.TEXT, ChunkKind.DIAGRAM, ChunkKind.OCR} <= kinds
    assert rep.stats.scanned_pages == 1 and rep.stats.diagrams >= 2
    assert env.vectors.count() == env.store.count_chunks()
    rows = [c for c in env.retriever.chunks.values() if "E-32" in c.text and c.kind == "table"]
    assert rows and rows[0].page == 1 and rows[0].meta["model"] == "LF-1000"
    # table-row bbox matches the generator's ground-truth fact box
    gt = (49.0, 186.45, 546.28, 215.55)
    assert all(abs(a - b) < 3 for a, b in zip(rows[0].bbox, gt, strict=True))


def test_scan_without_model_in_text_gets_model_from_file_name(env: Container) -> None:
    scans = [c for c in env.retriever.chunks.values() if c.kind == ChunkKind.OCR]
    assert scans and all(c.meta["model"] == "LF-1000" for c in scans)


def test_graph_rules_and_llm_validation(env: Container) -> None:
    st = env.store.graph_stats()
    assert st["entities_error_code"] >= 16 and st["relations"] > 50
    rels = env.store.relations(["error_code:LF-1000/E-32"])
    assert {r.rel for r in rels} >= {"IN_ASSEMBLY", "AFFECTS", "FIXED_BY"}
    llm_rels = [r for r in env.store.relations() if r.method == "llm"]
    assert all("LF-A9" not in r.src for r in llm_rels)  # hallucinated ids are dropped


@pytest.mark.parametrize("pipeline", PIPELINES)
async def test_pipelines_find_error_row(env: Container, pipeline: str) -> None:
    r = await env.retriever.retrieve("Что означает код ошибки E-32 на LF-1000?", pipeline)  # type: ignore[arg-type]
    texts = [x.chunk.text for x in r.chunks]
    assert any("E-32" in t for t in texts), (pipeline, texts)
    assert all(x.chunk.meta.get("model") in ("LF-1000", "") for x in r.chunks)


async def test_graph_assembly_codes(env: Container) -> None:
    g = await env.graph.search("Какие коды ошибок связаны с узлом LF-A2?", ["LF-1000"])
    assert {"E-32", "E-48"} <= {f.split()[0] for f in g.facts}


async def test_answer_with_citation_and_checklist(env: Container) -> None:
    a = await env.answers.answer("Что означает код ошибки E-32 на LF-1000?")
    assert a.found and a.citations and a.citations[0].page == 1
    assert "E-32" in a.text
    b = await env.answers.answer("Как устранить ошибку E-32 на LF-1000? Нужен чек-лист.")
    assert b.checklist is not None and len(b.checklist.steps) == 2
    assert b.citations


async def test_not_found_ru_kk_en(env: Container) -> None:
    a = await env.answers.answer("Какой телефон горячей линии сервисной службы LF-1000?")
    assert not a.found and a.text.startswith("В документации")
    k = await env.answers.answer(
        "ES-90 моделінің жүк көтергіштігі қандай?", pipeline="hybrid_rerank"
    )
    assert k.lang == Language.KK
    e = await env.answers.answer("zzz qqq www?", pipeline="hybrid_rerank")
    assert not e.found and e.text.startswith("Not found")


async def test_agentic_trace(env: Container) -> None:
    a = await env.answers.answer("Что означает код ошибки E-32 на LF-1000?", pipeline="agentic")
    steps = [t["step"] for t in a.trace]
    assert "plan" in steps and "search" in steps


async def test_incremental_reindex(env: Container, tmp_path: Path) -> None:
    ing = env.ingestor(graph_llm=False)
    docs = Path(env.settings.docs_dir)
    same, _ = await ing.ingest_file(docs / "lf1000-errors.pdf")
    assert same.status == "unchanged"
    rep, _ = await ing.ingest_file(DATA_DIR / "docs_v2" / "lf1000-errors.pdf", "lf1000-errors")
    assert rep.status == "updated" and rep.added >= 1 and rep.kept > rep.added
    env.refresh()
    assert any("E-61" in c.text for c in env.retriever.chunks.values())
    back, _ = await ing.ingest_file(docs / "lf1000-errors.pdf")
    assert back.removed >= 1
    env.refresh()


def test_api(env: Container) -> None:
    client = TestClient(create_app(env))
    assert client.get("/health").json()["status"] == "ok"
    assert "TechDocs" in client.get("/").text
    assert len(client.get("/api/docs").json()) == len(DOCS)
    pdf = client.get("/api/docs/lf1000-errors/pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert client.get("/api/docs/..%2F..%2Fpyproject/pdf").status_code in (400, 404)
    assert client.get("/api/docs/nope/pdf").status_code == 404
    assert client.get("/api/docs/lf1000-errors/pages/1.png").content[:4] == b"\x89PNG"
    assert client.get("/api/docs/lf1000-errors/pages/9.png").status_code == 404
    r = client.post("/api/ask", json={"question": "Что означает код ошибки E-32 на LF-1000?"})
    body = r.json()
    assert r.status_code == 200 and body["found"] and body["citations"][0]["bbox"]
    html = client.post("/ui/ask", data={"question": "Что означает E-32 на LF-1000?"}).text
    assert 'class="cite"' in html and "data-bbox" in html
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422


def test_voice_api(env: Container) -> None:
    client = TestClient(create_app(env))
    audio = silent_wav(0.3) + "TRANSCRIPT:Что означает код ошибки E-32 на LF-1000?".encode()
    r = client.post("/api/voice", files={"audio": ("q.wav", audio, "audio/wav")})
    j = r.json()
    assert r.status_code == 200 and "E-32" in j["transcript"]
    assert j["audio_wav_b64"] and j["timings_ms"]["round_trip"] >= j["timings_ms"]["rag"]
    assert "[" not in j["answer"]["text"]  # spoken answers carry no citation markers
    big = b"0" * (env.settings.voice_max_bytes + 1)
    assert client.post("/api/voice", files={"audio": ("a.wav", big)}).status_code == 413


async def test_designator_match_beats_graph_neighbour(env: Container) -> None:
    q = "Что обозначено как B1 на схеме «Схема электрическая принципиальная» LF-1000?"
    r = await env.retriever.retrieve(q, "hybrid_rerank_graph")
    rows = [x.chunk.text for x in r.chunks if x.chunk.section != "graph"]
    assert "B1" in rows[0] and "Датчик закрытия дверей" in rows[0]


async def test_paraphrased_refusal_and_language_retry(env: Container) -> None:
    llm = env.llm
    assert isinstance(llm, FakeLLM)
    llm.push("Контекст не содержит информации об этом [1].")
    a = await env.answers.answer(
        "Что означает код ошибки E-48 на LF-1000?", pipeline="hybrid_rerank"
    )
    assert not a.found and a.trace[-1]["reason"] == "llm_not_found"
    llm.push("E-32 қатесі: шығыр қозғалтқышының сигналы жоқ [1].")
    llm.push("E-32: нет сигнала двигателя лебёдки [1].")
    b = await env.answers.answer(
        "Что означает код ошибки E-32 на LF-1000?", pipeline="hybrid_rerank"
    )
    assert b.found and b.lang == Language.RU and "нет сигнала" in b.text


async def test_unknown_model_is_not_found(env: Container) -> None:
    assert env.retriever.unknown_ids("Что означает E-32 на LF-1000?") == []
    assert env.retriever.unknown_ids("Грузоподъёмность LF-9000?") == ["LF9000"]
    ans = await env.answers.answer("Какая грузоподъёмность у модели LF-9000?")
    assert not ans.found and "unknown_ids" in ans.trace[-1]["reason"]
