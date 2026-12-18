from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest

from techdocs.answer.service import format_context, refine_bbox, wants_checklist
from techdocs.core.config import Settings
from techdocs.core.protocols import OCRLine
from techdocs.core.telemetry import set_attrs, setup_tracing, span
from techdocs.core.types import Chunk, ChunkKind, Language, RetrievedChunk
from techdocs.graph.extract import code_key, extract_rules
from techdocs.index.rerank import FakeReranker, local_model_path
from techdocs.index.search import BM25Index, rrf
from techdocs.index.text import find_models, index_text, tokens
from techdocs.ingest.ocr import FakeOCR
from techdocs.ingest.pdf import VLMCache, _group_lines
from techdocs.voice.engines import FakeASR, FakeTTS, wav_duration


def _row(cells: list[str], header: list[str], doc: str = "lf1000-errors") -> Chunk:
    return Chunk.build(
        doc_id=doc,
        page=1,
        bbox=(0, 0, 10, 10),
        kind=ChunkKind.TABLE,
        text="; ".join(cells),
        meta={"cells": cells, "header": header, "model": "LF-1000", "title": "T"},
    )


def test_tokens_keep_identifiers_and_stem() -> None:
    t = tokens("Ошибка E-32 на LF-1000: электродвигатель")
    assert "e-32" in t and "lf-1000" in t and "lf" in t
    assert "электр" in t  # 6-char prefix stem
    assert find_models("лифт lf1000 и ES 30", ["LF-1000", "ES-30", "KV-220"]) == [
        "LF-1000",
        "ES-30",
    ]


def test_rrf_and_bm25() -> None:
    fused = rrf([[("a", 3.0), ("b", 2.0)], [("b", 0.9), ("c", 0.5)]], k=60)
    assert fused[0][0] == "b"
    c1 = _row(["E-32", "Нет сигнала"], ["Код", "Описание"])
    c2 = _row(["E-48", "Износ"], ["Код", "Описание"])
    bm = BM25Index([c1, c2])
    assert bm.search("E-32", 5)[0][0] == c1.chunk_id
    assert bm.search("E-32", 5, allowed={c2.chunk_id}) == []
    assert BM25Index().search("x", 3) == []
    assert index_text(c1).startswith("T\n")


def test_graph_rules_from_rows() -> None:
    hdr = ["Код", "Описание", "Узел", "Деталь", "Процедура"]
    err = _row(["E-32", "Нет сигнала", "LF-A2 Лебёдка", "Двигатель, LF-5179", "P-LF-02"], hdr)
    part = _row(
        ["LF-5179", "Электродвигатель лебёдки", "LF-A2 Лебёдка", "1"],
        ["PN", "Name", "Asm", "Qty"],
        "lf1000-parts",
    )
    legend = _row(
        ["M1", "Двигатель", "KM1 → X1", "LF-5179"],
        ["Обозн.", "Наим.", "Подкл.", "Кат."],
        "lf1000-sch-electrical",
    )
    ents, rels = extract_rules([err, part, legend])
    names: dict[tuple[str, str], str] = {}
    for t, k, n, _ in ents:  # the store keeps the longest name; mirror that here
        names[(t, k)] = max(names.get((t, k), ""), n, key=len)
    assert names[("assembly", "LF-A2")] == "Лебёдка"
    assert names[("part", "LF-5179")] == "Электродвигатель лебёдки"
    triples = {(r.src, r.rel, r.dst) for r in rels}
    assert ("error_code:LF-1000/E-32", "FIXED_BY", "procedure:P-LF-02") in triples
    assert ("assembly:LF-A2", "HAS_PART", "part:LF-5179") in triples
    assert ("part:LF-5179", "SHOWN_ON", "schematic:lf1000-sch-electrical") in triples
    assert code_key("LF-1000", "E32") == "LF-1000/E-32"


def test_graph_rules_from_text() -> None:
    proc = Chunk.build(doc_id="d", page=1, bbox=(0, 0, 1, 1), kind=ChunkKind.TEXT,
                       text="1. Осмотрите деталь (LF-7312).", section="P-LF-01. Проверка",
                       meta={"model": "LF-1000"})  # fmt: skip
    man = Chunk.build(doc_id="d", page=1, bbox=(0, 0, 1, 1), kind=ChunkKind.TEXT,
                      text="LF-A1 — узел «Привод дверей»: Двигатель (LF-7312).\n"
                      "LF-A2 — узел Лебёдка: (LF-5179)",
                      meta={"model": "LF-1000"})  # fmt: skip
    _, rels = extract_rules([proc, man])
    triples = {(r.src, r.rel, r.dst) for r in rels}
    assert ("procedure:P-LF-01", "INVOLVES", "part:LF-7312") in triples
    assert ("assembly:LF-A2", "HAS_PART", "part:LF-5179") in triples
    assert ("assembly:LF-A1", "HAS_PART", "part:LF-5179") not in triples


def test_answer_helpers() -> None:
    assert wants_checklist("Как устранить ошибку E-59? Нужен чек-лист.")
    assert wants_checklist("How do I fix error E-46 on the ES-30?")
    assert not wants_checklist("Что означает E-32?")
    c = Chunk.build(doc_id="d", page=2, bbox=(0, 0, 100, 100), kind=ChunkKind.TEXT,
                    text="a\nb", section="S",
                    meta={"lines": [["ТО-1 каждые 45 дней", [0, 10, 50, 20]],
                                    ["Гарантия 36 месяцев", [0, 30, 50, 40]]]})  # fmt: skip
    r = RetrievedChunk(chunk=c, score=1.0)
    assert refine_bbox(r, "гарантия месяцев") == (0, 30, 50, 40)
    assert refine_bbox(r, "zzz") == c.bbox
    assert "[1] d, стр. 2 — S" in format_context([r])


def test_fakes_and_helpers(tmp_path: Path) -> None:
    assert FakeReranker().score("e-32 lf-1000", ["код E-32", "другое"])[0] > 0
    wav = FakeTTS().synthesize("привет", Language.RU)
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getframerate() == 16000
    assert wav_duration(wav) > 0 and wav_duration(b"junk") == 0.0
    tr = FakeASR().transcribe(wav + "TRANSCRIPT:LF-1000 E-32 қатесі нені білдіреді?".encode())
    assert tr.lang == Language.KK
    ocr = FakeOCR([OCRLine(text="a", bbox=(0, 0, 10, 10), confidence=1.0)])
    assert len(ocr.recognize(b"")) == 1
    lines = [OCRLine(text=str(i), bbox=(0, y, 10, y + 10), confidence=1) for i, y in
             enumerate([0, 12, 24, 80, 92])]  # fmt: skip
    assert [len(b) for b in _group_lines(lines)] == [3, 2]
    cache = VLMCache(tmp_path / "c.json")
    cache.data[VLMCache.key(b"x", "m", "p")] = "desc"
    cache.save()
    assert VLMCache(tmp_path / "c.json").data
    s = Settings(_env_file=None, models_dir=tmp_path)  # type: ignore[call-arg]
    assert local_model_path(s, "BAAI/bge-reranker-v2-m3") == "BAAI/bge-reranker-v2-m3"
    (tmp_path / "bge-reranker-v2-m3").mkdir()
    assert local_model_path(s, "BAAI/bge-reranker-v2-m3").endswith("bge-reranker-v2-m3")


def test_telemetry_noop() -> None:
    with span("x", a=1, b=None, c=[1]) as sp:
        set_attrs(sp, d="e")
    assert setup_tracing(Settings(_env_file=None, otel_enabled=False)) is False  # type: ignore[call-arg]


@pytest.mark.integration
def test_offline_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from techdocs.demo import main

    assert main(["--offline", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "incremental reindex" in out and "voice round-trip (kk)" in out
    assert (tmp_path / "answer_ru.wav").exists()


def test_ru_context_drops_kk_and_designators() -> None:
    from techdocs.answer.service import context_for
    from techdocs.core.types import Chunk, ChunkKind, Language, RetrievedChunk
    from techdocs.index.text import designators

    def rc(lang: Language, text: str) -> RetrievedChunk:
        ch = Chunk.build(
            doc_id="d", page=1, bbox=(0, 0, 1, 1), kind=ChunkKind.TEXT, text=text, lang=lang
        )
        return RetrievedChunk(chunk=ch, score=1.0, source="t")

    mixed = [rc(Language.KK, "a"), rc(Language.RU, "b"), rc(Language.EN, "c")]
    assert [c.chunk.text for c in context_for(mixed, Language.RU)] == ["b", "c"]
    assert context_for(mixed, Language.KK) == mixed
    # too few ru/en fragments: kk stays, but question-language fragments go first
    assert [c.chunk.text for c in context_for(mixed[:2], Language.RU)] == ["b", "a"]
    assert [c.chunk.text for c in context_for(mixed, Language.EN)] == ["c", "a", "b"]
    assert designators("B1 на LF-1000, узел LF-A1, X1:7, E-32") == {"B1", "X1"}


def test_decode_audio_wav_and_garbage() -> None:
    pytest.importorskip("soundfile")
    pytest.importorskip("av")
    from techdocs.core.errors import AudioDecodeError
    from techdocs.voice.engines import decode_16k_mono, silent_wav

    pcm = decode_16k_mono(silent_wav(0.5, rate=22050))
    assert pcm.dtype.name == "float32" and abs(len(pcm) - 8000) <= 1
    with pytest.raises(AudioDecodeError):
        decode_16k_mono(b"\x00" * 4096)
