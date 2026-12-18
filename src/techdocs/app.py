"""Composition root: builds every component from Settings (fakes when MODEL_PROVIDER=fake)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from techdocs.answer.service import AnswerService
from techdocs.core.config import Settings, get_settings
from techdocs.core.protocols import ASR, LLM, TTS, VLM, Embedder, OCREngine, Reranker
from techdocs.graph.query import GraphRetriever
from techdocs.index.rerank import CrossEncoderReranker, FakeReranker
from techdocs.index.search import VectorIndex
from techdocs.ingest.ocr import FakeOCR, RapidOCREngine
from techdocs.ingest.pdf import PdfParser, VLMCache
from techdocs.ingest.service import Ingestor
from techdocs.llm.factory import build_embedder, build_llm, build_vlm
from techdocs.retrieval.retriever import Retriever
from techdocs.store.db import Store
from techdocs.voice.engines import FakeASR, FakeTTS, FasterWhisperASR, PiperTTS
from techdocs.voice.service import VoiceService


@dataclass
class Container:
    settings: Settings

    @property
    def fake(self) -> bool:
        return self.settings.model_provider == "fake"

    @cached_property
    def llm(self) -> LLM:
        return build_llm(self.settings)

    @cached_property
    def vlm(self) -> VLM:
        return build_vlm(self.settings)

    @cached_property
    def embedder(self) -> Embedder:
        return build_embedder(self.settings)

    @cached_property
    def reranker(self) -> Reranker:
        return FakeReranker() if self.fake else CrossEncoderReranker(self.settings)

    @cached_property
    def ocr(self) -> OCREngine:
        if self.fake:
            return FakeOCR()
        return RapidOCREngine(detect_only=self.settings.ocr_recognizer == "vlm")

    @cached_property
    def asr(self) -> ASR:
        return FakeASR() if self.fake else FasterWhisperASR(self.settings)

    @cached_property
    def tts(self) -> TTS:
        return FakeTTS() if self.fake else PiperTTS(self.settings)

    @cached_property
    def store(self) -> Store:
        return Store(self.settings.database_url)

    @cached_property
    def vectors(self) -> VectorIndex:
        dim = getattr(self.embedder, "dim", self.settings.embed_dim)
        return VectorIndex(self.settings, dim)

    @cached_property
    def graph(self) -> GraphRetriever:
        return GraphRetriever(self.store, self.embedder)

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(
            settings=self.settings,
            store=self.store,
            vectors=self.vectors,
            embedder=self.embedder,
            reranker=self.reranker,
            graph=self.graph,
            llm=self.llm,
        )

    @cached_property
    def answers(self) -> AnswerService:
        return AnswerService(self.settings, self.retriever, self.llm)

    @cached_property
    def voice(self) -> VoiceService:
        return VoiceService(self.asr, self.tts, self.answers)

    def parser(self, *, use_vlm: bool | None = None) -> PdfParser:
        s = self.settings
        use_vlm = s.ingest_vlm if use_vlm is None else use_vlm
        var = Path(s.var_dir)
        return PdfParser(
            vlm=self.vlm if use_vlm else None,
            ocr=self.ocr,
            ocr_with_vlm=use_vlm and s.ocr_recognizer == "vlm",
            vlm_cache=VLMCache(var / "vlm_cache.json"),
            crops_dir=var / "crops",
            ocr_dpi=s.ocr_dpi,
        )

    def ingestor(self, *, use_vlm: bool | None = None, graph_llm: bool | None = None) -> Ingestor:
        graph_llm = self.settings.graph_llm_extract if graph_llm is None else graph_llm
        return Ingestor(
            store=self.store,
            vectors=self.vectors,
            embedder=self.embedder,
            parser=self.parser(use_vlm=use_vlm),
            llm=self.llm if graph_llm and not self.fake else None,
            manifest_path=Path(self.settings.var_dir) / "manifest.json",
            on_change=self.refresh,
        )

    def refresh(self) -> None:
        if "retriever" in self.__dict__:
            self.retriever.refresh()

    def close(self) -> None:
        if "vectors" in self.__dict__:
            self.vectors.close()


def build_container(settings: Settings | None = None) -> Container:
    return Container(settings or get_settings())
