"""Build model clients from settings; ``MODEL_PROVIDER=fake`` gives offline fakes."""

from __future__ import annotations

from techdocs.core.config import Settings, get_settings
from techdocs.core.protocols import LLM, VLM, Embedder
from techdocs.llm.client import OpenAICompatEmbedder, OpenAICompatLLM, OpenAICompatVLM
from techdocs.llm.fake import FakeLLM, FakeVLM, HashEmbedder


def build_llm(settings: Settings | None = None) -> LLM:
    s = settings or get_settings()
    return FakeLLM() if s.model_provider == "fake" else OpenAICompatLLM(s)


def build_vlm(settings: Settings | None = None) -> VLM:
    s = settings or get_settings()
    return FakeVLM() if s.model_provider == "fake" else OpenAICompatVLM(s)


def build_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    return HashEmbedder() if s.model_provider == "fake" else OpenAICompatEmbedder(s)
