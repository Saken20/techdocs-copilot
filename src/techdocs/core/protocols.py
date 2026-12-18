"""Model interfaces. Every implementation has an offline fake so tests need no models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from techdocs.core.types import BBox, Language, LLMResponse, Message

T = TypeVar("T", bound=BaseModel)
ChatInput = Sequence[Message | dict[str, str]]


@runtime_checkable
class LLM(Protocol):
    model: str

    async def chat(
        self,
        messages: ChatInput,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tag: str = "",
    ) -> LLMResponse: ...

    async def chat_structured(
        self,
        messages: ChatInput,
        schema: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int = 1,
        tag: str = "",
    ) -> tuple[T, LLMResponse]: ...


@runtime_checkable
class VLM(Protocol):
    model: str

    async def describe(self, image_png: bytes, prompt: str) -> str: ...


@runtime_checkable
class Embedder(Protocol):
    model: str
    dim: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class OCRLine(BaseModel):
    text: str
    bbox: BBox  # in image pixels; caller converts to PDF points
    confidence: float


@runtime_checkable
class OCREngine(Protocol):
    def recognize(self, image_png: bytes) -> list[OCRLine]: ...


class Transcript(BaseModel):
    text: str
    lang: Language
    duration_s: float = 0.0


@runtime_checkable
class ASR(Protocol):
    def transcribe(self, audio: bytes, lang: Language | None = None) -> Transcript: ...


@runtime_checkable
class TTS(Protocol):
    def synthesize(self, text: str, lang: Language) -> bytes:
        """Return a WAV file."""
        ...
