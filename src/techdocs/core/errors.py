"""Project exception hierarchy."""

from __future__ import annotations


class TechDocsError(Exception):
    """Base class for all project errors."""


class LLMError(TechDocsError):
    """LLM/VLM/embedding backend failed or is unreachable."""


class LLMStructuredOutputError(LLMError):
    def __init__(self, message: str, raw_output: str) -> None:
        super().__init__(message)
        self.raw_output = raw_output


class ModelUnavailableError(TechDocsError):
    """Optional local model (reranker, ASR, TTS, OCR) is not installed or not downloaded."""


class IngestError(TechDocsError):
    """A document could not be parsed."""


class AudioDecodeError(TechDocsError):
    """Uploaded audio is not a decodable recording."""
