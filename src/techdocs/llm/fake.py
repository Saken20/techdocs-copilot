"""Deterministic offline fakes for LLM, VLM and embeddings (tests, CI, offline evals).

FakeLLM resolution order: scripted queue -> first matching rule -> structured default
-> ``default``. Responses may be str, dict (JSON-encoded) or a callable of the messages.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from techdocs.core.types import LLMResponse, LLMUsage
from techdocs.llm.base import BaseLLM, strip_think

FakeResponse = str | dict[str, Any] | Callable[[list[dict[str, str]]], "str | dict[str, Any]"]


def last_user_text(messages: Sequence[dict[str, str]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


@dataclass
class FakeRule:
    pattern: str
    response: FakeResponse
    schema: str | None = None
    tag: str | None = None

    def matches(self, text: str, schema: str | None, tag: str) -> bool:
        if self.schema is not None and self.schema != schema:
            return False
        if self.tag is not None and self.tag != tag:
            return False
        return re.search(self.pattern, text, re.IGNORECASE | re.DOTALL) is not None


@dataclass
class FakeCall:
    messages: list[dict[str, str]]
    tag: str
    schema: str | None
    json_mode: bool
    response: str = ""


@dataclass
class FakeLLM(BaseLLM):
    rules: list[FakeRule] = field(default_factory=list)
    structured_defaults: dict[str, FakeResponse] = field(default_factory=dict)
    default: FakeResponse = "Не найдено в документации."
    script: Iterable[FakeResponse] = ()
    model: str = "fake-llm"
    calls: list[FakeCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._queue: deque[FakeResponse] = deque(self.script)

    def push(self, *responses: FakeResponse) -> None:
        self._queue.extend(responses)

    def _resolve(self, msgs: list[dict[str, str]], schema: str | None, tag: str) -> str:
        resp: FakeResponse
        text = last_user_text(msgs)
        if self._queue:
            resp = self._queue.popleft()
        else:
            rule = next((r for r in self.rules if r.matches(text, schema, tag)), None)
            if rule is not None:
                resp = rule.response
            elif schema is not None and schema in self.structured_defaults:
                resp = self.structured_defaults[schema]
            else:
                resp = self.default
        if callable(resp):
            resp = resp(msgs)
        return json.dumps(resp, ensure_ascii=False) if isinstance(resp, dict) else resp

    async def _complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool,
        tag: str,
        schema: type[BaseModel] | None,
    ) -> LLMResponse:
        name = schema.__name__ if schema is not None else None
        raw = self._resolve(messages, name, tag)
        self.calls.append(FakeCall(messages, tag, name, json_mode, raw))
        prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
        usage = LLMUsage(
            model=self.model, prompt_tokens=prompt_tokens, completion_tokens=len(raw.split())
        )
        return LLMResponse(content=strip_think(raw), usage=usage, raw_content=raw)


class FakeVLM:
    """Returns ``descriptions[sha256(image)]`` if known, else a stable placeholder."""

    def __init__(self, descriptions: dict[str, str] | None = None, model: str = "fake-vlm"):
        self.model = model
        self.descriptions = descriptions or {}
        self.calls = 0

    async def describe(self, image_png: bytes, prompt: str) -> str:
        self.calls += 1
        digest = hashlib.sha256(image_png).hexdigest()
        return self.descriptions.get(digest, f"Схема/изображение {digest[:8]}")


_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashEmbedder:
    """Hashed word + char-trigram bag, L2-normalised. Deterministic, no model needed."""

    def __init__(self, dim: int = 256, model: str = "hash-embed"):
        self.dim = dim
        self.model = model

    def _features(self, text: str) -> Iterable[str]:
        for tok in _TOKEN.findall(text.lower()):
            yield f"w:{tok}"
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                yield f"c:{padded[i : i + 3]}"

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]
