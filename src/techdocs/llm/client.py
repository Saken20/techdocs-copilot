"""OpenAI-compatible async clients for Ollama /v1, vLLM or a hosted API."""

from __future__ import annotations

import base64
import time
from collections.abc import Sequence
from typing import Any

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel

from techdocs.core.config import Settings, get_settings
from techdocs.core.errors import LLMError
from techdocs.core.logging import get_logger
from techdocs.core.types import LLMResponse, LLMUsage
from techdocs.llm.base import BaseLLM, strip_think

log = get_logger(__name__)
NO_THINK = "/no_think"


def _client(base_url: str, settings: Settings) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


class OpenAICompatLLM(BaseLLM):
    def __init__(self, settings: Settings | None = None, *, client: AsyncOpenAI | None = None):
        self.settings = settings or get_settings()
        self.model = self.settings.llm_model
        self._client = client or _client(self.settings.llm_base_url, self.settings)
        # optional params some servers reject; disabled after the first refusal
        self._json_mode_supported = True
        self._reasoning_param_supported = True

    @property
    def _thinking_model(self) -> bool:
        return self.settings.llm_disable_thinking and "qwen3" in self.model.lower()

    def _prepare(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        msgs = [dict(m) for m in messages]
        if self._thinking_model:
            if msgs and msgs[0]["role"] == "system":
                if NO_THINK not in msgs[0]["content"]:
                    msgs[0]["content"] = f"{msgs[0]['content']}\n{NO_THINK}"
            else:
                msgs.insert(0, {"role": "system", "content": NO_THINK})
        return msgs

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
        s = self.settings
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._prepare(messages),
            "temperature": s.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or s.llm_max_tokens,
        }
        use_json = json_mode and self._json_mode_supported
        if use_json:
            kwargs["response_format"] = {"type": "json_object"}
        use_reasoning = self._thinking_model and self._reasoning_param_supported
        if use_reasoning:
            # Ollama ignores "/no_think" in recent versions; this really disables thinking
            kwargs["reasoning_effort"] = "none"
        started = time.perf_counter()
        try:
            completion = await self._client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if not (use_json or use_reasoning):
                raise LLMError(f"LLM request rejected: {exc}") from exc
            self._json_mode_supported = self._json_mode_supported and not use_json
            self._reasoning_param_supported = self._reasoning_param_supported and not use_reasoning
            kwargs.pop("response_format", None)
            kwargs.pop("reasoning_effort", None)
            try:
                completion = await self._client.chat.completions.create(**kwargs)
            except openai.OpenAIError as exc2:
                raise LLMError(f"LLM request failed: {exc2}") from exc2
        except openai.OpenAIError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        choice = completion.choices[0] if completion.choices else None
        raw = (choice.message.content if choice else None) or ""
        u = completion.usage
        usage = LLMUsage(
            model=self.model,
            prompt_tokens=u.prompt_tokens if u else 0,
            completion_tokens=u.completion_tokens if u else 0,
            latency_ms=round(latency_ms, 3),
        )
        log.debug(
            "llm_call", tag=tag, schema=schema.__name__ if schema else None, **usage.model_dump()
        )
        return LLMResponse(
            content=strip_think(raw),
            usage=usage,
            raw_content=raw,
            finish_reason=choice.finish_reason if choice else None,
        )


class OpenAICompatVLM:
    """Vision model via OpenAI-style image_url data URIs (Ollama qwen3-vl, vLLM Qwen-VL)."""

    def __init__(self, settings: Settings | None = None, *, client: AsyncOpenAI | None = None):
        self.settings = settings or get_settings()
        self.model = self.settings.vlm_model
        self._client = client or _client(self.settings.effective_vlm_base_url, self.settings)

    async def describe(self, image_png: bytes, prompt: str) -> str:
        url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
        content: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": self.settings.vlm_max_tokens,
        }
        try:
            completion = await self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as exc:
            raise LLMError(f"VLM request failed: {exc}") from exc
        raw = (completion.choices[0].message.content if completion.choices else None) or ""
        return strip_think(raw)


class OpenAICompatEmbedder:
    def __init__(self, settings: Settings | None = None, *, client: AsyncOpenAI | None = None):
        self.settings = settings or get_settings()
        self.model = self.settings.embed_model
        self.dim = self.settings.embed_dim
        self._client = client or _client(self.settings.effective_embed_base_url, self.settings)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        bs = max(1, self.settings.embed_batch_size)
        items = list(texts)
        for i in range(0, len(items), bs):
            try:
                resp = await self._client.embeddings.create(
                    model=self.model, input=items[i : i + bs]
                )
            except openai.OpenAIError as exc:
                raise LLMError(f"embedding request failed: {exc}") from exc
            out.extend(list(d.embedding) for d in sorted(resp.data, key=lambda d: d.index))
        return out
