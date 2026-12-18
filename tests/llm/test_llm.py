from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from techdocs.core.config import Settings
from techdocs.core.errors import LLMError, LLMStructuredOutputError
from techdocs.core.protocols import LLM, VLM, Embedder
from techdocs.core.types import Message, ProcedureChecklist
from techdocs.llm.base import extract_json, strip_think
from techdocs.llm.client import OpenAICompatEmbedder, OpenAICompatLLM, OpenAICompatVLM
from techdocs.llm.factory import build_embedder, build_llm, build_vlm
from techdocs.llm.fake import FakeLLM, FakeRule, FakeVLM, HashEmbedder


class Pick(BaseModel):
    tool: str


def test_strip_think_and_extract_json() -> None:
    assert strip_think("<think>hmm</think> ok") == "ok"
    assert strip_think("ans <think>unterminated") == "ans"
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('<think>x</think>Sure: {"a": {"b": 2}} done') == '{"a": {"b": 2}}'


async def test_fake_llm_queue_rules_defaults() -> None:
    llm = FakeLLM(
        rules=[FakeRule(r"E-\d+", "rule hit"), FakeRule("tool", {"tool": "graph"}, schema="Pick")],
        structured_defaults={
            "ProcedureChecklist": {"title": "t", "steps": [{"n": 1, "action": "a"}]}
        },
    )
    llm.push("<think>x</think>queued")
    assert (await llm.chat([{"role": "user", "content": "E-32"}])).content == "queued"
    assert (await llm.chat([Message(role="user", content="E-32?")])).content == "rule hit"
    pick, _ = await llm.chat_structured([{"role": "user", "content": "which tool"}], Pick)
    assert pick.tool == "graph"
    chk, resp = await llm.chat_structured(
        [{"role": "user", "content": "steps"}], ProcedureChecklist
    )
    assert chk.steps[0].action == "a" and resp.usage.completion_tokens > 0
    assert (await llm.chat([{"role": "user", "content": "?"}])).content.startswith("Не найдено")
    assert len(llm.calls) == 5 and llm.calls[2].schema == "Pick"
    assert isinstance(llm, LLM)


async def test_structured_repair_then_fail() -> None:
    llm = FakeLLM(script=["not json", '{"tool": "text"}'])
    pick, _ = await llm.chat_structured([{"role": "user", "content": "q"}], Pick, retries=1)
    assert pick.tool == "text"
    assert "previous reply" in llm.calls[1].messages[-1]["content"]
    bad = FakeLLM(default="nope")
    with pytest.raises(LLMStructuredOutputError):
        await bad.chat_structured([{"role": "user", "content": "q"}], Pick, retries=1)


async def test_hash_embedder_similarity() -> None:
    e = HashEmbedder(dim=256)
    a, b, c = await e.embed(
        [
            "код ошибки E-32 привод дверей",
            "ошибка E-32 привода дверей",
            "масляный фильтр компрессора",
        ]
    )

    def dot(x: list[float], y: list[float]) -> float:
        return sum(i * j for i, j in zip(x, y, strict=True))

    assert dot(a, a) == pytest.approx(1.0)
    assert dot(a, b) > dot(a, c)
    assert e.embed_one("x") == e.embed_one("x")
    assert isinstance(e, Embedder)


async def test_fake_vlm_lookup() -> None:
    import hashlib

    img = b"\x89PNG fake"
    v = FakeVLM({hashlib.sha256(img).hexdigest(): "схема"})
    assert await v.describe(img, "describe") == "схема"
    assert (await v.describe(b"other", "d")).startswith("Схема/изображение")
    assert isinstance(v, VLM) and v.calls == 2


def test_factory_uses_fakes_in_tests(settings: Settings) -> None:
    assert isinstance(build_llm(settings), FakeLLM)
    assert isinstance(build_vlm(settings), FakeVLM)
    assert isinstance(build_embedder(settings), HashEmbedder)
    real = settings.model_copy(update={"model_provider": "openai_compat"})
    assert isinstance(build_llm(real), OpenAICompatLLM)
    assert isinstance(build_vlm(real), OpenAICompatVLM)
    assert isinstance(build_embedder(real), OpenAICompatEmbedder)


# ------------------------------------------------------------- OpenAI-compatible via mock HTTP


def _completion(content: str) -> dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen3:1.7b",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def _client(handler: Any) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url="http://test/v1",
        api_key="k",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def test_openai_llm_strips_think_and_falls_back_on_400() -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if "reasoning_effort" in body or "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "unsupported"}})
        return httpx.Response(200, json=_completion('<think>r</think>{"tool": "table"}'))

    s = Settings(llm_model="qwen3:1.7b")
    llm = OpenAICompatLLM(s, client=_client(handler))
    pick, resp = await llm.chat_structured([{"role": "user", "content": "q"}], Pick)
    assert pick.tool == "table" and resp.usage.prompt_tokens == 7
    assert "/no_think" in seen[0]["messages"][0]["content"]
    assert seen[0]["reasoning_effort"] == "none" and "reasoning_effort" not in seen[1]
    await llm.chat([{"role": "user", "content": "again"}], json_mode=True)
    assert "response_format" not in seen[-1]  # remembered the refusal


async def test_openai_llm_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "boom"}})

    llm = OpenAICompatLLM(Settings(llm_model="other"), client=_client(handler))
    with pytest.raises(LLMError):
        await llm.chat([{"role": "user", "content": "q"}])


async def test_openai_vlm_sends_data_uri() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=_completion("<think>.</think>Схема: M1, KM1"))

    vlm = OpenAICompatVLM(Settings(), client=_client(handler))
    assert await vlm.describe(b"png", "Опиши схему") == "Схема: M1, KM1"
    parts = bodies[0]["messages"][0]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_openai_embedder_batches_and_orders() -> None:
    calls: list[list[str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        inp = json.loads(req.content)["input"]
        calls.append(inp)
        data = [
            {"object": "embedding", "index": i, "embedding": [float(len(t)), 1.0]}
            for i, t in reversed(list(enumerate(inp)))
        ]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": "bge-m3",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    emb = OpenAICompatEmbedder(Settings(embed_batch_size=2), client=_client(handler))
    out = await emb.embed(["a", "bb", "ccc"])
    assert [v[0] for v in out] == [1.0, 2.0, 3.0] and len(calls) == 2


@pytest.mark.live_llm
async def test_live_ollama_smoke() -> None:
    llm = OpenAICompatLLM(
        Settings(llm_base_url="http://localhost:11434/v1", llm_model="qwen3:1.7b")
    )
    resp = await llm.chat([{"role": "user", "content": "Say OK"}], max_tokens=20)
    assert "<think>" not in resp.content
