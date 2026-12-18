"""Shared fixtures: every test runs with MODEL_PROVIDER=fake, so no models or docker."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from techdocs.core.config import Settings, get_settings, reset_settings_cache
from techdocs.llm.fake import FakeLLM, FakeVLM, HashEmbedder

TEST_ENV: dict[str, str] = {
    "APP_ENV": "test",
    "MODEL_PROVIDER": "fake",
    "LLM_BASE_URL": "http://localhost:9/v1",  # unroutable: a live call would fail fast
    "LLM_MODEL": "fake-llm",
    "QDRANT_URL": "",
    "QDRANT_PATH": ":memory:",
    "DATABASE_URL": "sqlite://",
    "LOG_JSON": "true",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RUN_LIVE_LLM") == "1":
        return
    skip = pytest.mark.skip(reason="live model test; set RUN_LIVE_LLM=1")
    for item in items:
        if "live_llm" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _test_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for k, v in TEST_ENV.items():
        monkeypatch.setenv(k, v)
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    return get_settings()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_vlm() -> FakeVLM:
    return FakeVLM()


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(dim=128)
