"""Settings from env / `.env` (upper-cased field names, no prefix)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
VAR_DIR = PROJECT_ROOT / "var"

PipelineName = Literal["bm25", "hybrid", "hybrid_rerank", "hybrid_rerank_graph", "agentic"]
PIPELINES: tuple[PipelineName, ...] = (
    "bm25",
    "hybrid",
    "hybrid_rerank",
    "hybrid_rerank_graph",
    "agentic",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # "fake" = offline deterministic models (tests, CI)
    model_provider: Literal["openai_compat", "fake"] = "openai_compat"

    # LLM: any OpenAI-compatible endpoint (Ollama /v1, vLLM, hosted)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen3:1.7b"
    llm_api_key: SecretStr = SecretStr("ollama")
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 1
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_disable_thinking: bool = True

    # VLM for diagram descriptions (same endpoint by default)
    vlm_base_url: str | None = None
    vlm_model: str = "qwen3-vl:2b"
    vlm_max_tokens: int = 4096  # qwen3-vl:2b on Ollama always thinks first

    # embeddings
    embed_base_url: str | None = None
    embed_model: str = "bge-m3"
    embed_dim: int = 1024
    embed_batch_size: int = 16

    # optional local models (downloaded into models/, loaded lazily)
    models_dir: Path = MODELS_DIR
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "auto"
    whisper_model: str = "Systran/faster-whisper-small"
    whisper_device: str = "auto"
    # optional ASR vocabulary hint; off by default (it garbled ru codes in the demo)
    whisper_prompt: str = ""
    piper_voice_kk: str = "kk_KZ-issai-high"
    piper_voice_ru: str = "ru_RU-irina-medium"

    # storage
    data_dir: Path = DATA_DIR
    docs_dir: Path = DATA_DIR / "docs"
    var_dir: Path = VAR_DIR
    # empty = qdrant local mode under var_dir/qdrant (":memory:" for tests)
    qdrant_url: str | None = None
    qdrant_path: str | None = None
    qdrant_collection: str = "techdocs_chunks"
    database_url: str = f"sqlite:///{(VAR_DIR / 'graph.db').as_posix()}"

    # retrieval
    pipeline: PipelineName = "hybrid_rerank_graph"
    top_k: int = 5
    candidate_k: int = 30
    rrf_k: int = 60
    not_found_threshold: float = 0.15
    agentic_max_reformulations: int = 2
    rerank_pool: int = 20  # candidates scored by the cross-encoder
    model_filter: bool = True  # restrict to the equipment model named in the question
    graph_boost: float = 0.1  # bonus for graph-reached rows; 0.3 buried direct hits on dev

    # ingest
    ingest_vlm: bool = True
    ocr_recognizer: Literal["vlm", "rapidocr"] = "vlm"  # bundled rapidocr rec has no Cyrillic
    ocr_dpi: int = 150
    graph_llm_extract: bool = True

    # api / voice
    voice_max_bytes: int = 5_000_000
    answer_context_chunks: int = 5

    # observability
    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4318/v1/traces"
    otel_service_name: str = "techdocs-api"

    @property
    def effective_vlm_base_url(self) -> str:
        return self.vlm_base_url or self.llm_base_url

    @property
    def qdrant_location(self) -> str:
        return self.qdrant_path or (self.var_dir / "qdrant").as_posix()

    @property
    def effective_embed_base_url(self) -> str:
        return self.embed_base_url or self.llm_base_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
